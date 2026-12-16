"""Batch jobs: train the model, then test it on buildings it has never seen."""

import json
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from .data import build_session, drop_faulty_readings, load_buildings, load_meters, load_weather
from .features import (
    add_installed_meters,
    build_features,
    energy_by_interval,
    find_peak_months,
    weather_by_interval,
)
from .model import (
    SETTINGS,
    build_pipeline,
    cross_validate,
    fit_site_scale,
    floor_area_baseline,
    make_regressor,
    score,
)

CV_SAMPLE = 0.15


def labelled_features(spark, meters_path, buildings_path, weather, peak_months):
    meters = load_meters(spark, meters_path)
    buildings = load_buildings(spark, buildings_path)
    energy = drop_faulty_readings(energy_by_interval(meters), buildings)
    buildings = add_installed_meters(buildings, meters)
    features = build_features(weather_by_interval(weather), buildings, peak_months)
    return features.join(energy, ["building_id", "date", "interval"]).withColumn(
        "log_energy", F.log1p("energy")
    )


def train(data_dir="data", model_dir="models", memory="5g"):
    """Pick a model by cross-validation, refit it on every building and save it."""
    spark = build_session("energy-train", memory=memory)
    data, models = Path(data_dir), Path(model_dir)
    weather = load_weather(spark, data / "weather.csv")
    peak_months = find_peak_months(weather)

    features = labelled_features(
        spark, data / "meters.csv", data / "building_information.csv", weather, peak_months
    ).cache()
    print(f"{features.count():,} training rows")

    # Neighbouring intervals of one building are nearly identical, so a sample is enough here.
    sample = features.sample(CV_SAMPLE, seed=2025).cache()
    results, predictions = {}, {}
    for name in SETTINGS:
        predictions[name] = cross_validate(sample, name).cache()
        results[name] = score(predictions[name])
        print(name, results[name])

    best = min(results, key=lambda name: results[name]["rmsle"])
    site_scale = fit_site_scale(predictions[best])
    print(f"best: {best}, site totals scaled by {site_scale:.2f}")
    for cached in [sample, *predictions.values()]:
        cached.unpersist()

    model = build_pipeline(make_regressor(best)).fit(features)
    model.write().overwrite().save(str(models / "energy_model"))
    peak_months.coalesce(1).write.mode("overwrite").parquet(str(models / "peak_months"))
    (models / "metadata.json").write_text(
        json.dumps({"model": best, "site_scale": site_scale, "cross_validation": results}, indent=2)
    )
    spark.stop()


def evaluate(data_dir="data", model_dir="models", output_dir="results", memory="5g"):
    """Score the saved model on the new buildings."""
    spark = build_session("energy-evaluate", memory=memory)
    data, models, output = Path(data_dir), Path(model_dir), Path(output_dir)
    metadata = json.loads((models / "metadata.json").read_text())
    weather = load_weather(spark, data / "weather.csv")
    peak_months = spark.read.parquet(str(models / "peak_months"))

    test = labelled_features(
        spark, data / "new_meters.csv", data / "new_building_information.csv", weather, peak_months
    ).cache()
    train_features = labelled_features(
        spark, data / "meters.csv", data / "building_information.csv", weather, peak_months
    ).cache()
    model = PipelineModel.load(str(models / "energy_model"))
    predictions = model.transform(test).cache()

    baseline = floor_area_baseline(train_features, test)
    baseline_scale = fit_site_scale(floor_area_baseline(train_features, train_features))
    results = {
        "test_buildings": test.select("building_id").distinct().count(),
        "test_rows": test.count(),
        "floor_area_baseline": score(baseline, baseline_scale),
        metadata["model"]: score(predictions, metadata["site_scale"]),
        "cross_validation": metadata["cross_validation"],
        "site_scale": round(metadata["site_scale"], 2),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    stages = model.stages
    names = stages[3].getInputCols()
    ranked = sorted(zip(names, stages[4].featureImportances.toArray()), key=lambda x: -x[1])
    importance = {name.removesuffix("_index"): round(float(value), 3) for name, value in ranked}
    (output / "feature_importance.json").write_text(json.dumps(importance, indent=2))
    spark.stop()
    return results

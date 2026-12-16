"""Train, evaluate and stream on a small invented dataset, end to end."""

import json

import pandas as pd
import pytest
from pyspark.ml import PipelineModel

from building_energy import model as model_module
from building_energy import stream, train
from building_energy.dashboard import compare, metered_by_site, read_parquet
from building_energy.producer import FileSink, produce, read_days


@pytest.fixture(scope="session")
def outputs(spark, data_dir, tmp_path_factory):
    """Run every stage in order inside the shared Spark session."""
    folder = tmp_path_factory.mktemp("outputs")
    patch = pytest.MonkeyPatch()
    patch.setattr(train, "build_session", lambda *args, **kwargs: spark)
    patch.setattr(stream, "build_session", lambda *args, **kwargs: spark)
    patch.setattr(type(spark), "stop", lambda self: None)
    patch.setattr(train, "CV_SAMPLE", 1.0)
    small = {
        "random_forest": {"numTrees": 5, "maxDepth": 5},
        "gradient_boosting": {"maxIter": 2, "maxDepth": 2},
    }
    patch.setattr(model_module, "SETTINGS", small)
    patch.setattr(train, "SETTINGS", small)

    train.train(data_dir, folder / "models")
    train.evaluate(data_dir, folder / "models", folder / "results")
    produce(data_dir / "weather.csv", FileSink(folder / "feed"), seconds_per_day=0)
    stream.run(
        data_dir, folder / "models", folder / "stream", input_dir=folder / "feed", drain=True
    )
    yield folder
    patch.undo()


def test_producer_sends_whole_days_in_order(data_dir):
    days = list(read_days(data_dir / "weather.csv"))
    assert [date for date, _ in days] == sorted(date for date, _ in days)
    assert {len(readings) for _, readings in days} == {48}  # 2 sites x 24 hours


def test_evaluation_report(outputs):
    results = json.loads((outputs / "results" / "metrics.json").read_text())
    assert results["test_buildings"] == 6
    chosen = json.loads((outputs / "models" / "metadata.json").read_text())["model"]
    assert results[chosen]["rmsle"] < 1
    assert "floor_area_baseline" in results


def test_stream_matches_batch(spark, data_dir, outputs):
    """The live path must give exactly the predictions the batch path gives."""
    weather = train.load_weather(spark, data_dir / "weather.csv")
    batch = train.labelled_features(
        spark,
        data_dir / "new_meters.csv",
        data_dir / "new_building_information.csv",
        weather,
        spark.read.parquet(str(outputs / "models" / "peak_months")),
    )
    fitted = PipelineModel.load(str(outputs / "models" / "energy_model"))
    keys = ["building_id", "date", "interval"]
    batch = fitted.transform(batch).select(*keys, "prediction").toPandas()
    live = read_parquet(outputs / "stream" / "predictions")

    assert not live.duplicated(keys).any()
    assert len(live) >= 6 * 4 * 10  # the newest intervals stay open, waiting for late readings
    both = live.merge(batch, on=keys, suffixes=("_live", "_batch"))
    assert len(both) == len(live)
    assert both["prediction_live"].to_numpy() == pytest.approx(both["prediction_batch"].to_numpy())


def test_site_totals_add_up_and_line_up_with_real_dates(data_dir, outputs):
    scale = json.loads((outputs / "models" / "metadata.json").read_text())["site_scale"]
    live = read_parquet(outputs / "stream" / "predictions")
    daily = read_parquet(outputs / "stream" / "site_daily")
    assert len(daily) >= 2 * 8

    expected = live.groupby(["site_id", "date"])["prediction"].sum() * scale
    for row in daily.itertuples():
        assert row.expected_energy == pytest.approx(expected[row.site_id, row.date], abs=0.1)

    table = compare(daily, metered_by_site.__wrapped__(str(data_dir)))
    assert len(table) == len(daily)
    assert pd.api.types.is_datetime64_any_dtype(table["date"])


def test_stream_needs_exactly_one_source():
    with pytest.raises(ValueError, match="exactly one"):
        stream.run()

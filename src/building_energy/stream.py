"""Live predictions with Spark Structured Streaming.

weather readings -> 6-hour averages -> model -> predictions (Parquet) -> Kafka
                                                      |
                                                      +-> daily site totals -> Kafka
"""

import json
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from .data import WEATHER_SCHEMA, build_session, load_buildings, load_meters
from .features import add_installed_meters, build_features, weather_by_interval
from .producer import TOPIC

LATENESS = "6 hours"
PREDICTIONS_TOPIC = "energy.predictions"
SITE_DAILY_TOPIC = "energy.site-daily"
PREDICTIONS_SCHEMA = (
    "interval_start TIMESTAMP, date DATE, interval INT, site_id INT, building_id INT, "
    "prediction DOUBLE"
)


def read_kafka(spark, servers):
    return (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", servers)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "earliest")
        .load()
        .select(F.col("value").cast("string"))
    )


def read_folder(spark, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    return spark.readStream.option("maxFilesPerTrigger", 30).text(str(folder))


def parse_weather(raw):
    """JSON strings to typed columns. Readings arrive as strings; blanks become null."""
    fields = [field.split() for field in WEATHER_SCHEMA.split(", ")]
    as_strings = ", ".join(f"{name} STRING" for name, _ in fields)
    row = F.from_json("value", as_strings).alias("row")
    return raw.select(row).select(
        *[F.col(f"row.{name}").cast(kind).alias(name) for name, kind in fields]
    )


def predict(weather, buildings, peak_months, model):
    """Average each site's weather per interval, then predict for all of its buildings.

    The window is on the time the weather was measured, so an interval is only scored once
    all six hours are in, and late or out-of-order readings still land in the right one.
    """
    intervals = weather_by_interval(weather.withWatermark("timestamp", LATENESS))
    features = build_features(intervals, buildings, peak_months)
    names = [field.split()[0] for field in PREDICTIONS_SCHEMA.split(", ")]
    return model.transform(features).select(*names)


def total_by_site(predictions, site_scale):
    """Expected energy per site per day."""
    return (
        predictions.withWatermark("interval_start", LATENESS)
        .groupBy("site_id", F.window("interval_start", "1 day").alias("day"))
        .agg(F.sum("prediction").alias("total"))
        .select(
            F.to_date("day.start").alias("date"),
            "site_id",
            F.round(F.col("total") * site_scale, 1).alias("expected_energy"),
        )
    )


def run(
    data_dir="data", model_dir="models", output_dir="stream", kafka=None, input_dir=None,
    trigger_seconds=5, drain=False, memory="5g",
):  # fmt: skip
    """Start the stream. ``drain`` processes what is already there, then stops."""
    if (kafka is None) == (input_dir is None):
        raise ValueError("Pass exactly one of kafka or input_dir.")

    spark = build_session("energy-stream", cores=4, memory=memory, kafka=bool(kafka))
    data, models, output = Path(data_dir), Path(model_dir), Path(output_dir)
    buildings = add_installed_meters(
        load_buildings(spark, data / "new_building_information.csv"),
        load_meters(spark, data / "new_meters.csv"),
    ).cache()
    site_scale = json.loads((models / "metadata.json").read_text())["site_scale"]
    trigger = {"availableNow": True} if drain else {"processingTime": f"{trigger_seconds} seconds"}

    def start(df, name, topic=None):
        writer = df.writeStream.queryName(name).trigger(**trigger)
        writer = writer.option("checkpointLocation", str(output / "checkpoints" / name))
        if topic is None:
            return writer.format("parquet").start(str(output / name))
        return (
            df.select(F.to_json(F.struct("*")).alias("value"))
            .writeStream.queryName(f"{name}_to_kafka")
            .trigger(**trigger)
            .option("checkpointLocation", str(output / "checkpoints" / f"{name}_to_kafka"))
            .format("kafka")
            .option("kafka.bootstrap.servers", kafka)
            .option("topic", topic)
            .start()
        )

    raw = read_kafka(spark, kafka) if kafka else read_folder(spark, input_dir)
    predictions = predict(
        parse_weather(raw),
        buildings,
        spark.read.parquet(str(models / "peak_months")),
        PipelineModel.load(str(models / "energy_model")),
    )
    (output / "predictions").mkdir(parents=True, exist_ok=True)
    queries = [start(predictions, "predictions")]
    if drain:
        queries[0].awaitTermination()

    # The model runs once. Everything downstream reads its saved predictions as a stream.
    saved = spark.readStream.schema(PREDICTIONS_SCHEMA).parquet(str(output / "predictions"))
    site_daily = total_by_site(saved, site_scale)
    queries.append(start(site_daily, "site_daily"))
    if kafka:
        queries.append(start(saved, "predictions", PREDICTIONS_TOPIC))
        queries.append(start(site_daily, "site_daily", SITE_DAILY_TOPIC))

    if drain:
        for query in queries:
            query.awaitTermination()
    else:
        print("streaming, press Ctrl+C to stop")
        spark.streams.awaitAnyTermination()
        for query in queries:
            if query.exception():
                raise query.exception()

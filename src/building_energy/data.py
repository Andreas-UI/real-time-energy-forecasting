"""Spark session, schemas and loading."""

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# Values are read as doubles. Spark's DecimalType() defaults to zero decimal places,
# which would silently round every reading to a whole number.
METERS_SCHEMA = "building_id INT, meter_type STRING, ts TIMESTAMP, value DOUBLE, row_id INT"
BUILDINGS_SCHEMA = (
    "site_id INT, building_id INT, primary_use STRING, square_feet INT, floor_count INT, "
    "row_id INT, year_built INT, latent_y DOUBLE, latent_s DOUBLE, latent_r DOUBLE"
)
WEATHER_SCHEMA = (
    "site_id INT, timestamp TIMESTAMP, air_temperature DOUBLE, cloud_coverage DOUBLE, "
    "dew_temperature DOUBLE, sea_level_pressure DOUBLE, wind_direction DOUBLE, wind_speed DOUBLE"
)

KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.5"

# Building 1099's steam meter reports up to 22 million units an hour from March to June,
# then drops to about 1,300. It alone would be 86% of all the energy in the training data.
FAULTY_BUILDINGS = [1099]
# Almost every electricity reading at site 0 is zero until 20 May.
SITE_0_START = "2022-05-21"


def build_session(app_name, cores="*", memory="5g", kafka=False):
    builder = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName(app_name)
        .config("spark.driver.memory", memory)
        .config("spark.sql.files.maxPartitionBytes", "32m")
        .config("spark.sql.shuffle.partitions", "16")
        # The timestamps carry no zone. UTC has no daylight-saving gaps to fall into.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if kafka:
        builder = builder.config("spark.jars.packages", KAFKA_PACKAGE)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_csv(spark, path, schema) -> DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. See the Data section of the README.")
    return spark.read.csv(str(path), schema=schema, header=True)


def load_meters(spark, path):
    return read_csv(spark, path, METERS_SCHEMA).drop("row_id")


def load_buildings(spark, path):
    return read_csv(spark, path, BUILDINGS_SCHEMA).drop("row_id")


def load_weather(spark, path):
    return read_csv(spark, path, WEATHER_SCHEMA)


def drop_faulty_readings(energy, buildings):
    """Remove interval totals that come from known-bad meters."""
    sites = buildings.select("building_id", "site_id")
    not_metered_yet = (F.col("site_id") == 0) & (F.col("date") < F.lit(SITE_0_START).cast("date"))
    return (
        energy.filter(~F.col("building_id").isin(FAULTY_BUILDINGS))
        .join(F.broadcast(sites), "building_id")
        .filter(~not_metered_yet)
        .drop("site_id")
    )

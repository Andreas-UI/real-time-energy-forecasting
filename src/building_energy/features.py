"""Feature engineering shared by batch training and the live stream.

Everything here works on both static and streaming DataFrames, so the model sees
features built the same way in both places.
"""

from pyspark.sql import Window
from pyspark.sql import functions as F

INTERVAL = "6 hours"
WEATHER_COLUMNS = ["air_temperature", "dew_temperature", "sea_level_pressure", "wind_speed"]
METER_TYPES = {"e": "electricity", "c": "chilled_water", "s": "steam", "h": "hot_water"}


def energy_by_interval(meters):
    """Total energy per building for each 6-hour interval, across all its meters.

    Some hours appear twice (28 February holds two days of readings), so repeated
    readings are averaged before anything is added up.
    """
    hourly = meters.groupBy("building_id", "meter_type", "ts").agg(F.avg("value").alias("value"))
    return hourly.groupBy(
        "building_id",
        F.to_date("ts").alias("date"),
        F.floor(F.hour("ts") / 6).cast("int").alias("interval"),
    ).agg(F.sum("value").alias("energy"))


def add_installed_meters(buildings, meters):
    """Flag which kinds of meter each building has. No reading values are used."""
    installed = meters.groupBy("building_id").agg(
        *[
            F.max((F.col("meter_type") == code).cast("int")).alias(f"has_{name}")
            for code, name in METER_TYPES.items()
        ]
    )
    return buildings.join(installed, "building_id")


def weather_by_interval(weather):
    """Average weather per site for each 6-hour interval."""
    return (
        weather.groupBy("site_id", F.window("timestamp", INTERVAL).alias("window"))
        .agg(*[F.avg(name).alias(name) for name in WEATHER_COLUMNS])
        .withColumn("interval_start", F.col("window.start"))
        .withColumn("date", F.to_date("interval_start"))
        .withColumn("interval", F.floor(F.hour("interval_start") / 6).cast("int"))
    )


def find_peak_months(weather):
    """Each site's three hottest and three coldest months, when HVAC demand peaks."""
    monthly = weather.groupBy("site_id", F.month("timestamp").alias("month")).agg(
        F.avg("air_temperature").alias("temperature")
    )
    by_site = Window.partitionBy("site_id")
    hottest = F.row_number().over(by_site.orderBy(F.desc("temperature")))
    coldest = F.row_number().over(by_site.orderBy("temperature"))
    return monthly.select(
        "site_id", "month", ((hottest <= 3) | (coldest <= 3)).cast("int").alias("is_peak")
    )


def add_calendar(df):
    """Calendar features.

    Office demand shows the weekend falling on Sunday and Monday in January and
    February, and on Saturday and Sunday after that. The dates appear to have been
    moved from a leap year, so weekdays before March are shifted back by one.
    """
    month = F.month("date")
    weekday_date = F.when(month <= 2, F.date_sub("date", 1)).otherwise(F.col("date"))
    weekday = F.dayofweek(weekday_date)
    return (
        df.withColumn("month", month)
        .withColumn("day_of_week", weekday)
        .withColumn("is_weekend", weekday.isin(1, 7).cast("int"))
    )


def build_features(weather_intervals, buildings, peak_months):
    """One row per building and interval, ready for the model pipeline."""
    return (
        add_calendar(weather_intervals)
        .join(F.broadcast(peak_months), ["site_id", "month"], "left")
        .join(F.broadcast(buildings), "site_id")
    )

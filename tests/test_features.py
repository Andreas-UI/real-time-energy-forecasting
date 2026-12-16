from datetime import date

import pytest
from pyspark.sql import functions as F

from building_energy.data import drop_faulty_readings, load_meters
from building_energy.features import (
    add_calendar,
    add_installed_meters,
    energy_by_interval,
    find_peak_months,
)


def test_readings_keep_their_decimals(spark, data_dir):
    meters = load_meters(spark, data_dir / "meters.csv")
    reading = meters.filter("building_id = 100 AND hour(ts) = 5").first()
    assert reading["value"] == 2.2083


def test_missing_file_has_a_helpful_error(spark, tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        load_meters(spark, tmp_path / "meters.csv")


def test_energy_sums_meters_but_not_repeated_readings(spark):
    meters = spark.createDataFrame(
        [
            (1, "e", "2022-02-28 00:00:00", 10.0),
            (1, "e", "2022-02-28 00:00:00", 20.0),  # the same hour again
            (1, "e", "2022-02-28 05:00:00", 1.0),
            (1, "c", "2022-02-28 05:00:00", 2.5),
            (1, "e", "2022-02-28 06:00:00", 7.0),
        ],
        "building_id INT, meter_type STRING, ts STRING, value DOUBLE",
    ).withColumn("ts", F.to_timestamp("ts"))
    rows = energy_by_interval(meters).orderBy("interval").collect()
    assert [(row["interval"], row["energy"]) for row in rows] == [(0, 18.5), (1, 7.0)]


def test_faulty_readings_are_dropped(spark):
    energy = spark.createDataFrame(
        [(1099, date(2022, 7, 1)), (5, date(2022, 5, 20)), (5, date(2022, 5, 21))]
        + [(9, date(2022, 1, 1))],
        "building_id INT, date DATE",
    )
    buildings = spark.createDataFrame([(1099, 13), (5, 0), (9, 2)], "building_id INT, site_id INT")
    kept = {(row[0], row[1]) for row in drop_faulty_readings(energy, buildings).collect()}
    assert kept == {(5, date(2022, 5, 21)), (9, date(2022, 1, 1))}


def test_installed_meters(spark):
    buildings = spark.createDataFrame([(1,), (2,)], "building_id INT")
    meters = spark.createDataFrame(
        [(1, "e"), (1, "s"), (2, "c")], "building_id INT, meter_type STRING"
    )
    rows = add_installed_meters(buildings, meters).orderBy("building_id").collect()
    assert [tuple(row) for row in rows] == [(1, 1, 0, 1, 0), (2, 0, 1, 0, 0)]


def test_peak_months_are_the_three_hottest_and_coldest(spark):
    temperatures = [0, 2, 8, 12, 16, 22, 25, 24, 18, 13, 7, 1]
    weather = spark.createDataFrame(
        [(1, f"2022-{month:02}-01 00:00:00", float(t)) for month, t in enumerate(temperatures, 1)],
        "site_id INT, timestamp STRING, air_temperature DOUBLE",
    ).withColumn("timestamp", F.to_timestamp("timestamp"))
    peak = find_peak_months(weather).filter("is_peak = 1").collect()
    assert {row["month"] for row in peak} == {12, 1, 2, 6, 7, 8}


@pytest.mark.parametrize(
    ("day", "weekend"),
    [
        (date(2022, 1, 9), 1),  # Sunday, recorded on a Saturday
        (date(2022, 1, 10), 1),  # Monday, recorded on a Sunday
        (date(2022, 1, 8), 0),  # Saturday, recorded on a Friday
        (date(2022, 7, 9), 1),  # a real Saturday
        (date(2022, 7, 11), 0),  # a real Monday
    ],
)
def test_weekdays_are_shifted_before_march(spark, day, weekend):
    df = spark.createDataFrame([(day,)], "date DATE")
    assert add_calendar(df).select(F.col("is_weekend")).first()[0] == weekend

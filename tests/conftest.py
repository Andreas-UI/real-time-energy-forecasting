import csv
import math
from datetime import datetime, timedelta

import pytest

from building_energy.data import build_session

DAYS = 12
START = datetime(2022, 6, 1)
USES = ["Education", "Office", "Retail"]


@pytest.fixture(scope="session")
def spark():
    session = build_session("tests", cores=2, memory="1g")
    session.conf.set("spark.sql.shuffle.partitions", "2")
    yield session
    session.stop()


def write(path, header, rows):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_buildings_and_meters(folder, prefix, first_id, count):
    buildings, meters = [], []
    for n in range(count):
        building, area = first_id + n, 1000 * (n % 10 + 1)
        use = USES[n % 3]
        buildings.append([n % 2 + 1, building, use, area, n % 3 + 1, n, 1980 + n % 40, 5, 4.2, 3])
        for hour in range(DAYS * 24):
            ts = START + timedelta(hours=hour)
            meters.append([building, "e", ts, round(area / 1000 * (2 + ts.hour / 24), 4), hour])
    write(
        folder / f"{prefix}building_information.csv",
        ["site_id", "building_id", "primary_use", "square_feet", "floor_count", "row_id"]
        + ["year_built", "latent_y", "latent_s", "latent_r"],
        buildings,
    )
    write(
        folder / f"{prefix}meters.csv",
        ["building_id", "meter_type", "ts", "value", "row_id"],
        meters,
    )


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """A small invented dataset in the real one's format."""
    folder = tmp_path_factory.mktemp("data")
    weather = []
    for hour in range(DAYS * 24):
        ts = START + timedelta(hours=hour)
        for site in (1, 2):
            temperature = round(15 + site + 8 * math.sin(hour / 24 * 2 * math.pi), 1)
            pressure = "" if hour % 7 == 0 else 1015.2
            weather.append([site, ts, temperature, "", temperature - 6, pressure, 90, 3.4])
    write(
        folder / "weather.csv",
        ["site_id", "timestamp", "air_temperature", "cloud_coverage", "dew_temperature"]
        + ["sea_level_pressure", "wind_direction", "wind_speed"],
        weather,
    )
    write_buildings_and_meters(folder, "", 100, 30)
    write_buildings_and_meters(folder, "new_", 500, 6)
    return folder

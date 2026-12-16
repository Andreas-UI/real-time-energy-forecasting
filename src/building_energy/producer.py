"""Replay a year of weather readings as a live feed.

Plays the part of the weather sensors, so it uses plain Python and no Spark. One day
of readings from every site is sent per tick, in time order.
"""

import csv
import json
import time
from itertools import groupby
from pathlib import Path

TOPIC = "energy.weather"


def read_days(path):
    """Yield ``(date, readings)`` in time order. Values stay as strings, as in the CSV."""
    with open(path, newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: (row["timestamp"], row["site_id"]))
    for date, readings in groupby(rows, key=lambda row: row["timestamp"][:10]):
        yield date, list(readings)


class KafkaSink:
    def __init__(self, servers):
        from kafka import KafkaProducer

        self.producer = KafkaProducer(
            bootstrap_servers=servers,
            key_serializer=str.encode,
            value_serializer=lambda row: json.dumps(row).encode(),
        )

    def send(self, date, readings):
        for row in readings:  # keyed by site, so each site's readings stay in order
            self.producer.send(TOPIC, key=row["site_id"], value=row)
        self.producer.flush()


class FileSink:
    """Writes JSON lines to a folder, for running the pipeline without Kafka."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def send(self, date, readings):
        # Spark may list the folder at any moment, so only finished files get a visible name.
        partial = self.folder / f".{date}.json"
        partial.write_text("".join(json.dumps(row) + "\n" for row in readings))
        partial.rename(self.folder / f"{date}.json")


def produce(weather_path, sink, seconds_per_day=1.0, days=None):
    sent = 0
    for date, readings in read_days(weather_path):
        if days is not None and sent >= days:
            break
        sink.send(date, readings)
        sent += 1
        print(f"{date}: sent {len(readings)} readings")
        time.sleep(seconds_per_day)
    return sent

"""Command line entry point: ``building-energy <command>``."""

import argparse
import subprocess
import sys
from pathlib import Path


def train(args):
    from .train import train as run

    run(args.data_dir, args.model_dir, args.memory)


def evaluate(args):
    from .train import evaluate as run

    run(args.data_dir, args.model_dir, args.output_dir, args.memory)


def produce(args):
    from .producer import FileSink, KafkaSink
    from .producer import produce as run

    sink = KafkaSink(args.kafka) if args.kafka else FileSink(args.folder)
    run(Path(args.data_dir) / "weather.csv", sink, args.seconds_per_day, args.days)


def stream(args):
    from .stream import run

    run(
        args.data_dir,
        args.model_dir,
        args.output_dir,
        kafka=args.kafka,
        input_dir=args.folder,
        drain=args.drain,
        memory=args.memory,
    )


def dashboard(args):
    script = Path(__file__).with_name("dashboard.py")
    command = [sys.executable, "-m", "streamlit", "run", str(script), "--"]
    raise SystemExit(subprocess.call([*command, args.data_dir, args.stream_dir]))


def build_parser():
    parser = argparse.ArgumentParser(prog="building-energy", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, function, help_text, spark=False):
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(function=function)
        command.add_argument("--data-dir", default="data")
        if spark:
            command.add_argument("--model-dir", default="models")
            command.add_argument("--memory", default="5g", help="memory for Spark")
        return command

    def add_transport(command):
        group = command.add_mutually_exclusive_group(required=True)
        group.add_argument("--kafka", metavar="HOST:PORT")
        group.add_argument("--folder", help="exchange files in a folder instead of using Kafka")

    add("train", train, "choose, train and save the model", spark=True)

    command = add("evaluate", evaluate, "score the model on new buildings", spark=True)
    command.add_argument("--output-dir", default="results")

    command = add("produce", produce, "replay weather readings as a live feed")
    add_transport(command)
    command.add_argument("--seconds-per-day", type=float, default=1.0)
    command.add_argument("--days", type=int, help="stop after this many days")

    command = add("stream", stream, "predict energy use as weather arrives", spark=True)
    add_transport(command)
    command.add_argument("--output-dir", default="stream")
    command.add_argument("--drain", action="store_true", help="process what is there, then stop")

    command = add("dashboard", dashboard, "open the live dashboard")
    command.add_argument("--stream-dir", default="stream")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()

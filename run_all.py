"""Reproduce all three figures, both tables and their underlying data."""

import argparse
from pathlib import Path
import time

from output_utils import DEFAULT_OUTPUT, output_directory, write_json
import task1
import task2
import task3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes", type=int, default=task3.DEFAULT_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=10_000)
    args = parser.parse_args()
    output = output_directory(args.output)
    timings = {}
    for name, action in (
        ("task1", lambda: task1.run(output)),
        ("task2", lambda: task2.run(output)),
        ("task3", lambda: task3.run(output, args.episodes, args.test_episodes)),
    ):
        start = time.perf_counter()
        action()
        timings[name] = time.perf_counter() - start
    write_json(output / "timings.json", timings)
    print("Completed. Seconds per task:", timings)
    print("Results:", output.resolve())


if __name__ == "__main__":
    main()

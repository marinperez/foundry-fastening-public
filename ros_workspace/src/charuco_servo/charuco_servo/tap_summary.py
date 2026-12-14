#!/usr/bin/env python3
"""
Summarize the TCP tap test CSV: RMS lateral error, per-corner / spot / calibration tables,
and which error source the pattern points to. No ROS needed.

  ros2 run charuco_servo tap_summary
  ros2 run charuco_servo tap_summary --csv ~/docs/tcp_tap_results.csv --out ~/docs/tcp_tap_results.md
"""
import argparse
import os

from charuco_servo.tap_analysis import load_rows, summarize

DEFAULT_CSV = os.path.expanduser("~/docs/tcp_tap_results.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--out", default=os.path.expanduser("~/docs/tcp_tap_results.md"))
    parser.add_argument("--label", help="only rows with this calibration label")
    args = parser.parse_args()
    rows = load_rows(args.csv)
    if args.label:
        rows = [r for r in rows if r["label"] == args.label]
    text = summarize(rows)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()

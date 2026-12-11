"""Record ESP32 pulse telemetry to a new CSV over USB serial."""

import argparse
import csv
import math
from pathlib import Path

HEADER = ("time_s", "interval_s", "f_a_in", "f_a_out", "f_b_in", "f_b_out", "f_c_in", "f_c_out")


def capture(port, output, samples):
    import serial

    with serial.Serial(port, 115200, timeout=10) as device, output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        previous = 0.0
        for _ in range(samples):
            while True:
                line = device.readline()
                if not line:
                    raise TimeoutError("No serial row received in 10 seconds.")
                try:
                    fields = line.decode("ascii").strip().split(",")
                    time, interval = map(float, fields[:2])
                    pulses = [int(field) for field in fields[2:]]
                except (UnicodeError, ValueError):
                    continue
                if len(pulses) == 6:
                    break
            if not all(map(math.isfinite, (time, interval))) or time <= previous or interval <= 0 or min(pulses) < 0:
                raise ValueError("Invalid timing or pulse counts; check whether the controller reset.")
            writer.writerow(fields)
            file.flush()
            previous = time


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="USB serial port, e.g. COM5")
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=120)
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    capture(args.port, args.output, args.samples)

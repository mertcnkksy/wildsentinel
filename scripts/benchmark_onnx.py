"""Measure ONNX classifier latency on the target device.

Run with PYTHONPATH=src. Requires NumPy, Pillow and ONNX Runtime.
"""

import argparse
import csv
import json
import platform
import resource
import subprocess
import sys
import time

from importlib.metadata import version
from pathlib import Path

import numpy as np


STAGES = ("inference", "preprocess", "pipeline_inference", "pipeline")


def read_text(path: str) -> str | None:
    """Return stripped system file content if available."""

    try:
        return Path(path).read_text(encoding="utf-8").strip("\0\n ")
    except OSError:
        return None


def device_state() -> dict:
    """Return the temperature, clock speed and throttling state."""

    temperature = read_text("/sys/class/thermal/thermal_zone0/temp")
    frequency = read_text(
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
    )

    try:
        throttled = subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip().removeprefix("throttled=")
    except (OSError, subprocess.CalledProcessError):
        throttled = None

    return {
        "temperature_c": int(temperature) / 1000 if temperature else None,
        "cpu_mhz": int(frequency) / 1000 if frequency else None,
        "throttled": throttled,
    }


def summarize(values: list[float]) -> dict:
    """Return latency statistics in milliseconds."""

    array = np.asarray(values, dtype=np.float64)

    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Invalid latency samples")

    return {
        "samples": int(array.size),
        "mean_ms": float(array.mean()),
        "median_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "p99_ms": float(np.percentile(array, 99)),
        "max_ms": float(array.max()),
    }


def run_worker(arguments: argparse.Namespace) -> dict:
    """Measure one configuration in a separate process."""

    import onnxruntime

    from wildsentinel.data.image_cache import preprocess_image

    model_path = arguments.model[0]
    metadata = json.loads(
        model_path.with_suffix(".json").read_text(encoding="utf-8")
    )

    name = metadata["input"]["name"]
    _, channels, height, width = metadata["input"]["shape"]

    config = {
        "preprocessing": {
            "channels": channels,
            "height": height,
            "width": width,
        }
    }

    mean = np.asarray(
        metadata["normalization"]["mean"], dtype=np.float32
    ).reshape(3, 1, 1)
    std = np.asarray(
        metadata["normalization"]["std"], dtype=np.float32
    ).reshape(3, 1, 1)

    def prepare(path: Path) -> np.ndarray:
        image = preprocess_image(path, config).astype(np.float32)
        image /= 255.0
        image -= mean
        image /= std
        return image[None]

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = arguments.threads[0]
    options.inter_op_num_threads = 1

    session = onnxruntime.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    paths = sorted(arguments.images.glob("*.JPG"))

    if not paths:
        raise ValueError(f"No JPG images in {arguments.images}")

    inputs = [prepare(path) for path in paths]
    samples = {stage: [] for stage in STAGES}

    for index in range(arguments.warmup):
        session.run(None, {name: inputs[index % len(inputs)]})

    for index in range(arguments.iterations):
        tensor = inputs[index % len(inputs)]

        start = time.perf_counter_ns()
        session.run(None, {name: tensor})
        end = time.perf_counter_ns()

        samples["inference"].append((end - start) / 1e6)

    for index in range(arguments.pipeline_iterations):
        path = paths[index % len(paths)]

        start = time.perf_counter_ns()
        tensor = prepare(path)
        middle = time.perf_counter_ns()
        session.run(None, {name: tensor})
        end = time.perf_counter_ns()

        samples["preprocess"].append((middle - start) / 1e6)
        samples["pipeline_inference"].append((end - middle) / 1e6)
        samples["pipeline"].append((end - start) / 1e6)

    return {
        "samples": samples,
        "peak_rss_mib": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        ),
    }


def run_benchmark(arguments: argparse.Namespace) -> dict:
    """Measure all configurations in an alternating order."""

    if arguments.output.exists():
        raise FileExistsError(arguments.output)

    configurations = [
        (model, threads)
        for threads in arguments.threads
        for model in arguments.model
    ]

    metadata = {
        model: json.loads(
            model.with_suffix(".json").read_text(encoding="utf-8")
        )
        for model in arguments.model
    }

    results = {
        key: {"rounds": [], "peak_rss_mib": []}
        for key in configurations
    }

    initial = device_state()
    states = []
    rows = []

    for round_index in range(1, arguments.rounds + 1):
        order = (
            configurations
            if round_index % 2
            else configurations[::-1]
        )

        for model, threads in order:
            command = [
                sys.executable, __file__, "--worker",
                "--model", str(model),
                "--images", str(arguments.images),
                "--threads", str(threads),
                "--warmup", str(arguments.warmup),
                "--iterations", str(arguments.iterations),
                "--pipeline-iterations",
                str(arguments.pipeline_iterations),
                "--output", str(arguments.output),
            ]

            completed = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )

            report = json.loads(completed.stdout)
            state = device_state()
            states.append(state)

            results[model, threads]["rounds"].append(report["samples"])
            results[model, threads]["peak_rss_mib"].append(
                report["peak_rss_mib"]
            )

            for stage, values in report["samples"].items():
                for index, value in enumerate(values):
                    rows.append([
                        model.stem, threads, round_index,
                        stage, index, f"{value:.6f}",
                    ])

            print(
                f"Round {round_index}/{arguments.rounds} | "
                f"{model.stem} | threads {threads} | median "
                f"{np.median(report['samples']['inference']):.2f} ms | "
                f"{state['temperature_c']} C | "
                f"throttled {state['throttled']}",
                flush=True,
            )

    summary = {
        "schema_version": 1,
        "device": read_text("/proc/device-tree/model"),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "packages": {
            package: version(package)
            for package in ("numpy", "onnxruntime", "pillow")
        },
        "governor": read_text(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
        ),
        "settings": {
            "rounds": arguments.rounds,
            "warmup": arguments.warmup,
            "iterations": arguments.iterations,
            "pipeline_iterations": arguments.pipeline_iterations,
            "images": len(list(arguments.images.glob("*.JPG"))),
        },
        "state_before": initial,
        "states": states,
        "results": [],
    }

    for (model, threads), data in results.items():
        summary["results"].append({
            "model": model.stem,
            "onnx_sha256": metadata[model]["onnx_sha256"],
            "latency_only": metadata[model]["latency_only"],
            "threads": threads,
            "peak_rss_mib": max(data["peak_rss_mib"]),
            "round_median_inference_ms": [
                float(np.median(samples["inference"]))
                for samples in data["rounds"]
            ],
            **{
                stage: summarize([
                    value
                    for samples in data["rounds"]
                    for value in samples[stage]
                ])
                for stage in STAGES
            },
        })

    arguments.output.mkdir(parents=True)

    with (arguments.output / "samples.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "model", "threads", "round", "stage", "index", "latency_ms",
        ])
        writer.writerows(rows)

    (arguments.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    return summary


def print_summary(summary: dict) -> None:
    """Print a compact latency table."""

    print(
        f"\n{'Model':22}{'Thr':>4}{'Infer med':>11}{'Infer p95':>11}"
        f"{'Prep med':>10}{'Total med':>11}{'Total p95':>11}{'RSS MiB':>9}"
    )

    for item in summary["results"]:
        print(
            f"{item['model']:22}{item['threads']:>4}"
            f"{item['inference']['median_ms']:>11.2f}"
            f"{item['inference']['p95_ms']:>11.2f}"
            f"{item['preprocess']['median_ms']:>10.2f}"
            f"{item['pipeline']['median_ms']:>11.2f}"
            f"{item['pipeline']['p95_ms']:>11.2f}"
            f"{item['peak_rss_mib']:>9.1f}"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, nargs="+", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 1])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--pipeline-iterations", type=int, default=40)
    parser.add_argument(
        "--worker", action="store_true", help=argparse.SUPPRESS
    )

    arguments = parser.parse_args()

    numbers = [
        arguments.rounds,
        arguments.warmup,
        arguments.iterations,
        arguments.pipeline_iterations,
        *arguments.threads,
    ]

    if min(numbers) <= 0:
        parser.error("Counts must be positive")

    return arguments


def main() -> None:
    arguments = parse_arguments()

    if arguments.worker:
        print(json.dumps(run_worker(arguments)))
        return

    print_summary(run_benchmark(arguments))
    print(f"\nSaved: {arguments.output}")


if __name__ == "__main__":
    main()

"""Load the same Python pipeline as Streamlit. Default mode measures ASR only."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from voice_to_blog.pipeline import (
    Brief,
    DraftError,
    Speech,
    draft,
    generate,
    messages,
    request_payload,
)


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1] if values else None


def monitor(stop, stats):
    while not stop.is_set():
        try:
            result = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                timeout=3,
                text=True,
            )
            stats.append(int(result.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(0.5)


class Budget:
    """Reserve an upper bound per live request. Keep the reservation on uncertain charges."""

    def __init__(self, limit):
        self.left = limit
        self.lock = threading.Lock()

    def __call__(self, messages, *, edit=False):
        size = sum(len(m["content"].encode()) for m in messages)
        payload = request_payload(messages, edit=edit)
        reserve = (0.30 * (size + 1024) + 0.65 * payload["max_tokens"]) / 1e6
        with self.lock:
            if reserve > self.left:
                raise DraftError("Budget reached")
            self.left -= reserve
        text, cost, provider = generate(messages, edit=edit)
        if cost is not None:
            with self.lock:
                self.left += reserve - cost
        return text, cost, provider


def run_level(inputs, workers, speech, writer):
    def request(numbered):
        index, item = numbered
        timings = {}

        def measured(audio, language):
            return speech(audio, language, timings=timings)

        start = time.perf_counter()
        row = process(item, measured)
        row["elapsed_s"] = time.perf_counter() - start
        row["queue_s"] = timings.get("queue")
        row["task"] = index
        print(json.dumps({"workers": workers, **row}), file=sys.stderr, flush=True)
        return row

    def process(item, measured):
        audio, brief = item
        try:
            if writer is None:
                start = time.perf_counter()
                transcript = measured(audio, brief.language)
                if not transcript.strip():
                    raise DraftError("No speech detected")
                messages(transcript, brief)
                return {"seconds": {"total": time.perf_counter() - start}}
            result = draft(audio, brief, measured, writer)
            return {
                "seconds": result.times,
                "usd": result.price,
                "provider": result.provider,
                "calls": [asdict(c) for c in result.calls],
                "warnings": result.warnings,
            }
        except DraftError as exc:
            return {"failure": str(exc), "calls": [asdict(c) for c in exc.calls]}
        except Exception as exc:
            return {"failure": type(exc).__name__}

    stop = threading.Event()
    memory = []
    observer = threading.Thread(target=monitor, args=(stop, memory), daemon=True)
    observer.start()
    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(request, enumerate(inputs, 1)))
    wall = time.perf_counter() - start
    stop.set()
    observer.join()
    times = [x["seconds"]["total"] for x in rows if "seconds" in x]
    costs = [x["usd"] for x in rows if x.get("usd") is not None]
    calls = [c for x in rows for c in x.get("calls", [])]
    queues = [r["queue_s"] for r in rows if r["queue_s"] is not None]
    asr = [x["seconds"]["asr"] for x in rows if "asr" in x.get("seconds", {})]
    generation = [x["seconds"]["generation"] for x in rows if "generation" in x.get("seconds", {})]
    return {
        "workers": workers,
        "wall_s": wall,
        "attempts": len(rows),
        "failures": len(rows) - len(times),
        "median_s": statistics.median(times) if times else None,
        "p95_s": percentile(times, 0.95),
        "maximum_s": max(times, default=None),
        "per_min": 60 * len(times) / wall,
        "gpu_peak_mib": max(memory, default=None),
        "mean_usd": statistics.mean(costs) if costs else None,
        "reported_usd": sum(c["price"] for c in calls if c["price"] is not None),
        "unknown_prices": sum(c["price"] is None for c in calls),
        "calls": len(calls),
        "median_queue_s": statistics.median(queues) if queues else None,
        "median_asr_s": statistics.median(asr) if asr else None,
        "median_generation_s": statistics.median(generation) if generation else None,
        "timed_over_60": sum(t > 60 for t in times),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="JSON array of six local development recordings"
    )
    parser.add_argument(
        "--live", action="store_true", help="Enable 36 live tasks with up to four paid calls each"
    )
    parser.add_argument("--budget", type=float, default=0.15, help="Maximum USD for this run")
    args = parser.parse_args()
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("Budget must be positive and finite")
    load_dotenv()
    if args.live and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("OpenRouter key required for live testing")
    items = json.loads(args.manifest.read_text())
    if len(items) != 6 or any(i["split"] != "dev" for i in items):
        parser.error("Provide six development cases")
    inputs = [
        (
            (args.manifest.parent / i["audio"]).read_bytes(),
            Brief(i["language"], i["format"], i["low"], i["high"], tuple(i.get("examples", []))),
        )
        for i in items
    ]
    start = time.perf_counter()
    speech = Speech()
    load = time.perf_counter() - start
    start = time.perf_counter()
    speech(inputs[0][0], inputs[0][1].language)
    print(
        json.dumps(
            {
                "live": args.live,
                "device": speech.device,
                "load_s": load,
                "warmup_s": time.perf_counter() - start,
            }
        ),
        flush=True,
    )
    writer = Budget(args.budget) if args.live else None
    for workers in (1, 2, 4):
        print(json.dumps(run_level(inputs * 2, workers, speech, writer)), flush=True)


if __name__ == "__main__":
    main()

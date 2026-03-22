from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import threading
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run eval.py while sampling GPU power")
    parser.add_argument("--workdir", type=str, default=".")
    parser.add_argument("--model", type=str, default="deit_small_patch16_224")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["uniform_renorm", "cdfquant"], required=True)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument(
        "--use-integer-cdf",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass --use-integer-cdf to eval.py when mode=cdfquant.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--num-images", type=int, default=5000)
    parser.add_argument("--sample-ms", type=int, default=200)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--python", type=str, default="python")
    parser.add_argument("--output", type=str, default="power_eval.json")
    parser.add_argument("--log", type=str, default="power_eval.log")
    return parser.parse_args()


def _to_float(x: str) -> float:
    x = x.strip()
    if x in {"N/A", "NA", "nan", ""}:
        return float("nan")
    return float(x)


def query_gpu(gpu_index: int) -> Dict[str, float]:
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=power.draw,utilization.gpu,utilization.memory,memory.used",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 4:
        raise RuntimeError(f"Unexpected nvidia-smi output: {out}")
    return {
        "power_w": _to_float(parts[0]),
        "util_gpu": _to_float(parts[1]),
        "util_mem": _to_float(parts[2]),
        "mem_mib": _to_float(parts[3]),
    }


def nanmean(values: List[float]) -> float:
    valid = [v for v in values if not math.isnan(v)]
    return float(mean(valid)) if valid else float("nan")


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).resolve()
    output_path = Path(args.output).resolve()
    log_path = Path(args.log).resolve()

    eval_cmd = [
        args.python,
        "eval.py",
        "--model",
        args.model,
        "--data",
        args.data,
        "--no-pretrained",
        "--checkpoint",
        args.checkpoint,
        "--mode",
        args.mode,
        "--bits",
        str(args.bits),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--num-images",
        str(args.num_images),
    ]
    if args.mode == "cdfquant" and args.use_integer_cdf:
        eval_cmd.append("--use-integer-cdf")

    samples: List[Dict[str, float]] = []
    stop_event = threading.Event()

    def sampler() -> None:
        while not stop_event.is_set():
            t = time.perf_counter()
            try:
                s = query_gpu(args.gpu_index)
                s["t"] = t
                samples.append(s)
            except Exception:
                pass
            time.sleep(max(args.sample_ms, 10) / 1000.0)

    th = threading.Thread(target=sampler, daemon=True)

    print("[Info] Running:", " ".join(eval_cmd))
    print(f"[Info] Workdir: {workdir}")
    print(f"[Info] Sampling nvidia-smi every {args.sample_ms} ms on GPU {args.gpu_index}")

    t0 = time.perf_counter()
    th.start()

    proc = subprocess.Popen(
        eval_cmd,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert proc.stdout is not None
    lines: List[str] = []
    with log_path.open("w", encoding="utf-8") as logf:
        for line in proc.stdout:
            lines.append(line)
            logf.write(line)
            print(line, end="")

    ret = proc.wait()
    t1 = time.perf_counter()

    stop_event.set()
    th.join(timeout=2.0)

    elapsed_sec = t1 - t0
    text = "".join(lines)

    m_top1 = re.search(r"Top-1 Accuracy:\s*([0-9.]+)%", text)
    m_top5 = re.search(r"Top-5 Accuracy:\s*([0-9.]+)%", text)
    m_images = re.search(r"Images evaluated:\s*([0-9]+)", text)

    top1 = float(m_top1.group(1)) if m_top1 else float("nan")
    top5 = float(m_top5.group(1)) if m_top5 else float("nan")
    images = int(m_images.group(1)) if m_images else int(args.num_images)

    avg_power = nanmean([s["power_w"] for s in samples])
    avg_util_gpu = nanmean([s["util_gpu"] for s in samples])
    avg_util_mem = nanmean([s["util_mem"] for s in samples])
    peak_mem_mib = max((s["mem_mib"] for s in samples if not math.isnan(s["mem_mib"])), default=float("nan"))

    energy_j = avg_power * elapsed_sec if not math.isnan(avg_power) else float("nan")
    energy_j_per_image = energy_j / images if images > 0 and not math.isnan(energy_j) else float("nan")

    result = {
        "return_code": ret,
        "mode": args.mode,
        "use_integer_cdf": bool(args.use_integer_cdf),
        "bits": args.bits,
        "model": args.model,
        "data": args.data,
        "checkpoint": args.checkpoint,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_images": images,
        "top1": top1,
        "top5": top5,
        "elapsed_sec": elapsed_sec,
        "avg_power_w": avg_power,
        "avg_gpu_util": avg_util_gpu,
        "avg_mem_util": avg_util_mem,
        "peak_mem_mib": peak_mem_mib,
        "energy_j": energy_j,
        "energy_j_per_image": energy_j_per_image,
        "sample_count": len(samples),
        "sample_interval_ms": args.sample_ms,
        "eval_cmd": eval_cmd,
        "log_path": str(log_path),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n[Summary]")
    print(f"mode={args.mode} top1={top1:.2f}% images={images} elapsed={elapsed_sec:.2f}s")
    print(f"avg_power={avg_power:.2f}W avg_gpu_util={avg_util_gpu:.2f}% peak_mem={peak_mem_mib:.2f} MiB")
    print(f"energy={energy_j:.2f}J energy_per_image={energy_j_per_image:.6f} J/img")
    print(f"[Saved] {output_path}")
    print(f"[Saved] {log_path}")

    if ret != 0:
        raise SystemExit(ret)


if __name__ == "__main__":
    main()

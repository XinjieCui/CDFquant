from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import torch

from cdfquant import CDFQuant, UniformQuant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Micro-benchmark for attention-row quantization kernels")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--n", type=int, default=197, help="Attention row length")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", type=str, choices=["float16", "float32"], default="float16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--min-batch", type=int, default=64)
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="bench_row_ops",
        help="Output prefix for csv/json/markdown",
    )
    return parser.parse_args()


def _benchmark_cuda(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        _ = fn(x)
    torch.cuda.synchronize(device=x.device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        _ = fn(x)
    end.record()
    torch.cuda.synchronize(device=x.device)

    return start.elapsed_time(end) / float(iters)


def _benchmark_cpu(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        _ = fn(x)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn(x)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / float(iters)


def _make_input(batch: int, heads: int, n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    logits = torch.randn(batch, heads, n, n, device=device, dtype=torch.float32)
    probs = torch.softmax(logits, dim=-1).to(dtype=dtype)
    return probs


def _op_counts(n: int) -> Dict[str, Dict[str, int]]:
    # Per single attention row (length N). We only count row-dependent heavy ops.
    return {
        "uniform_renorm": {
            "fp_add": n - 1,
            "fp_div_dynamic": n,
            "int_add": 0,
            "int_sub": 0,
        },
        "cdfquant_float": {
            "fp_add": n - 1,
            "fp_div_dynamic": 0,
            "int_add": 0,
            "int_sub": 0,
        },
        "cdfquant_integer": {
            "fp_add": n - 1,
            "fp_div_dynamic": 0,
            "int_add": 0,
            "int_sub": n - 1,
        },
    }


def _to_markdown(rows: List[Dict[str, object]]) -> str:
    lines = [
        "| Method | Batch | Heads | N | ms/iter | us/row | FP Add/row | FP Div/row | INT Add/row | INT Sub/row |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {method} | {batch} | {heads} | {n} | {ms_per_iter:.6f} | {us_per_row:.6f} | {fp_add} | {fp_div_dynamic} | {int_add} | {int_sub} |".format(
                **r
            )
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    uniform = UniformQuant(bits=args.bits).to(device)
    cdf_float = CDFQuant(bits=args.bits, use_integer=False, enforce_monotone=False).to(device)
    cdf_int = CDFQuant(bits=args.bits, use_integer=True, enforce_monotone=False).to(device)

    methods: List[Tuple[str, Callable[[torch.Tensor], torch.Tensor]]] = [
        ("uniform_renorm", lambda t: uniform(t, renorm=True)),
        ("cdfquant_float", lambda t: cdf_float(t)),
        ("cdfquant_integer", lambda t: cdf_int.quantize_integer(t)[0]),
    ]

    op_counts = _op_counts(args.n)

    batch = args.batch
    x: torch.Tensor | None = None
    while batch >= args.min_batch:
        try:
            x = _make_input(batch=batch, heads=args.heads, n=args.n, dtype=dtype, device=device)
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            batch //= 2

    if x is None:
        raise RuntimeError(f"Failed to allocate input tensor down to min batch={args.min_batch}")

    bench_fn = _benchmark_cuda if device.type == "cuda" else _benchmark_cpu
    rows_per_iter = x.shape[0] * x.shape[1] * x.shape[2]

    out_rows: List[Dict[str, object]] = []
    for method_name, method_fn in methods:
        rep_ms: List[float] = []
        for _ in range(args.repeats):
            ms = bench_fn(method_fn, x, warmup=args.warmup, iters=args.iters)
            rep_ms.append(ms)

        mean_ms = float(sum(rep_ms) / len(rep_ms))
        std_ms = float(math.sqrt(sum((v - mean_ms) ** 2 for v in rep_ms) / len(rep_ms)))
        us_per_row = mean_ms * 1000.0 / float(rows_per_iter)

        row = {
            "method": method_name,
            "batch": int(x.shape[0]),
            "heads": int(x.shape[1]),
            "n": int(x.shape[2]),
            "rows_per_iter": int(rows_per_iter),
            "repeats": int(args.repeats),
            "iters": int(args.iters),
            "warmup": int(args.warmup),
            "ms_per_iter": mean_ms,
            "ms_per_iter_std": std_ms,
            "us_per_row": us_per_row,
            **op_counts[method_name],
        }
        out_rows.append(row)

    prefix = Path(args.output_prefix)
    if not prefix.is_absolute():
        prefix = Path.cwd() / prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)

    csv_path = prefix.with_suffix(".csv")
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    payload = {
        "device": str(device),
        "dtype": str(dtype),
        "bits": args.bits,
        "requested_batch": args.batch,
        "actual_batch": int(x.shape[0]),
        "heads": int(x.shape[1]),
        "n": int(x.shape[2]),
        "results": out_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_text = _to_markdown(out_rows)
    md_path.write_text(md_text + "\n", encoding="utf-8")

    print(f"[Saved] {csv_path}")
    print(f"[Saved] {json_path}")
    print(f"[Saved] {md_path}")
    print()
    print(md_text)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, List


DEFAULT_MODES = ["fp", "uniform_norenorm", "uniform_renorm", "cdfquant"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AST Speech Commands baselines across FP16 / Uniform / CDFQuant"
    )
    parser.add_argument("--workdir", type=str, default=".")
    parser.add_argument("--python", type=str, default="python")
    parser.add_argument("--data-dir", type=str, default="data/speech_commands_v2")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="weights/ast_speechcommands.pth",
    )
    parser.add_argument(
        "--label-csv",
        type=str,
        default=None,
        help="Optional explicit class-label csv. If omitted, uses AST recipe csv when available.",
    )
    parser.add_argument(
        "--ast-model-file",
        type=str,
        default="ast_repo/src/models/ast_models.py",
    )
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--audio-backend",
        type=str,
        choices=["auto", "soundfile", "sox_io", "ffmpeg", "default"],
        default="soundfile",
    )
    parser.add_argument("--norm-scale", type=float, default=2.0)
    parser.add_argument("--model-size", type=str, default="base384")
    parser.add_argument("--input-fdim", type=int, default=128)
    parser.add_argument("--input-tdim", type=int, default=100)
    parser.add_argument("--fstride", type=int, default=10)
    parser.add_argument("--tstride", type=int, default=10)
    parser.add_argument(
        "--cdf-order",
        type=str,
        choices=["original", "random"],
        default="original",
    )
    parser.add_argument("--cdf-perm-seed", type=int, default=0)
    parser.add_argument(
        "--use-integer-cdf",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--collect-emax",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--emax-layers", type=int, nargs="+", default=[3, 6, 9])
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument(
        "--modes",
        type=str,
        nargs="+",
        default=DEFAULT_MODES,
        choices=DEFAULT_MODES,
        help="Modes to run in sequence.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/speech",
        help="Directory for logs and JSON summaries.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional custom run name. Defaults to ast_baseline_b<bits>_<split>.",
    )
    parser.add_argument(
        "--enforce-monotone",
        action="store_true",
        default=False,
        help="Pass --enforce-monotone through to eval_ast.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print commands without executing them.",
    )
    return parser.parse_args()


def _resolve_from_workdir(workdir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    return (workdir / path).resolve()


def _default_label_csv(workdir: Path) -> Path | None:
    candidate = workdir / "ast_repo" / "egs" / "speechcommands" / "data" / "speechcommands_class_labels_indices.csv"
    if candidate.is_file():
        return candidate.resolve()
    return None


def _build_eval_cmd(
    args: argparse.Namespace,
    workdir: Path,
    mode: str,
    result_json: Path,
) -> List[str]:
    cmd = [
        args.python,
        "eval_ast.py",
        "--mode",
        mode,
        "--bits",
        str(args.bits),
        "--checkpoint",
        str(_resolve_from_workdir(workdir, args.checkpoint)),
        "--data-dir",
        str(_resolve_from_workdir(workdir, args.data_dir)),
        "--ast-model-file",
        str(_resolve_from_workdir(workdir, args.ast_model_file)),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--audio-backend",
        args.audio_backend,
        "--split",
        args.split,
        "--norm-scale",
        str(args.norm_scale),
        "--model-size",
        args.model_size,
        "--input-fdim",
        str(args.input_fdim),
        "--input-tdim",
        str(args.input_tdim),
        "--fstride",
        str(args.fstride),
        "--tstride",
        str(args.tstride),
        "--cdf-order",
        args.cdf_order,
        "--cdf-perm-seed",
        str(args.cdf_perm_seed),
        "--result-json",
        str(result_json),
    ]

    label_csv = (
        _resolve_from_workdir(workdir, args.label_csv)
        if args.label_csv is not None
        else _default_label_csv(workdir)
    )
    if label_csv is not None:
        cmd.extend(["--label-csv", str(label_csv)])

    if args.num_samples is not None:
        cmd.extend(["--num-samples", str(args.num_samples)])
    if args.use_integer_cdf:
        cmd.append("--use-integer-cdf")
    if args.collect_emax:
        emax_output = result_json.with_name(f"{result_json.stem}_emax.pt")
        cmd.extend(
            [
                "--collect-emax",
                "--emax-output",
                str(emax_output),
                "--emax-layers",
                *[str(x) for x in args.emax_layers],
            ]
        )
    if args.enforce_monotone:
        cmd.append("--enforce-monotone")
    return cmd


def _mode_summary_from_payload(payload: Dict[str, object], mode: str) -> Dict[str, object]:
    results = payload.get("results")
    if not isinstance(results, dict):
        raise RuntimeError("Missing 'results' in eval_ast JSON payload")

    result = results.get(mode)
    if not isinstance(result, dict):
        raise RuntimeError(f"Missing mode '{mode}' in eval_ast JSON payload")
    return result


def main() -> None:
    args = parse_args()
    workdir = _resolve_from_workdir(Path.cwd(), args.workdir)
    output_dir = _resolve_from_workdir(workdir, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or f"ast_baseline_b{args.bits}_{args.split}"
    summary_path = output_dir / f"{run_name}.json"

    runs: List[Dict[str, object]] = []
    results: Dict[str, Dict[str, object]] = {}

    for mode in args.modes:
        mode_json = output_dir / f"{run_name}_{mode}.json"
        mode_log = output_dir / f"{run_name}_{mode}.log"
        cmd = _build_eval_cmd(args=args, workdir=workdir, mode=mode, result_json=mode_json)

        print("[Run]", mode)
        print(" ".join(cmd))
        print(f"[Log] {mode_log}")

        runs.append(
            {
                "mode": mode,
                "eval_cmd": cmd,
                "result_json": str(mode_json),
                "log_path": str(mode_log),
            }
        )

        if args.dry_run:
            continue

        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert proc.stdout is not None
        with mode_log.open("w", encoding="utf-8") as logf:
            for line in proc.stdout:
                print(line, end="")
                logf.write(line)

        ret = proc.wait()
        if ret != 0:
            raise SystemExit(ret)

        payload = json.loads(mode_json.read_text(encoding="utf-8"))
        results[mode] = _mode_summary_from_payload(payload, mode)

    summary = {
        "task": "ast_speechcommands_baseline_suite",
        "run_name": run_name,
        "workdir": str(workdir),
        "bits": args.bits,
        "split": args.split,
        "modes": list(args.modes),
        "checkpoint": str(_resolve_from_workdir(workdir, args.checkpoint)),
        "data_dir": str(_resolve_from_workdir(workdir, args.data_dir)),
        "ast_model_file": str(_resolve_from_workdir(workdir, args.ast_model_file)),
        "label_csv": (
            str(_resolve_from_workdir(workdir, args.label_csv))
            if args.label_csv is not None
            else (
                str(_default_label_csv(workdir))
                if _default_label_csv(workdir) is not None
                else None
            )
        ),
        "audio_backend": args.audio_backend,
        "norm_scale": args.norm_scale,
        "cdf_order": args.cdf_order,
        "cdf_perm_seed": args.cdf_perm_seed,
        "use_integer_cdf": bool(args.use_integer_cdf),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_samples": args.num_samples,
        "enforce_monotone": bool(args.enforce_monotone),
        "collect_emax": bool(args.collect_emax),
        "emax_layers": list(args.emax_layers),
        "dry_run": bool(args.dry_run),
        "runs": runs,
        "results": results,
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Saved] {summary_path}")

    if args.dry_run:
        print("[Info] Dry run only. No experiments were executed.")
        return

    print()
    print("Summary")
    for mode in args.modes:
        result = results[mode]
        print(f"{mode:<18} acc={float(result['accuracy']):.2f}%")


if __name__ == "__main__":
    main()

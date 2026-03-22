from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal

import timm
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from cdfquant import compute_emax, patch_model_with_cdfquant, unpatch_model_with_cdfquant

try:
    from safetensors.torch import load_file as _safetensors_load_file
except Exception:
    _safetensors_load_file = None

EvalMode = Literal[
    "fp",
    "uniform_norenorm",
    "uniform_renorm",
    "cdfquant",
    "repq_plugin",
    "adalog_plugin",
    "agqb_plugin",
]


@dataclass
class EvalResult:
    mode: EvalMode
    bits: int
    num_images: int
    top1: float
    top5: float
    emax_stats: Dict[int, Dict[str, float]] | None = None
    emax_path: str | None = None


def _is_timm_attention_module(module: nn.Module) -> bool:
    return (
        module.__class__.__name__ == "Attention"
        and module.__class__.__module__.startswith("timm.")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ImageNet-1K evaluation with CDFQuant")
    parser.add_argument("--model", type=str, default="deit_small_patch16_224")
    parser.add_argument("--data", type=str, required=True, help="Path to ImageNet val directory")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load timm pretrained weights (requires cache or network).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional local checkpoint path to load after model creation.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="fp",
        choices=[
            "fp",
            "uniform_norenorm",
            "uniform_renorm",
            "cdfquant",
            "repq_plugin",
            "adalog_plugin",
            "agqb_plugin",
            "all",
        ],
    )
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument(
        "--repq-calib-data",
        type=str,
        default=None,
        help="Optional calibration data directory for plugin baselines; defaults to --data.",
    )
    parser.add_argument(
        "--repq-calib-images",
        type=int,
        default=320,
        help="Number of calibration images for plugin baselines.",
    )
    parser.add_argument(
        "--repq-calib-batch-size",
        type=int,
        default=64,
        help="Calibration batch size for plugin baselines.",
    )
    parser.add_argument(
        "--cdf-order",
        type=str,
        choices=["original", "random"],
        default="original",
        help="Order used by CDFQuant along the key dimension.",
    )
    parser.add_argument(
        "--cdf-perm-seed",
        type=int,
        default=0,
        help="Seed for random permutation order when --cdf-order=random.",
    )
    parser.add_argument(
        "--order-ablation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run order ablation: original order vs random permutations.",
    )
    parser.add_argument(
        "--ablation-seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Random seeds used in order ablation.",
    )
    parser.add_argument(
        "--enforce-monotone",
        action="store_true",
        default=False,
        help="Enable cummax monotonicity enforcement in CDFQuant.",
    )
    parser.add_argument(
        "--use-integer-cdf",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use integer CDF quantization path in CDFQuant.",
    )
    parser.add_argument(
        "--cummax-ablation",
        action="store_true",
        default=False,
        help="Run direct_round vs cummax_round ablation for CDFQuant.",
    )
    parser.add_argument(
        "--collect-emax",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect E_max stats on selected attention layers",
    )
    parser.add_argument(
        "--emax-layers",
        type=int,
        nargs="+",
        default=[3, 6, 9],
        help="Attention layer indices for E_max collection",
    )
    parser.add_argument("--emax-output", type=str, default="emax_results.pt")
    return parser.parse_args()


def build_imagefolder_loader(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    num_images: int | None,
    device: torch.device,
) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    dataset = datasets.ImageFolder(data_dir, transform=transform)
    if num_images is not None:
        if num_images <= 0:
            raise ValueError(f"--num-images must be positive, got {num_images}")
        num_images = min(num_images, len(dataset))
        dataset = Subset(dataset, list(range(num_images)))

    pin_memory = device.type == "cuda"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def build_dataloader(args: argparse.Namespace, device: torch.device) -> DataLoader:
    return build_imagefolder_loader(
        data_dir=args.data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_images=args.num_images,
        device=device,
    )


def build_repq_calibration_loader(
    args: argparse.Namespace,
    device: torch.device,
) -> DataLoader | None:
    if args.repq_calib_images is None or args.repq_calib_images <= 0:
        return None
    calib_data = args.repq_calib_data or args.data
    return build_imagefolder_loader(
        data_dir=calib_data,
        batch_size=args.repq_calib_batch_size,
        num_workers=args.num_workers,
        num_images=args.repq_calib_images,
        device=device,
    )


def get_attention_modules(model: nn.Module) -> List[nn.Module]:
    return [m for m in model.modules() if _is_timm_attention_module(m)]


def disable_fused_attention(model: nn.Module) -> int:
    """Disable timm fused attention path so attn_drop-based quantization can run."""
    changed = 0
    for module in model.modules():
        if hasattr(module, "fused_attn"):
            try:
                if bool(getattr(module, "fused_attn")):
                    setattr(module, "fused_attn", False)
                    changed += 1
            except Exception:
                continue
    return changed


def _load_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, Tensor]:
    ckpt_suffix = Path(checkpoint_path).suffix.lower()
    if ckpt_suffix == ".safetensors":
        if _safetensors_load_file is None:
            raise RuntimeError(
                "Loading .safetensors requires package `safetensors`. "
                "Install it with: pip install safetensors"
            )
        checkpoint = _safetensors_load_file(checkpoint_path, device="cpu")
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    cleaned: Dict[str, Tensor] = {}
    for key, value in checkpoint.items():
        if not torch.is_tensor(value):
            continue
        cleaned[key[7:] if key.startswith("module.") else key] = value
    return cleaned


def build_model(args: argparse.Namespace) -> nn.Module:
    print(f"[Info] Creating model: {args.model} (pretrained={args.pretrained})")
    try:
        model = timm.create_model(args.model, pretrained=args.pretrained)
    except Exception as exc:
        if args.pretrained:
            raise RuntimeError(
                "Failed to load pretrained weights. Network/cached weights unavailable. "
                "Use --no-pretrained or provide --checkpoint /path/to/weights.pth."
            ) from exc
        raise

    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        print(f"[Info] Loading checkpoint: {ckpt_path}")
        state_dict = _load_checkpoint_state_dict(str(ckpt_path))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(
            f"[Info] Checkpoint loaded. missing_keys={len(missing)}, "
            f"unexpected_keys={len(unexpected)}"
        )

    return model


def apply_quant_mode(model: nn.Module, mode: EvalMode, args: argparse.Namespace) -> nn.Module:
    if mode == "fp":
        return patch_model_with_cdfquant(
            model,
            bits=args.bits,
            mode="fp",
            enforce_monotone=args.enforce_monotone,
        )
    if mode == "uniform_norenorm":
        return patch_model_with_cdfquant(
            model,
            bits=args.bits,
            mode="uniform",
            uniform_renorm=False,
            enforce_monotone=args.enforce_monotone,
        )
    if mode == "uniform_renorm":
        return patch_model_with_cdfquant(
            model,
            bits=args.bits,
            mode="uniform",
            uniform_renorm=True,
            enforce_monotone=args.enforce_monotone,
        )
    if mode == "cdfquant":
        return patch_model_with_cdfquant(
            model,
            bits=args.bits,
            mode="cdfquant",
            enforce_monotone=args.enforce_monotone,
            use_integer_cdf=args.use_integer_cdf,
            cdf_order=args.cdf_order,
            cdf_perm_seed=args.cdf_perm_seed,
        )
    if mode == "repq_plugin":
        return patch_model_with_cdfquant(
            model,
            bits=args.bits,
            mode="repqlog",
            enforce_monotone=args.enforce_monotone,
        )
    if mode == "adalog_plugin":
        return patch_model_with_cdfquant(
            model,
            bits=args.bits,
            mode="adalog",
            enforce_monotone=args.enforce_monotone,
        )
    if mode == "agqb_plugin":
        return patch_model_with_cdfquant(
            model,
            bits=args.bits,
            mode="agqb",
            enforce_monotone=args.enforce_monotone,
        )
    raise ValueError(f"Unsupported mode: {mode}")


@torch.no_grad()
def calibrate_repq_plugin(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> None:
    for images, _target in tqdm(dataloader, desc="Calibrate [repq_plugin]", leave=False):
        images = images.to(device, non_blocking=True)
        _ = model(images)


def _iter_patched_attn_drops(model: nn.Module) -> List[nn.Module]:
    drops: List[nn.Module] = []
    for module, _original in getattr(model, "_cdfquant_patch_records", []):
        attn_drop = getattr(module, "attn_drop", None)
        if isinstance(attn_drop, nn.Module):
            drops.append(attn_drop)
    return drops


@torch.no_grad()
def calibrate_search_plugin(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    mode_name: str,
) -> None:
    drops = _iter_patched_attn_drops(model)
    for drop in drops:
        if hasattr(drop, "begin_calibration"):
            drop.begin_calibration()

    for images, _target in tqdm(dataloader, desc=f"Calibrate [{mode_name}]", leave=False):
        images = images.to(device, non_blocking=True)
        _ = model(images)

    for idx, drop in enumerate(drops):
        if hasattr(drop, "finish_calibration"):
            drop.finish_calibration()
        if hasattr(drop, "calibration_summary"):
            summary = drop.calibration_summary()
            if summary is not None:
                if "q" in summary:
                    print(
                        f"[Info] {mode_name} layer {idx}: q={summary['q']}, "
                        f"samples={summary['num_samples']}, calibrated={summary['calibrated']}"
                    )
                elif "n" in summary:
                    print(
                        f"[Info] {mode_name} layer {idx}: n={summary['n']}, "
                        f"samples={summary['num_samples']}, calibrated={summary['calibrated']}"
                    )


class EmaxCollector:
    def __init__(self, model: nn.Module, layer_indices: Iterable[int]) -> None:
        self.records: Dict[int, List[Tensor]] = {}
        self.handles: List[torch.utils.hooks.RemovableHandle] = []

        attn_modules = get_attention_modules(model)
        for layer_idx in layer_indices:
            if layer_idx < 0 or layer_idx >= len(attn_modules):
                continue
            attn_module = attn_modules[layer_idx]
            if not hasattr(attn_module, "attn_drop"):
                continue

            self.records[layer_idx] = []
            handle = attn_module.attn_drop.register_forward_hook(
                self._build_hook(layer_idx)
            )
            self.handles.append(handle)

    def _build_hook(self, layer_idx: int):
        def hook(_module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            if not inputs:
                return
            original = inputs[0]
            quantized = output
            if not torch.is_tensor(original) or not torch.is_tensor(quantized):
                return
            if original.ndim != 4 or quantized.ndim != 4:
                return

            emax = compute_emax(original.detach(), quantized.detach())
            self.records[layer_idx].append(emax.cpu())

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@torch.no_grad()
def evaluate(
    args: argparse.Namespace,
    mode: EvalMode,
    dataloader: DataLoader,
    device: torch.device,
    run_tag: str | None = None,
    calibration_loader: DataLoader | None = None,
) -> EvalResult:
    model = build_model(args)

    # Use the same non-fused attention path across all modes for fair comparison.
    disabled = disable_fused_attention(model)
    print(f"[Info] Disabled fused attention on {disabled} layers.")

    model = apply_quant_mode(model, mode, args)
    patched = len(getattr(model, "_cdfquant_patch_records", []))
    print(f"[Info] Patched attention modules: {patched}")
    model.eval().to(device)

    if mode == "repq_plugin" and calibration_loader is not None:
        print(
            "[Info] Running repq_plugin calibration on "
            f"{len(calibration_loader.dataset)} images."
        )
        calibrate_repq_plugin(model, calibration_loader, device)
    if mode == "adalog_plugin" and calibration_loader is not None:
        print(
            "[Info] Running adalog_plugin calibration on "
            f"{len(calibration_loader.dataset)} images."
        )
        calibrate_search_plugin(model, calibration_loader, device, "adalog_plugin")
    if mode == "agqb_plugin" and calibration_loader is not None:
        print(
            "[Info] Running agqb_plugin calibration on "
            f"{len(calibration_loader.dataset)} images."
        )
        calibrate_search_plugin(model, calibration_loader, device, "agqb_plugin")

    collector: EmaxCollector | None = None
    if args.collect_emax:
        collector = EmaxCollector(model, args.emax_layers)

    total = 0
    correct1 = 0.0
    correct5 = 0.0

    try:
        pbar = tqdm(dataloader, desc=f"Eval [{mode}]", leave=False)
        for images, target in pbar:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            output = model(images)
            if isinstance(output, (tuple, list)):
                output = output[0]

            top5 = output.topk(5, dim=1).indices
            correct1 += (top5[:, 0] == target).sum().item()
            correct5 += (top5 == target.unsqueeze(1)).any(dim=1).sum().item()
            total += target.size(0)
    finally:
        if collector is not None:
            collector.close()
        unpatch_model_with_cdfquant(model)

    top1 = (correct1 / total) * 100.0
    top5_acc = (correct5 / total) * 100.0

    emax_stats: Dict[int, Dict[str, float]] | None = None
    emax_path: str | None = None

    if collector is not None:
        emax_stats = {}
        layer_tensors: Dict[int, Tensor] = {}
        bound = 1.0 / (2.0 * ((1 << args.bits) - 1))

        for layer_idx, chunks in collector.records.items():
            if not chunks:
                continue
            layer_emax = torch.cat(chunks, dim=0)
            layer_tensors[layer_idx] = layer_emax
            emax_stats[layer_idx] = {
                "mean": float(layer_emax.mean().item()),
                "max": float(layer_emax.max().item()),
                "theoretical_bound": float(bound),
            }

        output_path = Path(args.emax_output)
        if run_tag is not None:
            output_path = output_path.with_name(
                f"{output_path.stem}_{run_tag}{output_path.suffix or '.pt'}"
            )
        elif mode != args.mode:
            output_path = output_path.with_name(
                f"{output_path.stem}_{mode}{output_path.suffix or '.pt'}"
            )

        save_obj = {
            "model": args.model,
            "mode": mode,
            "bits": args.bits,
            "layers": layer_tensors,
            "cdf_order": args.cdf_order,
            "cdf_perm_seed": args.cdf_perm_seed,
        }
        torch.save(save_obj, output_path)
        emax_path = str(output_path)

    return EvalResult(
        mode=mode,
        bits=args.bits,
        num_images=total,
        top1=top1,
        top5=top5_acc,
        emax_stats=emax_stats,
        emax_path=emax_path,
    )


def print_result(result: EvalResult, model_name: str) -> None:
    print(f"Model: {model_name}")
    print(f"Mode: {result.mode} ({result.bits}-bit)")
    print(f"Images evaluated: {result.num_images}")
    print(f"Top-1 Accuracy: {result.top1:.2f}%")
    print(f"Top-5 Accuracy: {result.top5:.2f}%")

    if result.emax_stats is not None:
        for layer_idx in sorted(result.emax_stats):
            stats = result.emax_stats[layer_idx]
            print(
                f"E_max stats (layer {layer_idx}): "
                f"mean={stats['mean']:.4f}, "
                f"max={stats['max']:.4f}, "
                f"theoretical_bound={stats['theoretical_bound']:.4f}"
            )
        if result.emax_path is not None:
            print(f"E_max saved to {result.emax_path}")


def run_all_modes(
    args: argparse.Namespace,
    dataloader: DataLoader,
    device: torch.device,
) -> None:
    modes: List[EvalMode] = [
        "fp",
        "uniform_norenorm",
        "uniform_renorm",
        "cdfquant",
        "repq_plugin",
        "adalog_plugin",
        "agqb_plugin",
    ]

    results: List[EvalResult] = []
    for mode in modes:
        calibration_loader = (
            build_repq_calibration_loader(args, device)
            if mode in ("repq_plugin", "adalog_plugin", "agqb_plugin")
            else None
        )
        result = evaluate(
            args=args,
            mode=mode,
            dataloader=dataloader,
            device=device,
            calibration_loader=calibration_loader,
        )
        results.append(result)

        print_result(result, args.model)
        print()

    print("Summary (Top-1 / Top-5)")
    print("mode                top1(%)   top5(%)")
    print("--------------------------------------")
    for result in results:
        print(f"{result.mode:<18} {result.top1:>7.2f}   {result.top5:>7.2f}")


def _clone_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(**vars(args))


def _mean_std(values: List[float]) -> tuple[float, float]:
    t = torch.tensor(values, dtype=torch.float64)
    mean = float(t.mean().item())
    std = float(t.std(unbiased=True).item()) if t.numel() > 1 else 0.0
    return mean, std


def run_cummax_ablation(
    args: argparse.Namespace,
    dataloader: DataLoader,
    device: torch.device,
) -> None:
    direct_args = _clone_args(args)
    direct_args.mode = "cdfquant"
    direct_args.enforce_monotone = False
    direct_result = evaluate(
        args=direct_args,
        mode="cdfquant",
        dataloader=dataloader,
        device=device,
        run_tag="cdfquant_direct_round",
    )

    cummax_args = _clone_args(args)
    cummax_args.mode = "cdfquant"
    cummax_args.enforce_monotone = True
    cummax_result = evaluate(
        args=cummax_args,
        mode="cdfquant",
        dataloader=dataloader,
        device=device,
        run_tag="cdfquant_cummax_round",
    )

    delta_top1 = cummax_result.top1 - direct_result.top1
    delta_top5 = cummax_result.top5 - direct_result.top5

    print()
    print(
        "=== Cummax Ablation "
        f"({args.model}, {args.bits}-bit, {direct_result.num_images} images) ==="
    )
    print(
        f"direct_round:  Top-1 = {direct_result.top1:.2f}%, "
        f"Top-5 = {direct_result.top5:.2f}%"
    )
    print(
        f"cummax_round:  Top-1 = {cummax_result.top1:.2f}%, "
        f"Top-5 = {cummax_result.top5:.2f}%"
    )
    print(
        f"Delta (cummax - direct): Top-1 = {delta_top1:.2f}%, "
        f"Top-5 = {delta_top5:.2f}%"
    )


def run_order_ablation(
    args: argparse.Namespace,
    dataloader: DataLoader,
    device: torch.device,
) -> None:
    if args.mode not in ("cdfquant", "all"):
        print(
            "[Warn] --order-ablation is designed for CDFQuant. "
            f"Current --mode={args.mode}; forcing CDFQuant ablation only."
        )
    if len(args.ablation_seeds) < 1:
        raise ValueError("--ablation-seeds must contain at least one seed")

    print("Order Ablation (CDFQuant)")
    print(f"Model: {args.model}")
    print(f"Bits: {args.bits}")
    print(f"Seeds: {args.ablation_seeds}")
    print()

    original_args = _clone_args(args)
    original_args.mode = "cdfquant"
    original_args.cdf_order = "original"
    original_args.cdf_perm_seed = 0
    original_result = evaluate(
        args=original_args,
        mode="cdfquant",
        dataloader=dataloader,
        device=device,
        run_tag="cdfquant_original",
    )
    print(
        f"Original order      Top-1: {original_result.top1:.2f}%   "
        f"Top-5: {original_result.top5:.2f}%"
    )

    random_results: List[EvalResult] = []
    for seed in args.ablation_seeds:
        rand_args = _clone_args(args)
        rand_args.mode = "cdfquant"
        rand_args.cdf_order = "random"
        rand_args.cdf_perm_seed = int(seed)

        result = evaluate(
            args=rand_args,
            mode="cdfquant",
            dataloader=dataloader,
            device=device,
            run_tag=f"cdfquant_rand_seed{seed}",
        )
        random_results.append(result)
        print(
            f"Random seed={seed:<3}   Top-1: {result.top1:.2f}%   "
            f"Top-5: {result.top5:.2f}%"
        )

    rand_top1 = [r.top1 for r in random_results]
    rand_top5 = [r.top5 for r in random_results]
    mean_top1, std_top1 = _mean_std(rand_top1)
    mean_top5, std_top5 = _mean_std(rand_top5)

    print()
    print(f"Random permutation summary (n={len(random_results)}):")
    print(f"Top-1: {mean_top1:.2f} ± {std_top1:.2f}")
    print(f"Top-5: {mean_top5:.2f} ± {std_top5:.2f}")
    print()
    print(
        "Delta vs original (random_mean - original): "
        f"Top-1 {mean_top1 - original_result.top1:+.2f}, "
        f"Top-5 {mean_top5 - original_result.top5:+.2f}"
    )


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"[Info] Device: {device}")
    print(f"[Info] Loading dataset from: {args.data}")
    dataloader = build_dataloader(args, device)
    print(f"[Info] Images to evaluate: {len(dataloader.dataset)}")
    if args.pretrained and args.checkpoint is None:
        print("[Info] Using timm pretrained weights (cache/network required).")
    if args.checkpoint is not None:
        print(f"[Info] Checkpoint override: {args.checkpoint}")
    print(f"[Info] CDF order: {args.cdf_order} (seed={args.cdf_perm_seed})")
    print(f"[Info] enforce_monotone: {args.enforce_monotone}")
    print(f"[Info] use_integer_cdf: {args.use_integer_cdf}")
    if args.mode in ("repq_plugin", "adalog_plugin", "agqb_plugin") or args.mode == "all":
        calib_data = args.repq_calib_data or args.data
        print(f"[Info] plugin calibration data: {calib_data}")
        print(f"[Info] plugin calibration images: {args.repq_calib_images}")

    if args.cummax_ablation:
        run_cummax_ablation(args=args, dataloader=dataloader, device=device)
    elif args.order_ablation:
        run_order_ablation(args=args, dataloader=dataloader, device=device)
    elif args.mode == "all":
        run_all_modes(args=args, dataloader=dataloader, device=device)
    else:
        calibration_loader = (
            build_repq_calibration_loader(args, device)
            if args.mode in ("repq_plugin", "adalog_plugin", "agqb_plugin")
            else None
        )
        result = evaluate(
            args=args,
            mode=args.mode,
            dataloader=dataloader,
            device=device,
            calibration_loader=calibration_loader,
        )
        print_result(result, args.model)


if __name__ == "__main__":
    main()

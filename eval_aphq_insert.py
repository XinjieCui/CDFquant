from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import timm
import torch
import torchvision.datasets as datasets
from torch import nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent
APHQ_ROOT = Path(os.environ.get("APHQ_VIT_ROOT", ROOT / "APHQ-ViT")).expanduser().resolve()
if not APHQ_ROOT.is_dir():
    raise FileNotFoundError(
        "APHQ-ViT dir not found. "
        f"Looked for: {APHQ_ROOT}. "
        "Clone APHQ-ViT next to this repo or set APHQ_VIT_ROOT to the repo root."
    )
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(APHQ_ROOT) not in sys.path:
    sys.path.insert(0, str(APHQ_ROOT))

from cdfquant import patch_model_with_cdfquant
from utils.wrap_net import wrap_modules_in_net
from utils.test_utils import validate
import utils.datasets as mydatasets


MODEL_ZOO: Dict[str, str] = {
    "deit_small": "deit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
}

CONFIG_PATHS: Dict[int, Path] = {
    3: APHQ_ROOT / "configs" / "3bit" / "best.py",
    4: APHQ_ROOT / "configs" / "4bit" / "best.py",
}

HF_CHECKPOINTS: Dict[tuple[str, int], str] = {
    ("deit_small", 3): "3bit/deit_small_w3_a3_optimsize_1024_hessian_perturb_qdrop_recon.pth",
    ("deit_small", 4): "4bit/deit_small_w4_a4_optimsize_1024_hessian_perturb_qdrop_recon.pth",
    ("vit_base", 3): "3bit/vit_base_w3_a3_optimsize_1024_hessian_perturb_qdrop_recon.pth",
    ("vit_base", 4): "4bit/vit_base_w4_a4_optimsize_1024_hessian_perturb_qdrop_recon.pth",
}


@dataclass
class EvalMetrics:
    top1: float
    top5: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate official APHQ-ViT checkpoints before/after CDFQuant insertion."
    )
    parser.add_argument("--model", choices=sorted(MODEL_ZOO.keys()), required=True)
    parser.add_argument("--bits", choices=[3, 4], type=int, required=True)
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="ImageNet root containing train/ and val/.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional local APHQ optimized checkpoint path.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(ROOT / "weights" / "aphq"),
        help="Directory used to cache downloaded official checkpoints.",
    )
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--calib-size", type=int, default=128)
    parser.add_argument("--calib-batch-size", type=int, default=32)
    parser.add_argument("--calib-seed", type=int, default=3407)
    parser.add_argument(
        "--eval-mode",
        choices=["before", "after", "both"],
        default="both",
    )
    parser.add_argument(
        "--result-json",
        type=str,
        default=None,
        help="Optional output path for structured before/after results.",
    )
    return parser.parse_args()


def import_config(bits: int):
    config_path = CONFIG_PATHS[bits]
    spec = importlib.util.spec_from_file_location(f"aphq_config_{bits}bit", config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to import APHQ config from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Config()


def ensure_checkpoint(model: str, bits: int, checkpoint: str | None, cache_dir: str) -> Path:
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        return ckpt_path

    rel_path = HF_CHECKPOINTS[(model, bits)]
    dst = Path(cache_dir) / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return dst

    url = f"https://huggingface.co/goatwu/APHQ-ViT/resolve/main/{rel_path}?download=true"
    tmp_path = dst.with_suffix(dst.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            print(f"Downloading official APHQ checkpoint (attempt {attempt}/3): {url}")
            with urllib.request.urlopen(url) as response, open(tmp_path, "wb") as handle:
                expected_size = response.headers.get("Content-Length")
                total_written = 0
                while True:
                    chunk = response.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    total_written += len(chunk)
            if expected_size is not None and total_written != int(expected_size):
                raise IOError(
                    f"incomplete download: expected {expected_size} bytes, got {total_written}"
                )
            tmp_path.replace(dst)
            return dst
        except Exception as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"Download attempt {attempt} failed: {exc}")
            time.sleep(2)
    assert last_error is not None
    raise last_error
    return dst


def build_val_loader(
    model: nn.Module,
    data_root: str,
    batch_size: int,
    num_workers: int,
    num_images: int | None,
) -> DataLoader:
    generator = mydatasets.ViTImageNetLoaderGenerator(
        data_root,
        val_batch_size=batch_size,
        num_workers=num_workers,
        kwargs={"model": model},
    )
    dataset = generator.val_set
    if num_images is not None:
        if num_images <= 0:
            raise ValueError(f"--num-images must be positive, got {num_images}")
        dataset = Subset(dataset, list(range(min(num_images, len(dataset)))))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def build_calib_loader(
    model: nn.Module,
    data_root: str,
    num_workers: int,
    calib_size: int,
    calib_batch_size: int,
    calib_seed: int,
) -> DataLoader:
    generator = mydatasets.ViTImageNetLoaderGenerator(
        data_root,
        val_batch_size=calib_batch_size,
        num_workers=num_workers,
        kwargs={"model": model},
    )
    return generator.calib_loader(
        num=calib_size,
        batch_size=calib_batch_size,
        seed=calib_seed,
    )


def prepare_mlp_reconstruction(model: nn.Module) -> None:
    for name, module in model.named_modules():
        if name.split(".")[-1] == "mlp":
            module.act = nn.ReLU()


def build_wrapped_model(model_name: str, bits: int, device: torch.device) -> nn.Module:
    cfg = import_config(bits)
    base_model = timm.create_model(MODEL_ZOO[model_name], pretrained=False)
    prepare_mlp_reconstruction(base_model)
    wrapped = wrap_modules_in_net(base_model, cfg, reparam=False, recon=True)
    wrapped.to(device)
    wrapped.eval()
    return wrapped


def load_quantized_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    for name, module in model.named_modules():
        if hasattr(module, "mode"):
            module.calibrated = True
            module.mode = "quant_forward"
        if isinstance(module, nn.Linear) and "reduction" in name:
            module.bias = nn.Parameter(torch.zeros(module.out_features))
        for attr in ("a_quantizer", "w_quantizer", "A_quantizer", "B_quantizer"):
            if not hasattr(module, attr):
                continue
            quantizer = getattr(module, attr)
            if hasattr(quantizer, "inited"):
                quantizer.inited = True
            scale_name = f"{name}.{attr}.scale"
            if hasattr(quantizer, "scale") and scale_name in checkpoint:
                ckpt_scale = checkpoint[scale_name]
                if tuple(quantizer.scale.shape) != tuple(ckpt_scale.shape):
                    quantizer.scale = nn.Parameter(torch.zeros_like(ckpt_scale))
                quantizer.scale.data.copy_(ckpt_scale.clone())

    result = model.load_state_dict(checkpoint, strict=False)
    print(result)
    model.to(device)
    model.eval()
    return model


def apply_cdfquant_to_aphq(model: nn.Module, bits: int) -> int:
    patch_model_with_cdfquant(model, bits=bits, mode="cdfquant")
    replaced = 0
    for module in model.modules():
        if (
            module.__class__.__name__ == "Attention"
            and module.__class__.__module__.startswith("timm.")
            and hasattr(module, "matmul2")
            and hasattr(module.matmul2, "A_quantizer")
        ):
            module.matmul2.A_quantizer = nn.Identity()
            replaced += 1
    return replaced


def _collect_double_input_and_output(module: nn.Module):
    def out_hook(mod: nn.Module, inp, outp):
        if mod.tmp_out is None:
            mod.tmp_out = []
        mod.tmp_out.append(outp.detach().cpu())

    def inp_hook(mod: nn.Module, inp, outp):
        if mod.tmp_input is None:
            mod.tmp_input = [[], []]
        mod.tmp_input[0].append(inp[0].detach().cpu())
        mod.tmp_input[1].append(inp[1].detach().cpu())

    return out_hook, inp_hook


def recalibrate_inserted_matmul2(
    model: nn.Module,
    data_root: str,
    num_workers: int,
    calib_size: int,
    calib_batch_size: int,
    calib_seed: int,
    device: torch.device,
) -> int:
    target_modules = []
    for module in model.modules():
        if (
            module.__class__.__name__ == "Attention"
            and module.__class__.__module__.startswith("timm.")
            and hasattr(module, "matmul2")
            and hasattr(module.matmul2, "metric")
            and hasattr(module.matmul2, "_search_best_B_scale")
        ):
            target_modules.append(module.matmul2)

    calib_loader = build_calib_loader(
        model=model,
        data_root=data_root,
        num_workers=num_workers,
        calib_size=calib_size,
        calib_batch_size=calib_batch_size,
        calib_seed=calib_seed,
    )

    for module in target_modules:
        module.mode = "raw"
        module.tmp_input = None
        module.tmp_out = None
        out_hook, inp_hook = _collect_double_input_and_output(module)
        hooks = [
            module.register_forward_hook(out_hook),
            module.register_forward_hook(inp_hook),
        ]

        with torch.no_grad():
            for inp, _ in calib_loader:
                model(inp.to(device))

        for hook in hooks:
            hook.remove()

        module.raw_input = [torch.cat(part, dim=0) for part in module.tmp_input]
        module.raw_out = torch.cat(module.tmp_out, dim=0)
        module.tmp_input = None
        module.tmp_out = None

        with torch.no_grad():
            module._initialize_calib_parameters()
            B_uppers_candidates, B_lowers_candidates = module.calculate_percentile_candidates(
                module.raw_input[1].cuda(), l=0.99, r=0.99999
            )
            B_scale_candidates = (
                (B_uppers_candidates - B_lowers_candidates) / (2 * module.B_quantizer.n_levels - 1)
            ).contiguous().cuda()
            B_zero_point_candidates = -(B_lowers_candidates / B_scale_candidates).round().contiguous().cuda()
            module.B_quantizer.scale.data.copy_(B_scale_candidates[-2])
            module.B_quantizer.zero_point.data.copy_(B_zero_point_candidates[-2])
            module.B_quantizer.inited = True

            B_best_index = module._search_best_B_scale(B_scale_candidates, B_zero_point_candidates)
            if module.B_quantizer.n_bits < 32:
                for _ in range(module.search_round):
                    for iteration in range(2):
                        if iteration % 2 == 0:
                            B_uppers_candidates_ = torch.gather(
                                B_uppers_candidates, dim=0, index=B_best_index
                            )
                            B_lowers_candidates_ = B_lowers_candidates
                        else:
                            B_uppers_candidates_ = B_uppers_candidates
                            B_lowers_candidates_ = torch.gather(
                                B_lowers_candidates, dim=0, index=B_best_index
                            )
                        B_scale_candidates = (
                            (B_uppers_candidates_ - B_lowers_candidates_)
                            / (2 * module.B_quantizer.n_levels - 1)
                        ).contiguous().cuda()
                        B_zero_point_candidates = -(
                            B_lowers_candidates_ / B_scale_candidates
                        ).round().contiguous().cuda()
                        B_best_index = module._search_best_B_scale(
                            B_scale_candidates, B_zero_point_candidates
                        )

        module.calibrated = True
        module.mode = "quant_forward"
        del module.raw_input, module.raw_out

    return len(target_modules)


def evaluate(model: nn.Module, data_root: str, batch_size: int, num_workers: int, num_images: int | None, device: torch.device) -> EvalMetrics:
    criterion = nn.CrossEntropyLoss().to(device)
    loader = build_val_loader(
        model=model,
        data_root=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        num_images=num_images,
    )
    _, top1, top5 = validate(loader, model, criterion, print_freq=20, device=device)
    return EvalMetrics(top1=top1, top5=top5)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint_path = ensure_checkpoint(args.model, args.bits, args.checkpoint, args.cache_dir)
    print(f"Using checkpoint: {checkpoint_path}")

    results: dict[str, object] = {
        "model": args.model,
        "bits": args.bits,
        "checkpoint": str(checkpoint_path),
        "num_images": args.num_images,
        "before": None,
        "after": None,
        "num_replaced_attention_modules": 0,
    }

    if args.eval_mode in ("before", "both"):
        model_before = build_wrapped_model(args.model, args.bits, device)
        load_quantized_checkpoint(model_before, checkpoint_path, device)
        before = evaluate(
            model_before,
            data_root=args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_images=args.num_images,
            device=device,
        )
        results["before"] = asdict(before)
        print(f"Before insertion: top1={before.top1:.3f}, top5={before.top5:.3f}")

    if args.eval_mode in ("after", "both"):
        model_after = build_wrapped_model(args.model, args.bits, device)
        load_quantized_checkpoint(model_after, checkpoint_path, device)
        replaced = apply_cdfquant_to_aphq(model_after, args.bits)
        recalibrated = recalibrate_inserted_matmul2(
            model_after,
            data_root=args.data_root,
            num_workers=args.num_workers,
            calib_size=args.calib_size,
            calib_batch_size=args.calib_batch_size,
            calib_seed=args.calib_seed,
            device=device,
        )
        after = evaluate(
            model_after,
            data_root=args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_images=args.num_images,
            device=device,
        )
        results["after"] = asdict(after)
        results["num_replaced_attention_modules"] = replaced
        results["num_recalibrated_matmul2_modules"] = recalibrated
        print(
            "After insertion: "
            f"top1={after.top1:.3f}, top5={after.top5:.3f}, "
            f"replaced_attn={replaced}, recalibrated_matmul2={recalibrated}"
        )

    if results["before"] is not None and results["after"] is not None:
        before = results["before"]
        after = results["after"]
        assert isinstance(before, dict) and isinstance(after, dict)
        results["delta_top1"] = float(after["top1"] - before["top1"])
        results["delta_top5"] = float(after["top5"] - before["top5"])
        print(
            f"Delta: top1={results['delta_top1']:+.3f}, "
            f"top5={results['delta_top5']:+.3f}"
        )

    if args.result_json:
        output_path = Path(args.result_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote results to {output_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import timm
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

try:
    from safetensors.torch import load_file as _safetensors_load_file
except Exception:
    _safetensors_load_file = None


def _add_fqvit_path() -> None:
    env_root = os.environ.get("FQVIT_ROOT")
    root = (
        Path(env_root).expanduser().resolve()
        if env_root
        else Path(__file__).resolve().parent / "FQ-ViT"
    )
    if not root.is_dir():
        raise FileNotFoundError(
            "FQ-ViT dir not found. "
            f"Looked for: {root}. "
            "Clone FQ-ViT next to this repo or set FQVIT_ROOT to the repo root."
        )
    sys.path.insert(0, str(root))


_add_fqvit_path()

from models import BIT_TYPE_DICT  # noqa: E402
from models.ptq.bit_type import BitType  # noqa: E402
from models.ptq.layers import QAct, QIntSoftmax  # noqa: E402


MODEL_NAMES = {
    "deit_small": "deit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
}


@dataclass
class EvalSummary:
    model: str
    a_bits: int
    s_bits: int
    top1: float
    top5: float
    num_images: int
    calibration_images: int
    output_path: Path


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple[int, ...] = (1,)) -> List[torch.Tensor]:
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    out: List[torch.Tensor] = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        out.append(correct_k.mul_(100.0 / batch_size))
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FQ-ViT LIS-only baseline on timm models")
    parser.add_argument("--model", choices=list(MODEL_NAMES.keys()), required=True)
    parser.add_argument("--dataset", type=str, required=True, help="ImageNet root containing train/val")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--a-bits", type=int, default=4)
    parser.add_argument("--s-bits", type=int, default=4)
    parser.add_argument("--observer", choices=["minmax", "ema", "percentile"], default="minmax")
    parser.add_argument("--calib-batchsize", type=int, default=32)
    parser.add_argument("--calib-iter", type=int, default=10)
    parser.add_argument("--val-batchsize", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument("--output-json", type=str, default="")
    return parser.parse_args()


def ensure_bit_type(bits: int, signed: bool) -> object:
    name = f"{'int' if signed else 'uint'}{bits}"
    if name not in BIT_TYPE_DICT:
        BIT_TYPE_DICT[name] = BitType(bits, signed, name)
    return BIT_TYPE_DICT[name]


def _is_timm_attention_module(module: nn.Module) -> bool:
    return (
        module.__class__.__name__ == "Attention"
        and module.__class__.__module__.startswith("timm.")
    )


class LISAttentionWrapper(nn.Module):
    def __init__(self, base: nn.Module, *, a_bits: int, s_bits: int, observer: str) -> None:
        super().__init__()
        self.num_heads = base.num_heads
        self.scale = float(base.scale)
        self.qkv = base.qkv
        self.q_norm = base.q_norm
        self.k_norm = base.k_norm
        self.attn_drop = base.attn_drop
        self.proj = base.proj
        self.proj_drop = base.proj_drop

        self.qact_attn1 = QAct(
            quant=False,
            calibrate=False,
            last_calibrate=False,
            bit_type=ensure_bit_type(a_bits, signed=False),
            calibration_mode="layer_wise",
            observer_str=observer,
            quantizer_str="uniform",
        )
        self.log_int_softmax = QIntSoftmax(
            log_i_softmax=True,
            quant=True,
            calibrate=False,
            last_calibrate=False,
            bit_type=ensure_bit_type(s_bits, signed=False),
            calibration_mode="layer_wise",
            observer_str="minmax",
            quantizer_str="log2",
        )

    def set_mode(self, *, quant: bool, calibrate: bool, last_calibrate: bool) -> None:
        self.qact_attn1.quant = quant
        self.qact_attn1.calibrate = calibrate
        self.qact_attn1.last_calibrate = last_calibrate
        self.log_int_softmax.quant = quant
        self.log_int_softmax.calibrate = calibrate
        self.log_int_softmax.last_calibrate = last_calibrate

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        del attn_mask
        bsz, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            bsz,
            num_tokens,
            3,
            self.num_heads,
            channels // self.num_heads,
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = self.qact_attn1(attn)
        attn = self.log_int_softmax(attn, self.qact_attn1.quantizer.scale)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(bsz, num_tokens, channels)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def patch_model_with_lis(model: nn.Module, *, a_bits: int, s_bits: int, observer: str) -> List[LISAttentionWrapper]:
    wrappers: List[LISAttentionWrapper] = []

    def _patch(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if _is_timm_attention_module(child):
                wrapper = LISAttentionWrapper(child, a_bits=a_bits, s_bits=s_bits, observer=observer)
                setattr(parent, name, wrapper)
                wrappers.append(wrapper)
            else:
                _patch(child)

    _patch(model)
    if not wrappers:
        raise RuntimeError("No timm Attention modules found for LIS patching")
    return wrappers


def set_lis_mode(wrappers: Iterable[LISAttentionWrapper], *, quant: bool, calibrate: bool, last_calibrate: bool) -> None:
    for wrapper in wrappers:
        wrapper.set_mode(quant=quant, calibrate=calibrate, last_calibrate=last_calibrate)


def disable_fused_attention(model: nn.Module) -> int:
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


def build_transform(model_alias: str) -> transforms.Compose:
    if model_alias not in MODEL_NAMES:
        raise ValueError(f"Unsupported model alias: {model_alias}")
    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=Image.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def build_dataloaders(args: argparse.Namespace, device: torch.device) -> tuple[DataLoader, DataLoader]:
    root = Path(args.dataset)
    train_dir = root / "train"
    val_dir = root / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(f"Expected ImageNet root with train/val under: {root}")

    transform = build_transform(args.model)
    train_dataset = datasets.ImageFolder(str(train_dir), transform=transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=transform)
    if args.num_images is not None:
        if args.num_images <= 0:
            raise ValueError(f"--num-images must be positive, got {args.num_images}")
        val_dataset = Subset(val_dataset, list(range(min(args.num_images, len(val_dataset)))))

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.calib_batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batchsize,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


def _load_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, Tensor]:
    suffix = Path(checkpoint_path).suffix.lower()
    if suffix == ".safetensors":
        if _safetensors_load_file is None:
            raise RuntimeError("Loading .safetensors requires package `safetensors`.")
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


def build_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    model_name = MODEL_NAMES[args.model]
    print(f"[Info] Creating timm model: {model_name}")
    model = timm.create_model(model_name, pretrained=False)
    state_dict = _load_checkpoint_state_dict(args.checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[Info] Loaded checkpoint from: {args.checkpoint}")
    print(f"[Info] Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    changed = disable_fused_attention(model)
    print(f"[Info] Disabled fused attention on {changed} modules")
    model.to(device)
    model.eval()
    return model


def calibrate_model(args: argparse.Namespace, model: nn.Module, wrappers: List[LISAttentionWrapper], train_loader: DataLoader, device: torch.device) -> int:
    calib_batches: List[Tensor] = []
    for i, (images, _target) in enumerate(train_loader):
        if i >= args.calib_iter:
            break
        calib_batches.append(images.to(device, non_blocking=True))
    if not calib_batches:
        raise RuntimeError("Calibration loader returned no batches")

    print("[Info] Calibrating LIS logits quantizers ...")
    with torch.no_grad():
        for i, images in enumerate(calib_batches):
            set_lis_mode(
                wrappers,
                quant=False,
                calibrate=True,
                last_calibrate=(i == len(calib_batches) - 1),
            )
            _ = model(images)
    set_lis_mode(wrappers, quant=True, calibrate=False, last_calibrate=False)
    return len(calib_batches) * int(args.calib_batchsize)


@torch.no_grad()
def validate(args: argparse.Namespace, model: nn.Module, val_loader: DataLoader, device: torch.device) -> tuple[float, float]:
    criterion = nn.CrossEntropyLoss().to(device)
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    pbar = tqdm(val_loader, desc=f"Eval [fqvit_lis:{args.model}:a{args.a_bits}s{args.s_bits}]", leave=False)
    for i, (images, target) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        output = model(images)
        if not torch.isfinite(output).all():
            raise RuntimeError("Non-finite logits detected during LIS evaluation")
        loss = criterion(output, target)
        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(float(loss.item()), images.size(0))
        top1.update(float(prec1.item()), images.size(0))
        top5.update(float(prec5.item()), images.size(0))
        if i % max(args.print_freq, 1) == 0:
            pbar.set_postfix(top1=f"{top1.avg:.2f}", top5=f"{top5.avg:.2f}", loss=f"{losses.avg:.4f}")
    return top1.avg, top5.avg


def default_output_path(args: argparse.Namespace) -> Path:
    filename = f"fqvit_lis_{args.model}_a{args.a_bits}s{args.s_bits}.json"
    return (Path(__file__).resolve().parent / "outputs" / "fqvit" / filename).resolve()


def run(args: argparse.Namespace) -> EvalSummary:
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device}")
    train_loader, val_loader = build_dataloaders(args, device)
    model = build_model(args, device)
    wrappers = patch_model_with_lis(
        model,
        a_bits=args.a_bits,
        s_bits=args.s_bits,
        observer=args.observer,
    )
    print(f"[Info] Patched {len(wrappers)} attention modules with LIS-only baseline")
    calib_images = calibrate_model(args, model, wrappers, train_loader, device)
    top1, top5 = validate(args, model, val_loader, device)

    out_path = Path(args.output_json).resolve() if args.output_json else default_output_path(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": "fqvit_lis",
        "model": args.model,
        "model_name": MODEL_NAMES[args.model],
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "a_bits": int(args.a_bits),
        "s_bits": int(args.s_bits),
        "observer": args.observer,
        "seed": int(args.seed),
        "num_images": int(len(val_loader.dataset)),
        "calibration_images": int(calib_images),
        "top1": float(top1),
        "top5": float(top5),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Result] top1={top1:.4f} top5={top5:.4f}")
    print(f"[Result] Saved JSON to: {out_path}")
    return EvalSummary(
        model=args.model,
        a_bits=args.a_bits,
        s_bits=args.s_bits,
        top1=top1,
        top5=top5,
        num_images=len(val_loader.dataset),
        calibration_images=calib_images,
        output_path=out_path,
    )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

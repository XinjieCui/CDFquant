from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

try:
    from safetensors.torch import load_file as _safetensors_load_file
except Exception:
    _safetensors_load_file = None


def _add_fqvit_path() -> Path:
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
    return root


FQVIT_ROOT = _add_fqvit_path()

from models import BIT_TYPE_DICT, deit_small_patch16_224, vit_base_patch16_224  # noqa: E402
from models.ptq.bit_type import BitType  # noqa: E402


MODEL_ZOO: Dict[str, Callable[..., nn.Module]] = {
    "deit_small": deit_small_patch16_224,
    "vit_base": vit_base_patch16_224,
}

MODEL_NAMES: Dict[str, str] = {
    "deit_small": "deit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
}


@dataclass
class EvalSummary:
    model: str
    w_bits: int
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
    parser = argparse.ArgumentParser(description="Evaluate FQ-ViT with local checkpoints")
    parser.add_argument("--model", choices=list(MODEL_ZOO.keys()), required=True)
    parser.add_argument("--dataset", type=str, required=True, help="ImageNet root containing train/val")
    parser.add_argument("--checkpoint", type=str, default="", help="Local checkpoint path")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--a-bits", type=int, default=4)
    parser.add_argument("--s-bits", type=int, default=4)
    parser.add_argument("--quant-method", choices=["minmax", "ema", "omse", "percentile"], default="minmax")
    parser.add_argument("--ptf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lis", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calib-batchsize", type=int, default=32)
    parser.add_argument("--calib-iter", type=int, default=10)
    parser.add_argument("--val-batchsize", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--num-images", type=int, default=None, help="Optional val subset size")
    parser.add_argument("--output-json", type=str, default="")
    return parser.parse_args()


def ensure_bit_type(bits: int, signed: bool) -> object:
    name = f"{'int' if signed else 'uint'}{bits}"
    if name not in BIT_TYPE_DICT:
        BIT_TYPE_DICT[name] = BitType(bits, signed, name)
    return BIT_TYPE_DICT[name]


class CustomConfig:
    def __init__(
        self,
        *,
        ptf: bool,
        lis: bool,
        quant_method: str,
        w_bits: int,
        a_bits: int,
        s_bits: int,
    ) -> None:
        self.BIT_TYPE_W = ensure_bit_type(w_bits, signed=True)
        self.BIT_TYPE_A = ensure_bit_type(a_bits, signed=False)

        self.OBSERVER_W = "minmax"
        self.OBSERVER_A = quant_method

        self.QUANTIZER_W = "uniform"
        self.QUANTIZER_A = "uniform"
        self.QUANTIZER_A_LN = "uniform"

        self.CALIBRATION_MODE_W = "channel_wise"
        self.CALIBRATION_MODE_A = "layer_wise"
        self.CALIBRATION_MODE_S = "layer_wise"

        if lis:
            self.INT_SOFTMAX = True
            self.BIT_TYPE_S = ensure_bit_type(s_bits, signed=False)
            self.OBSERVER_S = "minmax"
            self.QUANTIZER_S = "log2"
        else:
            self.INT_SOFTMAX = False
            self.BIT_TYPE_S = ensure_bit_type(s_bits, signed=False)
            self.OBSERVER_S = self.OBSERVER_A
            self.QUANTIZER_S = self.QUANTIZER_A

        if ptf:
            self.INT_NORM = True
            self.OBSERVER_A_LN = "ptf"
            self.CALIBRATION_MODE_A_LN = "channel_wise"
        else:
            self.INT_NORM = False
            self.OBSERVER_A_LN = self.OBSERVER_A
            self.CALIBRATION_MODE_A_LN = self.CALIBRATION_MODE_A


def build_transform(model_alias: str) -> transforms.Compose:
    prefix = model_alias.split("_")[0]
    if prefix == "deit":
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        crop_pct = 0.875
    elif prefix == "vit":
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
        crop_pct = 0.9
    else:
        raise ValueError(f"Unsupported model alias: {model_alias}")

    size = int(224 / crop_pct)
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=Image.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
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


def _load_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    suffix = Path(checkpoint_path).suffix.lower()
    if suffix == ".safetensors":
        if _safetensors_load_file is None:
            raise RuntimeError("safetensors is required to load .safetensors checkpoints")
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

    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not torch.is_tensor(value):
            continue
        cleaned[key[7:] if key.startswith("module.") else key] = value
    return cleaned


def build_model(args: argparse.Namespace, cfg: CustomConfig, device: torch.device) -> nn.Module:
    builder = MODEL_ZOO[args.model]
    model = builder(pretrained=False, cfg=cfg)
    if args.checkpoint:
        state_dict = _load_checkpoint_state_dict(args.checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[Info] Loaded checkpoint from: {args.checkpoint}")
        print(f"[Info] Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    else:
        raise ValueError("--checkpoint is required for reproducible comparison")
    model.to(device)
    model.eval()
    return model


def calibrate_model(args: argparse.Namespace, model: nn.Module, train_loader: DataLoader, device: torch.device) -> int:
    image_list: List[torch.Tensor] = []
    for i, (images, _target) in enumerate(train_loader):
        if i >= args.calib_iter:
            break
        image_list.append(images.to(device, non_blocking=True))
    if not image_list:
        raise RuntimeError("Calibration loader returned no batches")

    print("[Info] Calibrating ...")
    model.model_open_calibrate()
    with torch.no_grad():
        for i, images in enumerate(image_list):
            if i == len(image_list) - 1:
                model.model_open_last_calibrate()
            _ = model(images)
    model.model_close_calibrate()
    model.model_quant()
    return len(image_list) * int(args.calib_batchsize)


@torch.no_grad()
def validate(args: argparse.Namespace, model: nn.Module, val_loader: DataLoader, device: torch.device) -> tuple[float, float]:
    criterion = nn.CrossEntropyLoss().to(device)
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    end = time.time()
    pbar = tqdm(val_loader, desc=f"Eval [fqvit:{args.model}:w{args.w_bits}a{args.a_bits}s{args.s_bits}]", leave=False)
    for i, (images, target) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        output = model(images)
        loss = criterion(output, target)
        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        losses.update(float(loss.item()), images.size(0))
        top1.update(float(prec1.item()), images.size(0))
        top5.update(float(prec5.item()), images.size(0))
        if i % max(args.print_freq, 1) == 0:
            pbar.set_postfix(
                top1=f"{top1.avg:.2f}",
                top5=f"{top5.avg:.2f}",
                loss=f"{losses.avg:.4f}",
                dt=f"{(time.time() - end):.3f}s",
            )
        end = time.time()
    return top1.avg, top5.avg


def default_output_path(args: argparse.Namespace) -> Path:
    filename = f"fqvit_{args.model}_w{args.w_bits}a{args.a_bits}s{args.s_bits}.json"
    return (Path(__file__).resolve().parent / "outputs" / "fqvit" / filename).resolve()


def run(args: argparse.Namespace) -> EvalSummary:
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device}")
    print(f"[Info] Model: {MODEL_NAMES[args.model]}")
    print(f"[Info] Quant config: W{args.w_bits} A{args.a_bits} S{args.s_bits}")

    cfg = CustomConfig(
        ptf=args.ptf,
        lis=args.lis,
        quant_method=args.quant_method,
        w_bits=args.w_bits,
        a_bits=args.a_bits,
        s_bits=args.s_bits,
    )
    train_loader, val_loader = build_dataloaders(args, device)
    model = build_model(args, cfg, device)
    calib_images = calibrate_model(args, model, train_loader, device)
    top1, top5 = validate(args, model, val_loader, device)

    out_path = Path(args.output_json).resolve() if args.output_json else default_output_path(args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "baseline": "fqvit",
        "model": args.model,
        "model_name": MODEL_NAMES[args.model],
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "w_bits": int(args.w_bits),
        "a_bits": int(args.a_bits),
        "s_bits": int(args.s_bits),
        "ptf": bool(args.ptf),
        "lis": bool(args.lis),
        "quant_method": args.quant_method,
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
        w_bits=args.w_bits,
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

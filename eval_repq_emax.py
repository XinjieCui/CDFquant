from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch
import torch.nn as nn
from torch.nn import Parameter
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from cdfquant import compute_emax


def _add_repq_path() -> None:
    env_root = os.environ.get("REPQVIT_ROOT")
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
    else:
        candidate = Path(__file__).resolve().parent / "RepQ-ViT"

    root = candidate if candidate.name == "classification" else candidate / "classification"
    if not root.is_dir():
        raise FileNotFoundError(
            "RepQ classification dir not found. "
            f"Looked for: {root}. "
            "Clone RepQ-ViT next to this repo or set REPQVIT_ROOT to the repo root."
        )
    sys.path.insert(0, str(root))


_add_repq_path()

from quant import QuantMatMul, quant_model, set_quant_state  # noqa: E402
from utils.build_dataset import build_dataset  # noqa: E402
from utils.build_model import build_model  # noqa: E402


MODEL_ZOO = {
    "vit_small": "vit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
    "deit_tiny": "deit_tiny_patch16_224",
    "deit_small": "deit_small_patch16_224",
    "deit_base": "deit_base_patch16_224",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "swin_small": "swin_small_patch4_window7_224",
}


@dataclass
class EvalSummary:
    top1: float
    top5: float
    num_images: int
    emax_stats: Dict[int, Dict[str, float]]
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
    res: List[torch.Tensor] = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RepQ-ViT and export E_max tensors")
    parser.add_argument(
        "--model",
        default="deit_small",
        choices=list(MODEL_ZOO.keys()),
        help="RepQ model alias",
    )
    parser.add_argument("--dataset", type=str, required=True, help="ImageNet root containing train/val")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional local checkpoint path")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calib-batchsize", type=int, default=32)
    parser.add_argument("--val-batchsize", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--num-images", type=int, default=None, help="Optional subset size on val split")

    parser.add_argument("--w_bits", type=int, default=4)
    parser.add_argument("--a_bits", type=int, default=4)
    parser.add_argument(
        "--s_bits",
        type=int,
        default=-1,
        help="post-softmax bit width; default uses a_bits",
    )

    parser.add_argument("--emax-layers", type=int, nargs="+", default=[3, 6, 9])
    parser.add_argument("--output", type=str, default="emax_results_repq_vit.pt")
    return parser.parse_args()


def maybe_limit_loader(loader: DataLoader, num_images: int | None) -> DataLoader:
    if num_images is None:
        return loader
    if num_images <= 0:
        raise ValueError(f"--num-images must be positive, got {num_images}")

    dataset = loader.dataset
    limited = Subset(dataset, list(range(min(num_images, len(dataset)))))
    return DataLoader(
        limited,
        batch_size=loader.batch_size,
        shuffle=False,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        drop_last=False,
    )


def apply_scale_reparameterization(q_model: nn.Module, model_name: str) -> None:
    module_dict: Dict[str, nn.Module] = {}
    q_model_slice = q_model.layers if "swin" in model_name else q_model.blocks
    with torch.no_grad():
        for name, module in q_model_slice.named_modules():
            module_dict[name] = module
            idx = name.rfind(".")
            if idx == -1:
                idx = 0
            father_name = name[:idx]
            father_module = module_dict.get(father_name)
            if father_module is None:
                raise RuntimeError(f"father module {father_name} not found")

            is_norm1 = name.endswith("norm1")
            is_norm2 = name.endswith("norm2")
            is_swin_norm = name.endswith("norm") and hasattr(father_module, "reduction")
            if not (is_norm1 or is_norm2 or is_swin_norm):
                continue

            if is_norm1:
                next_module = father_module.attn.qkv
            elif is_norm2:
                next_module = father_module.mlp.fc1
            else:
                next_module = father_module.reduction

            act_delta = next_module.input_quantizer.delta.reshape(-1)
            act_zero_point = next_module.input_quantizer.zero_point.reshape(-1)
            act_min = -act_zero_point * act_delta

            target_delta = torch.mean(act_delta)
            target_zero_point = torch.mean(act_zero_point)
            target_min = -target_zero_point * target_delta

            r = act_delta / target_delta
            b = act_min / r - target_min

            module.weight.data = module.weight.data / r
            module.bias.data = module.bias.data / r - b

            next_module.weight.data = next_module.weight.data * r
            bias_update = torch.mm(next_module.weight.data, b.reshape(-1, 1)).reshape(-1)
            if next_module.bias is not None:
                next_module.bias.data = next_module.bias.data + bias_update
            else:
                next_module.bias = Parameter(torch.Tensor(next_module.out_features))
                next_module.bias.data = bias_update

            next_module.input_quantizer.channel_wise = False
            next_module.input_quantizer.delta = target_delta
            next_module.input_quantizer.zero_point = target_zero_point
            next_module.weight_quantizer.inited = False


def get_matmul2_modules(model: nn.Module) -> List[tuple[int, str, QuantMatMul]]:
    modules: List[tuple[int, str, QuantMatMul]] = []
    idx = 0
    for name, module in model.named_modules():
        if isinstance(module, QuantMatMul) and name.endswith("matmul2"):
            idx += 1
            modules.append((idx, name, module))
    return modules


class RepqEmaxCollector:
    def __init__(self, model: nn.Module, selected_layers: Iterable[int]) -> None:
        self.selected = set(int(x) for x in selected_layers)
        self.records: Dict[int, List[torch.Tensor]] = {idx: [] for idx in self.selected}
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.name_map: Dict[int, str] = {}

        matmul2_modules = get_matmul2_modules(model)
        if not matmul2_modules:
            raise RuntimeError("No QuantMatMul matmul2 modules found in quantized RepQ model")

        for idx, name, module in matmul2_modules:
            if idx not in self.selected:
                continue
            self.name_map[idx] = name
            handle = module.register_forward_hook(self._make_hook(idx))
            self.handles.append(handle)

        missing = sorted(self.selected - set(self.name_map.keys()))
        if missing:
            raise ValueError(
                f"Requested layers {missing} exceed available matmul2 layers "
                f"(max={len(matmul2_modules)})."
            )

        print("[Info] Collecting RepQ E_max from layers:")
        for idx in sorted(self.name_map):
            print(f"  - layer {idx}: {self.name_map[idx]}")

    def _make_hook(self, layer_idx: int):
        def hook(module: QuantMatMul, inputs: tuple[torch.Tensor, torch.Tensor], _output: torch.Tensor) -> None:
            if len(inputs) < 1:
                return
            attn = inputs[0]
            if not torch.is_tensor(attn):
                return
            if attn.ndim != 4 or attn.shape[-1] != attn.shape[-2]:
                return
            with torch.no_grad():
                p = attn.detach()
                if module.use_input_quant:
                    p_hat = module.quantizer_A(p)
                else:
                    p_hat = p
                emax = compute_emax(p.to(torch.float32), p_hat.to(torch.float32))
                self.records[layer_idx].append(emax.detach().cpu())

        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def run(args: argparse.Namespace) -> EvalSummary:
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device}")
    print(f"[Info] Building RepQ dataloaders from: {args.dataset}")

    train_loader, val_loader = build_dataset(args)
    val_loader = maybe_limit_loader(val_loader, args.num_images)
    print(f"[Info] Validation images: {len(val_loader.dataset)}")

    model_name = MODEL_ZOO[args.model]
    print(f"[Info] Building model: {model_name}")
    model = build_model(model_name, checkpoint_path=args.checkpoint)
    model.to(device)
    model.eval()

    s_bits = args.a_bits if args.s_bits < 0 else args.s_bits
    wq_params = {"n_bits": args.w_bits, "channel_wise": True}
    aq_params = {"n_bits": args.a_bits, "channel_wise": False}
    sq_params = {"n_bits": s_bits, "channel_wise": False}
    print(f"[Info] Quant config -> W{args.w_bits} A{args.a_bits} S{s_bits}")

    q_model = quant_model(
        model,
        input_quant_params=aq_params,
        weight_quant_params=wq_params,
        softmax_input_quant_params=sq_params,
    )
    q_model.to(device)
    q_model.eval()

    print("[Info] Initial calibration forward ...")
    calib_batch = next(iter(train_loader))[0].to(device)
    set_quant_state(q_model, input_quant=True, weight_quant=True)
    with torch.no_grad():
        _ = q_model(calib_batch)

    print("[Info] Scale reparameterization ...")
    apply_scale_reparameterization(q_model, args.model)

    print("[Info] Re-calibration forward ...")
    set_quant_state(q_model, input_quant=True, weight_quant=True)
    with torch.no_grad():
        _ = q_model(calib_batch)

    collector = RepqEmaxCollector(q_model, args.emax_layers)
    criterion = nn.CrossEntropyLoss().to(device)

    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    end = time.time()
    pbar = tqdm(val_loader, desc="Eval [repq_vit]", leave=False)
    with torch.no_grad():
        for i, (images, target) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            output = q_model(images)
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

    collector.close()

    emax_tensors: Dict[int, torch.Tensor] = {}
    emax_stats: Dict[int, Dict[str, float]] = {}
    for layer_idx, chunks in collector.records.items():
        if not chunks:
            continue
        layer_tensor = torch.cat(chunks, dim=0)
        emax_tensors[layer_idx] = layer_tensor
        emax_stats[layer_idx] = {
            "mean": float(layer_tensor.mean().item()),
            "max": float(layer_tensor.max().item()),
        }

    output_path = Path(args.output).resolve()
    save_obj = {
        "model": model_name,
        "mode": "repq_vit",
        "bits": int(s_bits),
        "w_bits": int(args.w_bits),
        "a_bits": int(args.a_bits),
        "layers": emax_tensors,
        "collector": "repq_matmul2_hook",
    }
    torch.save(save_obj, output_path)

    print("[Result] RepQ-ViT")
    print(f"  Top-1: {top1.avg:.2f}%")
    print(f"  Top-5: {top5.avg:.2f}%")
    for layer_idx in sorted(emax_stats):
        stats = emax_stats[layer_idx]
        print(f"  E_max layer {layer_idx}: mean={stats['mean']:.4f}, max={stats['max']:.4f}")
    print(f"[Saved] {output_path}")

    return EvalSummary(
        top1=top1.avg,
        top5=top5.avg,
        num_images=len(val_loader.dataset),
        emax_stats=emax_stats,
        output_path=output_path,
    )


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()

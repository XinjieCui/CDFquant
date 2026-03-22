from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import random
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Sequence

import numpy as np
import torch
import torchaudio
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from cdfquant import compute_emax, patch_model_with_cdfquant, unpatch_model_with_cdfquant

EvalMode = Literal["fp", "uniform_norenorm", "uniform_renorm", "cdfquant"]

# AST Speech Commands normalization constants.
AST_SC_MEAN = -6.845978
AST_SC_STD = 5.5654526
SCV2_CANONICAL_LABELS = [
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "bed",
    "bird",
    "cat",
    "dog",
    "happy",
    "house",
    "marvin",
    "sheila",
    "tree",
    "wow",
    "backward",
    "forward",
    "follow",
    "learn",
    "visual",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class EvalResult:
    mode: EvalMode
    bits: int
    split: str
    num_samples: int
    accuracy: float
    emax_stats: Dict[int, Dict[str, float]] | None = None
    emax_path: str | None = None

    def to_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "mode": self.mode,
            "bits": self.bits,
            "split": self.split,
            "num_samples": self.num_samples,
            "accuracy": self.accuracy,
        }
        if self.emax_stats is not None:
            payload["emax_stats"] = self.emax_stats
        if self.emax_path is not None:
            payload["emax_path"] = self.emax_path
        return payload


class SpeechCommandsAstDataset(Dataset):
    """Speech Commands V2 dataset loader for AST evaluation."""

    def __init__(
        self,
        data_dir: Path,
        split: str,
        class_to_idx: Dict[str, int],
        target_sample_rate: int = 16000,
        target_num_samples: int = 16000,
        n_mels: int = 128,
        input_tdim: int = 100,
        norm_mean: float = AST_SC_MEAN,
        norm_std: float = AST_SC_STD,
        norm_scale: float = 2.0,
        audio_backends: Sequence[str | None] = ("soundfile", "sox_io", "ffmpeg", None),
    ) -> None:
        self.data_dir = data_dir
        self.split = split
        self.class_to_idx = class_to_idx
        self.target_sample_rate = target_sample_rate
        self.target_num_samples = target_num_samples
        self.n_mels = n_mels
        self.input_tdim = input_tdim
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.norm_scale = norm_scale
        self.audio_backends = list(audio_backends)
        self._resamplers: Dict[int, torchaudio.transforms.Resample] = {}

        split_file = self._resolve_split_file(data_dir, split)
        self.rel_paths = self._load_split_list(split_file)

        if len(self.rel_paths) == 0:
            raise RuntimeError(f"No audio samples found in split file: {split_file}")

    @staticmethod
    def _resolve_split_file(data_dir: Path, split: str) -> Path:
        if split == "test":
            filename = "testing_list.txt"
        elif split == "val":
            filename = "validation_list.txt"
        else:
            raise ValueError(f"Unsupported split: {split}")

        split_file = data_dir / filename
        if not split_file.is_file():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        return split_file

    @staticmethod
    def _load_split_list(split_file: Path) -> List[str]:
        lines = split_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        return [line.strip() for line in lines if line.strip()]

    def __len__(self) -> int:
        return len(self.rel_paths)

    def _to_absolute_path(self, rel_path: str) -> Path:
        # List files use unix-style separators, keep this robust across OSes.
        parts = rel_path.split("/")
        return self.data_dir.joinpath(*parts)

    def _load_waveform(self, wav_path: Path) -> Tensor:
        waveform: Tensor
        sample_rate: int
        load_errors: List[str] = []

        for backend in self.audio_backends:
            try:
                if backend is None:
                    waveform, sample_rate = torchaudio.load(str(wav_path))
                else:
                    waveform, sample_rate = torchaudio.load(str(wav_path), backend=backend)
                break
            except TypeError:
                # Older torchaudio may not support `backend=` kwarg.
                if backend is not None:
                    load_errors.append(f"{backend}: backend kwarg unsupported")
                    continue
                try:
                    waveform, sample_rate = torchaudio.load(str(wav_path))
                    break
                except Exception as exc:  # pragma: no cover - env-specific
                    load_errors.append(f"default: {exc}")
            except Exception as exc:  # pragma: no cover - env-specific
                tag = "default" if backend is None else backend
                load_errors.append(f"{tag}: {exc}")
        else:
            # Final fallback via pysoundfile, if available.
            try:
                import soundfile as sf

                audio_np, sample_rate = sf.read(
                    str(wav_path), dtype="float32", always_2d=True
                )
                waveform = torch.from_numpy(audio_np).transpose(0, 1)
            except Exception as exc:  # pragma: no cover - env-specific
                err = "; ".join(load_errors) if load_errors else "no backend attempts"
                raise RuntimeError(
                    f"Failed to load audio file: {wav_path}. Tried backends: {err}"
                ) from exc

        # Convert to mono if needed.
        if waveform.ndim == 2 and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != self.target_sample_rate:
            resampler = self._resamplers.get(sample_rate)
            if resampler is None:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate,
                    new_freq=self.target_sample_rate,
                )
                self._resamplers[sample_rate] = resampler
            waveform = resampler(waveform)

        # Match 1-second clip length (16k samples).
        n = waveform.size(1)
        if n < self.target_num_samples:
            pad = self.target_num_samples - n
            waveform = nn.functional.pad(waveform, (0, pad))
        elif n > self.target_num_samples:
            waveform = waveform[:, : self.target_num_samples]

        return waveform

    def _waveform_to_fbank(self, waveform: Tensor) -> Tensor:
        # AST official-style log-mel extraction via Kaldi fbank frontend.
        fbank = torchaudio.compliance.kaldi.fbank(
            waveform,
            htk_compat=True,
            sample_frequency=float(self.target_sample_rate),
            use_energy=False,
            window_type="hanning",
            num_mel_bins=self.n_mels,
            dither=0.0,
            frame_shift=10,
            frame_length=25,
        )

        n_frames = fbank.size(0)
        if n_frames < self.input_tdim:
            pad = torch.zeros(self.input_tdim - n_frames, self.n_mels, dtype=fbank.dtype)
            fbank = torch.cat((fbank, pad), dim=0)
        elif n_frames > self.input_tdim:
            fbank = fbank[: self.input_tdim, :]

        fbank = (fbank - self.norm_mean) / (self.norm_std * self.norm_scale)
        # ASTModel.forward internally unsqueezes channel dim, so return [T, F].
        return fbank  # [T, 128]

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        rel_path = self.rel_paths[index]
        wav_path = self._to_absolute_path(rel_path)
        if not wav_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")

        label_name = Path(rel_path).parts[0]
        if label_name not in self.class_to_idx:
            raise KeyError(f"Label '{label_name}' not found in class map")
        label = self.class_to_idx[label_name]

        waveform = self._load_waveform(wav_path)
        fbank = self._waveform_to_fbank(waveform)
        return fbank, label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AST + Speech Commands V2 evaluation with CDFQuant")
    parser.add_argument(
        "--mode",
        type=str,
        default="fp",
        choices=["fp", "uniform_norenorm", "uniform_renorm", "cdfquant", "all"],
    )
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="weights/ast_speechcommands.pth",
        help="Checkpoint path for AST Speech Commands model.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/speech_commands_v2",
        help="Speech Commands V2 root directory.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--audio-backend",
        type=str,
        choices=["auto", "soundfile", "sox_io", "ffmpeg", "default"],
        default="soundfile",
        help="Audio backend preference for torchaudio.load.",
    )
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test")
    parser.add_argument(
        "--label-csv",
        type=str,
        default=None,
        help="Optional class-label csv used by AST recipes (index + label name). "
        "If omitted, script auto-searches data-dir and ast_repo default locations.",
    )
    parser.add_argument(
        "--norm-scale",
        type=float,
        default=2.0,
        help="Normalization scale factor: (fbank-mean)/(std*norm_scale). "
        "AST official dataloader commonly uses norm_scale=2.0.",
    )
    parser.add_argument(
        "--enforce-monotone",
        action="store_true",
        default=False,
        help="Enable cummax monotonicity enforcement in CDFQuant.",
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
        "--use-integer-cdf",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use integer CDF quantization path in CDFQuant.",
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
        "--cummax-ablation",
        action="store_true",
        default=False,
        help="Run direct_round vs cummax_round ablation for CDFQuant.",
    )
    parser.add_argument(
        "--collect-emax",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect E_max stats on selected attention layers.",
    )
    parser.add_argument(
        "--emax-layers",
        type=int,
        nargs="+",
        default=[3, 6, 9],
        help="Attention layer indices for E_max collection.",
    )
    parser.add_argument(
        "--emax-output",
        type=str,
        default="emax_ast_results.pt",
        help="Output path for collected E_max tensors.",
    )

    parser.add_argument(
        "--ast-model-file",
        type=str,
        default="ast_repo/src/models/ast_models.py",
        help="Path to AST model definition file containing ASTModel class.",
    )
    parser.add_argument("--model-size", type=str, default="base384")
    parser.add_argument("--input-fdim", type=int, default=128)
    parser.add_argument("--input-tdim", type=int, default=100)
    parser.add_argument("--fstride", type=int, default=10)
    parser.add_argument("--tstride", type=int, default=10)
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Optional number of samples from split for quick sanity check.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible evaluation settings.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable detailed smoke/debug outputs for data/model sanity checks.",
    )
    parser.add_argument(
        "--debug-batches",
        type=int,
        default=1,
        help="Number of initial batches to print detailed debug stats for.",
    )
    parser.add_argument(
        "--debug-samples",
        type=int,
        default=3,
        help="Number of dataset samples to print for smoke check when --debug is enabled.",
    )
    parser.add_argument(
        "--result-json",
        type=str,
        default=None,
        help="Optional path to save structured evaluation results as JSON.",
    )
    return parser.parse_args()


def discover_classes(data_dir: Path) -> List[str]:
    classes = sorted(
        [
            p.name
            for p in data_dir.iterdir()
            if p.is_dir() and not p.name.startswith("_")
        ]
    )
    if len(classes) == 0:
        raise RuntimeError(f"No class folders found under {data_dir}")
    return classes


def _load_class_mapping_from_csv(csv_path: Path) -> Dict[str, int]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Label csv not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"Label csv is empty: {csv_path}")

    possible_idx_keys = ("index", "id", "label_index", "class_index")
    possible_name_keys = ("display_name", "label", "class", "name")

    idx_key = next((k for k in possible_idx_keys if k in rows[0]), None)
    name_key = next((k for k in possible_name_keys if k in rows[0]), None)
    if idx_key is None or name_key is None:
        raise RuntimeError(
            f"Unsupported csv schema in {csv_path}. "
            f"Need one index column from {possible_idx_keys} and one name column from {possible_name_keys}."
        )

    class_to_idx: Dict[str, int] = {}
    for row in rows:
        raw_name = row.get(name_key, "")
        raw_idx = row.get(idx_key, "")
        if raw_name is None or raw_idx is None:
            continue
        name = raw_name.strip()
        if not name:
            continue
        class_to_idx[name] = int(raw_idx)

    if not class_to_idx:
        raise RuntimeError(f"No valid label mapping parsed from {csv_path}")
    return class_to_idx


def resolve_class_mapping(
    data_dir: Path,
    explicit_csv: str | None,
    ast_model_file: Path | None = None,
) -> tuple[Dict[str, int], str]:
    if explicit_csv is not None:
        csv_path = Path(explicit_csv).resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"Explicit label csv not found: {csv_path}")
        mapping = _load_class_mapping_from_csv(csv_path)
        return mapping, f"csv:{csv_path}"

    candidate_csvs: List[Path] = [
        data_dir / "class_labels_indices.csv",
        data_dir / "speechcommands_class_labels_indices.csv",
        data_dir.parent / "class_labels_indices.csv",
        data_dir.parent / "speechcommands_class_labels_indices.csv",
        data_dir.parent / "data" / "speechcommands_class_labels_indices.csv",
    ]
    if ast_model_file is not None:
        for parent in [ast_model_file.resolve()] + list(ast_model_file.resolve().parents):
            if parent.name == "ast_repo":
                candidate_csvs.extend(
                    [
                        parent / "egs" / "speechcommands" / "data" / "class_labels_indices.csv",
                        parent / "egs" / "speechcommands" / "data" / "speechcommands_class_labels_indices.csv",
                        parent / "data" / "class_labels_indices.csv",
                        parent / "data" / "speechcommands_class_labels_indices.csv",
                    ]
                )
                break

    for csv_path in candidate_csvs:
        if csv_path.is_file():
            try:
                mapping = _load_class_mapping_from_csv(csv_path)
                return mapping, f"csv:{csv_path}"
            except Exception as exc:
                print(f"[Warn] Failed to parse label csv {csv_path}: {exc}")

    class_names = discover_classes(data_dir)
    class_set = set(class_names)
    canonical_set = set(SCV2_CANONICAL_LABELS)
    if class_set == canonical_set:
        mapping = {name: i for i, name in enumerate(SCV2_CANONICAL_LABELS)}
        return mapping, "built_in_scv2_canonical_order"

    mapping = {name: i for i, name in enumerate(class_names)}
    return mapping, "alphabetical_folders"


def resolve_audio_backends(audio_backend: str) -> tuple[str | None, ...]:
    if audio_backend == "auto":
        return ("soundfile", "sox_io", "ffmpeg", None)
    if audio_backend == "default":
        return (None,)
    return (audio_backend, None)


def _idx_to_class_list(class_to_idx: Dict[str, int]) -> List[str]:
    max_idx = max(class_to_idx.values())
    idx_to_class = [""] * (max_idx + 1)
    for name, idx in class_to_idx.items():
        if idx < 0:
            raise ValueError(f"Class index must be non-negative, got {idx} for {name}")
        if idx >= len(idx_to_class):
            raise ValueError(f"Class index out of range: {idx} for {name}")
        idx_to_class[idx] = name
    if any(name == "" for name in idx_to_class):
        missing = [i for i, name in enumerate(idx_to_class) if name == ""]
        raise ValueError(f"Class mapping has missing indices: {missing[:10]}")
    return idx_to_class


def _print_dataset_smoke_samples(
    dataset: SpeechCommandsAstDataset,
    idx_to_class: Sequence[str],
    num_samples: int,
) -> None:
    n = max(0, min(num_samples, len(dataset)))
    if n == 0:
        return

    print(f"[Debug] Dataset smoke samples: {n}")
    for i in range(n):
        rel_path = dataset.rel_paths[i]
        feature, label = dataset[i]
        label_name = idx_to_class[label] if 0 <= label < len(idx_to_class) else f"<{label}>"
        print(
            f"[Debug] sample#{i}: path={rel_path}, label={label}({label_name}), "
            f"feature_shape={tuple(feature.shape)}, "
            f"feature_mean={feature.mean().item():.4f}, feature_std={feature.std().item():.4f}, "
            f"feature_min={feature.min().item():.4f}, feature_max={feature.max().item():.4f}"
        )


def build_dataloader(
    args: argparse.Namespace, device: torch.device
) -> tuple[DataLoader, Dict[str, int], List[str], str]:
    data_dir = Path(args.data_dir).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    ast_model_file = Path(args.ast_model_file).resolve() if args.ast_model_file else None
    class_to_idx, mapping_source = resolve_class_mapping(
        data_dir=data_dir,
        explicit_csv=args.label_csv,
        ast_model_file=ast_model_file,
    )
    class_names = sorted(class_to_idx.keys(), key=lambda n: class_to_idx[n])
    idx_to_class = _idx_to_class_list(class_to_idx)
    print(f"[Info] Label mapping source: {mapping_source}")
    print(f"[Info] First labels: {class_names[:10]}")

    if len(class_names) != 35:
        print(
            f"[Warn] Expected 35 classes, found {len(class_names)}. "
            "Proceeding with discovered folder mapping."
        )

    dataset = SpeechCommandsAstDataset(
        data_dir=data_dir,
        split=args.split,
        class_to_idx=class_to_idx,
        target_sample_rate=16000,
        target_num_samples=16000,
        n_mels=128,
        input_tdim=args.input_tdim,
        norm_mean=AST_SC_MEAN,
        norm_std=AST_SC_STD,
        norm_scale=args.norm_scale,
        audio_backends=resolve_audio_backends(args.audio_backend),
    )

    if args.num_samples is not None:
        if args.num_samples <= 0:
            raise ValueError(f"--num-samples must be positive, got {args.num_samples}")
        dataset.rel_paths = dataset.rel_paths[: min(args.num_samples, len(dataset.rel_paths))]

    if args.debug:
        _print_dataset_smoke_samples(
            dataset=dataset,
            idx_to_class=idx_to_class,
            num_samples=args.debug_samples,
        )

    pin_memory = device.type == "cuda"
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return dataloader, class_to_idx, idx_to_class, mapping_source


def _is_timm_attention_module(module: nn.Module) -> bool:
    return (
        module.__class__.__name__ == "Attention"
        and module.__class__.__module__.startswith("timm.")
    )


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


def get_attention_modules(model: nn.Module) -> List[nn.Module]:
    return [m for m in model.modules() if _is_timm_attention_module(m)]


class AstEmaxCollector:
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


def load_ast_model_class(ast_model_file: Path):
    if not ast_model_file.is_file():
        raise FileNotFoundError(f"AST model file not found: {ast_model_file}")

    # Some AST repos import `wget` at module import time even when not used.
    # Inject a lightweight stub so offline/local-checkpoint eval can proceed.
    try:
        import wget  # noqa: F401
    except ModuleNotFoundError:
        if "wget" not in sys.modules:
            wget_stub = types.ModuleType("wget")

            def _missing_wget_download(*_args, **_kwargs):
                raise RuntimeError(
                    "AST requested wget.download but package `wget` is not installed. "
                    "Install with: pip install wget"
                )

            wget_stub.download = _missing_wget_download
            sys.modules["wget"] = wget_stub
            print(
                "[Warn] `wget` not found; injected stub module. "
                "This is fine for local-checkpoint eval."
            )

    spec = importlib.util.spec_from_file_location("ast_models_dynamic", ast_model_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for {ast_model_file}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "ASTModel"):
        raise AttributeError(f"ASTModel class not found in {ast_model_file}")
    return module.ASTModel


def _strip_common_prefixes(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    prefixes = ("module.", "model.")
    cleaned: Dict[str, Tensor] = {}

    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue

        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value

    return cleaned


def load_checkpoint_state_dict(checkpoint_path: Path) -> Dict[str, Tensor]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")

    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            maybe_state = checkpoint.get(key)
            if isinstance(maybe_state, dict):
                checkpoint = maybe_state
                break

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    return _strip_common_prefixes(checkpoint)


def infer_input_tdim_from_checkpoint(
    checkpoint_path: Path,
    input_fdim: int,
    fstride: int,
    tstride: int,
    current_input_tdim: int,
) -> int | None:
    """Infer a likely input_tdim from checkpoint pos_embed token count."""
    if not checkpoint_path.is_file():
        return None

    try:
        state_dict = load_checkpoint_state_dict(checkpoint_path)
    except Exception as exc:
        print(f"[Warn] Failed to read checkpoint for input_tdim inference: {exc}")
        return None

    pos_embed = state_dict.get("v.pos_embed")
    if not torch.is_tensor(pos_embed) or pos_embed.ndim != 3:
        return None

    ckpt_tokens = int(pos_embed.shape[1])
    # AST uses distilled DeiT backbone in official code: cls + dist tokens.
    special_tokens = 2
    patch_tokens = ckpt_tokens - special_tokens
    if patch_tokens <= 0:
        return None

    # AST patch size is 16x16 for DeiT patch16 backbones.
    patch_size = 16
    f_patches = (input_fdim - patch_size) // fstride + 1
    if f_patches <= 0 or (patch_tokens % f_patches) != 0:
        return None

    t_patches = patch_tokens // f_patches
    # Conv output count formula inverted:
    # t_patches = floor((input_tdim - patch_size) / tstride) + 1
    tdim_min = (t_patches - 1) * tstride + patch_size
    tdim_max = tdim_min + tstride - 1

    # Prefer common AST setting 128 when valid.
    if tdim_min <= 128 <= tdim_max:
        return 128
    if tdim_min <= current_input_tdim <= tdim_max:
        return current_input_tdim
    return tdim_max


def _adapt_patch_embed_for_ast_input(model: nn.Module, input_fdim: int, input_tdim: int) -> None:
    """Relax timm PatchEmbed shape checks for AST spectrogram inputs."""
    pe = getattr(getattr(model, "v", None), "patch_embed", None)
    if pe is None:
        return

    old_img_size = getattr(pe, "img_size", None)
    old_strict = getattr(pe, "strict_img_size", None)

    if hasattr(pe, "img_size"):
        # AST forward transposes to [B, 1, F, T], so H=F, W=T.
        pe.img_size = (int(input_fdim), int(input_tdim))
    if hasattr(pe, "strict_img_size"):
        pe.strict_img_size = False

    print(
        "[Info] PatchEmbed adapted: "
        f"img_size {old_img_size} -> {getattr(pe, 'img_size', None)}, "
        f"strict_img_size {old_strict} -> {getattr(pe, 'strict_img_size', None)}"
    )


def build_model(args: argparse.Namespace, label_dim: int) -> nn.Module:
    ast_model_file = Path(args.ast_model_file).resolve()
    ASTModel = load_ast_model_class(ast_model_file)

    kwargs = {
        "label_dim": label_dim,
        "fstride": args.fstride,
        "tstride": args.tstride,
        "input_fdim": args.input_fdim,
        "input_tdim": args.input_tdim,
        "imagenet_pretrain": False,
        "audioset_pretrain": False,
        "model_size": args.model_size,
        "verbose": False,
    }

    sig = inspect.signature(ASTModel)
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}

    print(f"[Info] Building ASTModel from: {ast_model_file}")
    # Some AST repos hard-assert timm==0.4.5 in __init__. To keep this evaluator
    # compatible with modern timm in the same env, temporarily mask version.
    import timm

    original_timm_version = getattr(timm, "__version__", "")
    original_create_model = timm.create_model
    masked_timm_version = False
    if original_timm_version != "0.4.5":
        print(
            f"[Warn] AST code expects timm==0.4.5, current={original_timm_version}. "
            "Temporarily masking version for ASTModel construction."
        )
        timm.__version__ = "0.4.5"
        masked_timm_version = True

    # Compatibility shim for legacy AST model names on newer timm.
    legacy_name_map = {
        "vit_deit_base_distilled_patch16_384": "deit_base_distilled_patch16_384",
        "vit_deit_base_patch16_384": "deit_base_patch16_384",
    }

    def _compat_create_model(model_name: str, *c_args, **c_kwargs):
        try:
            return original_create_model(model_name, *c_args, **c_kwargs)
        except RuntimeError as exc:
            if "Unknown model" not in str(exc):
                raise

            candidates: List[str] = []
            mapped = legacy_name_map.get(model_name)
            if mapped is not None:
                candidates.append(mapped)
            if model_name.startswith("vit_"):
                candidates.append(model_name[len("vit_") :])

            # Try exact names first.
            for cand in candidates:
                try:
                    print(f"[Warn] Fallback timm model name: {model_name} -> {cand}")
                    return original_create_model(cand, *c_args, **c_kwargs)
                except RuntimeError:
                    continue

            # Then try tagged variants such as *.fb_in1k in newer timm.
            available = set(timm.list_models(pretrained=False))
            for cand in candidates:
                tagged = sorted([m for m in available if m == cand or m.startswith(f"{cand}.")])
                for name in tagged:
                    try:
                        print(f"[Warn] Fallback timm model name: {model_name} -> {name}")
                        return original_create_model(name, *c_args, **c_kwargs)
                    except RuntimeError:
                        continue

            raise

    timm.create_model = _compat_create_model

    try:
        model = ASTModel(**filtered_kwargs)
    finally:
        timm.create_model = original_create_model
        if masked_timm_version:
            timm.__version__ = original_timm_version

    _adapt_patch_embed_for_ast_input(
        model=model,
        input_fdim=args.input_fdim,
        input_tdim=args.input_tdim,
    )

    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"[Info] Loading checkpoint: {checkpoint_path}")
    state_dict = load_checkpoint_state_dict(checkpoint_path)
    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
    except RuntimeError as exc:
        msg = str(exc)
        if "v.pos_embed" in msg and "size mismatch" in msg:
            suggested = infer_input_tdim_from_checkpoint(
                checkpoint_path=checkpoint_path,
                input_fdim=args.input_fdim,
                fstride=args.fstride,
                tstride=args.tstride,
                current_input_tdim=args.input_tdim,
            )
            hint = ""
            if suggested is not None:
                hint = f" Try rerun with --input-tdim {suggested}."
            raise RuntimeError(
                "Checkpoint/model positional embedding mismatch. "
                f"Current input_tdim={args.input_tdim}.{hint}"
            ) from exc
        raise
    print(
        f"[Info] Checkpoint loaded. missing_keys={len(missing)}, "
        f"unexpected_keys={len(unexpected)}"
    )
    if missing:
        print(f"[Info] First missing keys: {missing[:10]}")
    if unexpected:
        print(f"[Info] First unexpected keys: {unexpected[:10]}")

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
    raise ValueError(f"Unsupported mode: {mode}")


def _to_logits(output: Tensor | Sequence[Tensor] | Dict[str, Tensor]) -> Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        if len(output) == 0:
            raise ValueError("Model output tuple/list is empty")
        first = output[0]
        if not torch.is_tensor(first):
            raise TypeError("First item in model output tuple/list is not a tensor")
        return first
    if isinstance(output, dict):
        for key in ("logits", "output"):
            value = output.get(key)
            if torch.is_tensor(value):
                return value
        raise KeyError("Model output dict does not contain logits/output tensor")
    raise TypeError(f"Unsupported model output type: {type(output).__name__}")


def _update_confusion(confusion: Tensor, labels: Tensor, preds: Tensor, num_classes: int) -> None:
    labels_cpu = labels.detach().to("cpu", non_blocking=False).to(torch.int64)
    preds_cpu = preds.detach().to("cpu", non_blocking=False).to(torch.int64)
    flat = labels_cpu * num_classes + preds_cpu
    binc = torch.bincount(flat, minlength=num_classes * num_classes)
    confusion += binc.view(num_classes, num_classes)


def _print_confusion_debug(confusion: Tensor, idx_to_class: Sequence[str]) -> None:
    total = int(confusion.sum().item())
    if total == 0:
        print("[Debug] Confusion matrix is empty.")
        return

    diag = int(confusion.diag().sum().item())
    row_sum = confusion.sum(dim=1).clamp_min(1)
    row_max_vals, row_max_idx = confusion.max(dim=1)
    rowmax_acc = row_max_vals.sum().item() / total * 100.0
    diag_acc = diag / total * 100.0

    print(
        "[Debug] Confusion summary: "
        f"diag_acc={diag_acc:.2f}%, rowmax_upper_bound={rowmax_acc:.2f}%"
    )
    if diag_acc < 20.0 and rowmax_acc > 80.0:
        print(
            "[Debug] Suspected label-index permutation mismatch: "
            "diagonal is low but each row maps strongly to one predicted class."
        )

    print("[Debug] Top row mappings (true -> most_pred):")
    max_rows = min(10, confusion.size(0))
    for r in range(max_rows):
        true_name = idx_to_class[r] if r < len(idx_to_class) else str(r)
        pred_idx = int(row_max_idx[r].item())
        pred_name = idx_to_class[pred_idx] if pred_idx < len(idx_to_class) else str(pred_idx)
        support = int(row_sum[r].item())
        hit = int(row_max_vals[r].item())
        frac = (hit / support) * 100.0 if support > 0 else 0.0
        print(
            f"[Debug]   {r:02d}({true_name}) -> {pred_idx:02d}({pred_name}), "
            f"row_hit={hit}/{support} ({frac:.2f}%)"
        )


@torch.no_grad()
def evaluate(
    args: argparse.Namespace,
    mode: EvalMode,
    dataloader: DataLoader,
    device: torch.device,
    label_dim: int,
    idx_to_class: Sequence[str],
    run_tag: str | None = None,
) -> EvalResult:
    model = build_model(args=args, label_dim=label_dim)

    disabled = disable_fused_attention(model)
    print(f"[Info] Disabled fused attention on {disabled} layers.")

    model = apply_quant_mode(model, mode, args)
    patched = len(getattr(model, "_cdfquant_patch_records", []))
    print(f"[Info] Patched attention modules: {patched}")

    model.eval().to(device)

    collector: AstEmaxCollector | None = None
    if args.collect_emax:
        collector = AstEmaxCollector(model, args.emax_layers)

    total = 0
    correct = 0.0
    confusion: Tensor | None = None
    if args.debug:
        confusion = torch.zeros(label_dim, label_dim, dtype=torch.int64)

    try:
        pbar = tqdm(dataloader, desc=f"Eval AST [{mode}]", leave=False)
        for batch_idx, (features, labels) in enumerate(pbar):
            # Expected AST input before model.forward is [B, T, F].
            if features.ndim == 4 and features.size(1) == 1:
                features = features.squeeze(1)
            elif features.ndim != 3:
                raise ValueError(
                    "Unexpected feature shape. Expected [B, T, F] or [B, 1, T, F], "
                    f"got {tuple(features.shape)}"
                )

            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if args.debug and batch_idx < args.debug_batches:
                feat_cpu = features.detach().to("cpu")
                labels_cpu = labels.detach().to("cpu")
                uniq, counts = labels_cpu.unique(return_counts=True)
                label_hist = ", ".join(
                    [
                        f"{int(u)}:{int(c)}"
                        for u, c in zip(uniq[:10], counts[:10])
                    ]
                )
                print(
                    f"[Debug] batch#{batch_idx}: features={tuple(features.shape)}, "
                    f"mean={feat_cpu.mean().item():.4f}, std={feat_cpu.std().item():.4f}, "
                    f"min={feat_cpu.min().item():.4f}, max={feat_cpu.max().item():.4f}"
                )
                print(f"[Debug] batch#{batch_idx}: label_hist(first10)={label_hist}")

            output = model(features)
            logits = _to_logits(output)

            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
            if confusion is not None:
                _update_confusion(confusion, labels=labels, preds=pred, num_classes=label_dim)

            if args.debug and batch_idx < args.debug_batches:
                probs = logits.softmax(dim=1)
                k = min(5, logits.size(0))
                print(
                    f"[Debug] batch#{batch_idx}: logits={tuple(logits.shape)}, "
                    f"logit_min={logits.min().item():.4f}, logit_max={logits.max().item():.4f}"
                )
                for i in range(k):
                    gt = int(labels[i].item())
                    pd = int(pred[i].item())
                    conf = float(probs[i, pd].item())
                    gt_name = idx_to_class[gt] if gt < len(idx_to_class) else str(gt)
                    pd_name = idx_to_class[pd] if pd < len(idx_to_class) else str(pd)
                    print(
                        f"[Debug] batch#{batch_idx}/sample#{i}: "
                        f"gt={gt}({gt_name}), pred={pd}({pd_name}), conf={conf:.4f}"
                    )
    finally:
        if collector is not None:
            collector.close()
        unpatch_model_with_cdfquant(model)

    acc = (correct / total) * 100.0 if total > 0 else 0.0
    if confusion is not None:
        _print_confusion_debug(confusion, idx_to_class)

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
            "model": "ast_speechcommands",
            "mode": mode,
            "bits": args.bits,
            "layers": layer_tensors,
            "cdf_order": args.cdf_order,
            "cdf_perm_seed": args.cdf_perm_seed,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(save_obj, output_path)
        emax_path = str(output_path)

    return EvalResult(
        mode=mode,
        bits=args.bits,
        split=args.split,
        num_samples=total,
        accuracy=acc,
        emax_stats=emax_stats,
        emax_path=emax_path,
    )


def print_single_result(result: EvalResult) -> None:
    print(
        f"=== AST Speech Commands V2 ({result.mode}, {result.bits}-bit, "
        f"{result.split}) ==="
    )
    print(f"Accuracy: {result.accuracy:.2f}%")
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
    label_dim: int,
    idx_to_class: Sequence[str],
) -> Dict[str, EvalResult]:
    modes: List[EvalMode] = ["fp", "uniform_norenorm", "uniform_renorm", "cdfquant"]
    results: Dict[str, EvalResult] = {}

    for mode in modes:
        result = evaluate(
            args=args,
            mode=mode,
            dataloader=dataloader,
            device=device,
            label_dim=label_dim,
            idx_to_class=idx_to_class,
        )
        results[mode] = result

    print()
    print(f"=== AST Speech Commands V2 ({args.bits}-bit, {args.split}, all modes) ===")
    print(f"FP16:               {results['fp'].accuracy:.2f}%")
    print(f"Uniform (norenorm): {results['uniform_norenorm'].accuracy:.2f}%")
    print(f"Uniform (renorm):   {results['uniform_renorm'].accuracy:.2f}%")
    print(f"CDFQuant:           {results['cdfquant'].accuracy:.2f}%")
    return results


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
    label_dim: int,
    idx_to_class: Sequence[str],
) -> Dict[str, object]:
    direct_args = _clone_args(args)
    direct_args.mode = "cdfquant"
    direct_args.enforce_monotone = False
    direct_result = evaluate(
        args=direct_args,
        mode="cdfquant",
        dataloader=dataloader,
        device=device,
        label_dim=label_dim,
        idx_to_class=idx_to_class,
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
        label_dim=label_dim,
        idx_to_class=idx_to_class,
        run_tag="cdfquant_cummax_round",
    )

    delta_acc = cummax_result.accuracy - direct_result.accuracy

    print()
    print(
        "=== AST Cummax Ablation "
        f"({args.bits}-bit, {direct_result.split}, {direct_result.num_samples} samples) ==="
    )
    print(f"direct_round: {direct_result.accuracy:.2f}%")
    print(f"cummax_round: {cummax_result.accuracy:.2f}%")
    print(f"Delta (cummax - direct): {delta_acc:.2f}%")

    return {
        "type": "cummax_ablation",
        "bits": args.bits,
        "split": args.split,
        "direct_round": direct_result.to_dict(),
        "cummax_round": cummax_result.to_dict(),
        "delta_accuracy": delta_acc,
    }


def run_order_ablation(
    args: argparse.Namespace,
    dataloader: DataLoader,
    device: torch.device,
    label_dim: int,
    idx_to_class: Sequence[str],
) -> Dict[str, object]:
    if args.mode not in ("cdfquant", "all"):
        print(
            "[Warn] --order-ablation is designed for CDFQuant. "
            f"Current --mode={args.mode}; forcing CDFQuant ablation only."
        )
    if len(args.ablation_seeds) < 1:
        raise ValueError("--ablation-seeds must contain at least one seed")

    print("AST Order Ablation (CDFQuant)")
    print(f"Bits: {args.bits}")
    print(f"Split: {args.split}")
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
        label_dim=label_dim,
        idx_to_class=idx_to_class,
        run_tag="cdfquant_original",
    )
    print(f"Original order      Accuracy: {original_result.accuracy:.2f}%")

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
            label_dim=label_dim,
            idx_to_class=idx_to_class,
            run_tag=f"cdfquant_rand_seed{seed}",
        )
        random_results.append(result)
        print(f"Random seed={seed:<3}   Accuracy: {result.accuracy:.2f}%")

    rand_acc = [r.accuracy for r in random_results]
    mean_acc, std_acc = _mean_std(rand_acc)

    print()
    print(f"Random permutation summary (n={len(random_results)}):")
    print(f"Accuracy: {mean_acc:.2f} ± {std_acc:.2f}")
    print(f"Delta vs original (random_mean - original): {mean_acc - original_result.accuracy:+.2f}")

    return {
        "type": "order_ablation",
        "bits": args.bits,
        "split": args.split,
        "original": original_result.to_dict(),
        "random_runs": [
            {
                "seed": seed,
                **result.to_dict(),
            }
            for seed, result in zip(args.ablation_seeds, random_results)
        ],
        "random_summary": {
            "mean_accuracy": mean_acc,
            "std_accuracy": std_acc,
            "delta_vs_original": mean_acc - original_result.accuracy,
        },
    }


def build_result_payload(
    args: argparse.Namespace,
    dataset_size: int,
    num_classes: int,
    label_mapping_source: str,
    results: Dict[str, EvalResult],
) -> Dict[str, object]:
    return {
        "task": "ast_speechcommands_eval",
        "model": "ast_speechcommands",
        "requested_mode": args.mode,
        "bits": args.bits,
        "split": args.split,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "label_csv": str(Path(args.label_csv).resolve()) if args.label_csv is not None else None,
        "label_mapping_source": label_mapping_source,
        "ast_model_file": str(Path(args.ast_model_file).resolve()),
        "audio_backend": args.audio_backend,
        "norm_scale": args.norm_scale,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_dataset_samples": dataset_size,
        "num_classes": num_classes,
        "input_fdim": args.input_fdim,
        "input_tdim": args.input_tdim,
        "fstride": args.fstride,
        "tstride": args.tstride,
        "cdf_order": args.cdf_order,
        "cdf_perm_seed": args.cdf_perm_seed,
        "use_integer_cdf": bool(args.use_integer_cdf),
        "collect_emax": bool(args.collect_emax),
        "emax_layers": list(args.emax_layers),
        "emax_output": args.emax_output,
        "results": {
            mode: result.to_dict()
            for mode, result in results.items()
        },
    }


def build_ablation_payload(
    args: argparse.Namespace,
    dataset_size: int,
    num_classes: int,
    label_mapping_source: str,
    experiment: Dict[str, object],
) -> Dict[str, object]:
    return {
        "task": "ast_speechcommands_eval",
        "model": "ast_speechcommands",
        "requested_mode": args.mode,
        "bits": args.bits,
        "split": args.split,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "label_csv": str(Path(args.label_csv).resolve()) if args.label_csv is not None else None,
        "label_mapping_source": label_mapping_source,
        "ast_model_file": str(Path(args.ast_model_file).resolve()),
        "audio_backend": args.audio_backend,
        "norm_scale": args.norm_scale,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_dataset_samples": dataset_size,
        "num_classes": num_classes,
        "input_fdim": args.input_fdim,
        "input_tdim": args.input_tdim,
        "fstride": args.fstride,
        "tstride": args.tstride,
        "cdf_order": args.cdf_order,
        "cdf_perm_seed": args.cdf_perm_seed,
        "use_integer_cdf": bool(args.use_integer_cdf),
        "collect_emax": bool(args.collect_emax),
        "emax_layers": list(args.emax_layers),
        "emax_output": args.emax_output,
        "experiment": experiment,
    }


def maybe_write_result_json(args: argparse.Namespace, payload: Dict[str, object]) -> None:
    if args.result_json is None:
        return

    output_path = Path(args.result_json).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved] {output_path}")


def main() -> None:
    args = parse_args()
    if args.order_ablation and args.cummax_ablation:
        raise ValueError("Use only one of --order-ablation or --cummax-ablation at a time.")

    if args.seed is not None:
        seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if args.seed is None:
            torch.backends.cudnn.benchmark = True
        else:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    ckpt_path = Path(args.checkpoint).resolve()
    inferred_tdim = infer_input_tdim_from_checkpoint(
        checkpoint_path=ckpt_path,
        input_fdim=args.input_fdim,
        fstride=args.fstride,
        tstride=args.tstride,
        current_input_tdim=args.input_tdim,
    )
    if inferred_tdim is not None and inferred_tdim != args.input_tdim:
        print(
            "[Info] Auto-adjust input_tdim from "
            f"{args.input_tdim} to {inferred_tdim} based on checkpoint pos_embed."
        )
        args.input_tdim = inferred_tdim

    print(f"[Info] Device: {device}")
    print(f"[Info] Seed: {args.seed}")
    print(f"[Info] Data dir: {Path(args.data_dir).resolve()}")
    if args.label_csv is not None:
        print(f"[Info] Label csv (explicit): {Path(args.label_csv).resolve()}")
    print(f"[Info] Audio backend: {args.audio_backend}")
    print(f"[Info] Norm scale: {args.norm_scale}")
    print(f"[Info] CDF order: {args.cdf_order} (seed={args.cdf_perm_seed})")
    print(f"[Info] use_integer_cdf: {args.use_integer_cdf}")
    print(f"[Info] enforce_monotone: {args.enforce_monotone}")
    print(f"[Info] collect_emax: {args.collect_emax}")
    dataloader, class_to_idx, idx_to_class, label_mapping_source = build_dataloader(args, device)
    print(f"[Info] Classes: {len(class_to_idx)}")
    print(f"[Info] Samples ({args.split}): {len(dataloader.dataset)}")

    if args.cummax_ablation:
        experiment = run_cummax_ablation(
            args=args,
            dataloader=dataloader,
            device=device,
            label_dim=len(class_to_idx),
            idx_to_class=idx_to_class,
        )
        maybe_write_result_json(
            args,
            build_ablation_payload(
                args=args,
                dataset_size=len(dataloader.dataset),
                num_classes=len(class_to_idx),
                label_mapping_source=label_mapping_source,
                experiment=experiment,
            ),
        )
    elif args.order_ablation:
        experiment = run_order_ablation(
            args=args,
            dataloader=dataloader,
            device=device,
            label_dim=len(class_to_idx),
            idx_to_class=idx_to_class,
        )
        maybe_write_result_json(
            args,
            build_ablation_payload(
                args=args,
                dataset_size=len(dataloader.dataset),
                num_classes=len(class_to_idx),
                label_mapping_source=label_mapping_source,
                experiment=experiment,
            ),
        )
    elif args.mode == "all":
        results = run_all_modes(
            args=args,
            dataloader=dataloader,
            device=device,
            label_dim=len(class_to_idx),
            idx_to_class=idx_to_class,
        )
        payload = build_result_payload(
            args=args,
            dataset_size=len(dataloader.dataset),
            num_classes=len(class_to_idx),
            label_mapping_source=label_mapping_source,
            results=results,
        )
        maybe_write_result_json(args, payload)
    else:
        result = evaluate(
            args=args,
            mode=args.mode,
            dataloader=dataloader,
            device=device,
            label_dim=len(class_to_idx),
            idx_to_class=idx_to_class,
        )
        print_single_result(result)
        payload = build_result_payload(
            args=args,
            dataset_size=len(dataloader.dataset),
            num_classes=len(class_to_idx),
            label_mapping_source=label_mapping_source,
            results={result.mode: result},
        )
        maybe_write_result_json(args, payload)


if __name__ == "__main__":
    main()

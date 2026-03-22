from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

QuantMode = Literal["fp", "uniform", "cdfquant", "repqlog", "adalog", "agqb"]
CDFOrder = Literal["original", "random"]


def _validate_attn_probs(attn_probs: Tensor) -> None:
    if not torch.is_tensor(attn_probs):
        raise TypeError("attn_probs must be a torch.Tensor")
    if attn_probs.ndim != 4:
        raise ValueError(
            f"attn_probs must have shape [B, H, N, N], got ndim={attn_probs.ndim}"
        )
    if attn_probs.shape[-1] != attn_probs.shape[-2]:
        raise ValueError(
            "attn_probs must be square in the last two dims, "
            f"got shape={tuple(attn_probs.shape)}"
        )
    if attn_probs.dtype not in (torch.float16, torch.float32):
        raise TypeError(
            f"attn_probs dtype must be float16 or float32, got {attn_probs.dtype}"
        )


def _diff_last_dim(x: Tensor) -> Tensor:
    out = torch.empty_like(x)
    out[..., 0] = x[..., 0]
    out[..., 1:] = x[..., 1:] - x[..., :-1]
    return out


def _lp_loss(pred: Tensor, tgt: Tensor, p: float = 2.0) -> Tensor:
    return (pred - tgt).abs().pow(p).mean()


class CDFQuant(nn.Module):
    """CDF quantizer for post-softmax attention probabilities."""

    def __init__(
        self,
        bits: int = 4,
        use_integer: bool = False,
        enforce_monotone: bool = False,
        order: CDFOrder = "original",
        permutation_seed: int = 0,
    ) -> None:
        super().__init__()
        if not isinstance(bits, int):
            raise TypeError(f"bits must be int, got {type(bits).__name__}")
        if bits < 1:
            raise ValueError(f"bits must be >= 1, got {bits}")
        if order not in ("original", "random"):
            raise ValueError(f"order must be 'original' or 'random', got {order}")
        if not isinstance(permutation_seed, int):
            raise TypeError(
                "permutation_seed must be int, "
                f"got {type(permutation_seed).__name__}"
            )
        self.bits = bits
        self.use_integer = use_integer
        self.enforce_monotone = enforce_monotone
        self.order = order
        self.permutation_seed = permutation_seed
        self._perm_cache: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}

    @property
    def levels(self) -> int:
        return (1 << self.bits) - 1

    def extra_repr(self) -> str:
        return (
            f"bits={self.bits}, use_integer={self.use_integer}, "
            f"enforce_monotone={self.enforce_monotone}, "
            f"order={self.order}, permutation_seed={self.permutation_seed}"
        )

    def _get_perm_and_inv(
        self,
        n: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor] | None:
        if self.order == "original":
            return None

        key = (n, str(device))
        cached = self._perm_cache.get(key)
        if cached is not None:
            return cached

        # Build permutation on CPU for deterministic behavior across devices.
        cpu_gen = torch.Generator(device="cpu")
        cpu_gen.manual_seed(self.permutation_seed)
        perm = torch.randperm(n, generator=cpu_gen).to(device=device, dtype=torch.long)

        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n, device=device, dtype=torch.long)

        self._perm_cache[key] = (perm, inv_perm)
        return perm, inv_perm

    def quantize_float(self, attn_probs: Tensor) -> Tensor:
        """Float path: quantize CDF on [0, 1], then recover by differencing."""
        _validate_attn_probs(attn_probs)
        input_dtype = attn_probs.dtype
        m = self.levels
        perm_info = self._get_perm_and_inv(attn_probs.shape[-1], attn_probs.device)

        probs_for_quant = attn_probs
        if perm_info is not None:
            perm, _ = perm_info
            probs_for_quant = attn_probs.index_select(dim=-1, index=perm)

        cdf = torch.cumsum(probs_for_quant.to(torch.float32), dim=-1)
        c_hat = torch.round(cdf * m).clamp(0, m) / m
        c_hat[..., -1] = 1.0

        if self.enforce_monotone:
            c_hat = torch.cummax(c_hat, dim=-1).values
            c_hat[..., -1] = 1.0

        p_hat = _diff_last_dim(c_hat)
        if perm_info is not None:
            _, inv_perm = perm_info
            p_hat = p_hat.index_select(dim=-1, index=inv_perm)
        return p_hat.to(input_dtype)

    def quantize_integer(self, attn_probs: Tensor) -> tuple[Tensor, Tensor]:
        """Integer path: quantize to integer CDF codes, diff in integer domain."""
        _validate_attn_probs(attn_probs)
        input_dtype = attn_probs.dtype
        m = self.levels
        perm_info = self._get_perm_and_inv(attn_probs.shape[-1], attn_probs.device)

        probs_for_quant = attn_probs
        if perm_info is not None:
            perm, _ = perm_info
            probs_for_quant = attn_probs.index_select(dim=-1, index=perm)

        if m > torch.iinfo(torch.int32).max:
            raise ValueError(
                "bits too large for int32 integer path; "
                f"got bits={self.bits} with M={m}"
            )

        cdf = torch.cumsum(probs_for_quant.to(torch.float32), dim=-1)
        nu = torch.round(cdf * m).clamp(0, m).to(torch.int32)
        nu[..., -1] = m

        if self.enforce_monotone:
            nu = torch.cummax(nu, dim=-1).values
            nu[..., -1] = m

        w_int = _diff_last_dim(nu)
        p_hat = w_int.to(torch.float32) / m
        if perm_info is not None:
            _, inv_perm = perm_info
            p_hat = p_hat.index_select(dim=-1, index=inv_perm)
            w_int = w_int.index_select(dim=-1, index=inv_perm)
        return p_hat.to(input_dtype), w_int

    def forward(self, attn_probs: Tensor) -> Tensor:
        if self.use_integer:
            p_hat, _ = self.quantize_integer(attn_probs)
            return p_hat
        return self.quantize_float(attn_probs)


class UniformQuant(nn.Module):
    """Element-wise uniform quantization baseline."""

    def __init__(self, bits: int = 4) -> None:
        super().__init__()
        if not isinstance(bits, int):
            raise TypeError(f"bits must be int, got {type(bits).__name__}")
        if bits < 1:
            raise ValueError(f"bits must be >= 1, got {bits}")
        self.bits = bits

    @property
    def levels(self) -> int:
        return (1 << self.bits) - 1

    def extra_repr(self) -> str:
        return f"bits={self.bits}"

    def forward(self, attn_probs: Tensor, renorm: bool = True) -> Tensor:
        _validate_attn_probs(attn_probs)
        input_dtype = attn_probs.dtype
        m = self.levels

        p_hat = torch.round(attn_probs.to(torch.float32) * m).clamp(0, m) / m
        if renorm:
            row_sum = p_hat.sum(dim=-1, keepdim=True)
            # Fallback to original probabilities when a row quantizes to all zeros.
            p_hat = torch.where(
                row_sum > 0,
                p_hat / row_sum,
                attn_probs.to(torch.float32),
            )
        return p_hat.to(input_dtype)


class RepQLogQuant(nn.Module):
    """RepQ-style log-sqrt(2) quantizer for post-softmax probabilities."""

    def __init__(self, bits: int = 4) -> None:
        super().__init__()
        if not isinstance(bits, int):
            raise TypeError(f"bits must be int, got {type(bits).__name__}")
        if bits < 2:
            raise ValueError(f"bits must be >= 2, got {bits}")
        self.bits = bits
        self.levels = 1 << bits
        self.delta: Tensor | None = None
        self.inited = False

    def extra_repr(self) -> str:
        return f"bits={self.bits}, inited={self.inited}"

    def _quantize(self, x: Tensor, delta: Tensor) -> Tensor:
        sqrt2_minus_1 = torch.sqrt(
            torch.tensor(2.0, device=x.device, dtype=x.dtype)
        ) - 1.0
        x_int = torch.round(-torch.log2(torch.clamp(x / delta, min=torch.finfo(x.dtype).tiny)) * 2.0)
        mask = x_int >= self.levels
        x_quant = torch.clamp(x_int, 0, self.levels - 1)
        odd_mask = (torch.remainder(x_quant, 2.0) * sqrt2_minus_1) + 1.0
        x_float_q = torch.pow(2.0, -torch.ceil(x_quant / 2.0)) * odd_mask * delta
        x_float_q = torch.where(mask, torch.zeros_like(x_float_q), x_float_q)
        return x_float_q

    def _init_delta(self, x: Tensor) -> Tensor:
        x_fp32 = x.detach().to(torch.float32)
        flat = x_fp32.reshape(-1)
        best_delta = flat.max()
        best_score = torch.tensor(float("inf"), device=x_fp32.device)
        for pct in (0.999, 0.9999, 0.99999):
            try:
                cand = torch.quantile(flat, pct)
            except Exception:
                cand = torch.tensor(
                    float(torch.nan_to_num(flat.max(), nan=0.0).item()),
                    device=x_fp32.device,
                    dtype=torch.float32,
                )
            cand = torch.clamp(cand, min=torch.finfo(torch.float32).tiny)
            x_q = self._quantize(x_fp32, cand)
            score = _lp_loss(x_fp32, x_q, p=2.0)
            if bool(score < best_score):
                best_score = score
                best_delta = cand
        return best_delta

    def forward(self, attn_probs: Tensor) -> Tensor:
        _validate_attn_probs(attn_probs)
        input_dtype = attn_probs.dtype
        x = attn_probs.to(torch.float32)
        if not self.inited:
            self.delta = self._init_delta(x)
            self.inited = True
        assert self.delta is not None
        return self._quantize(x, self.delta).to(input_dtype)


class AdaLogQuant(nn.Module):
    """AdaLog-style adaptive logarithmic quantizer for post-softmax probabilities."""

    def __init__(
        self,
        bits: int = 4,
        q_min: int = 10,
        q_max: int = 110,
        sample_size: int = 131072,
    ) -> None:
        super().__init__()
        if not isinstance(bits, int):
            raise TypeError(f"bits must be int, got {type(bits).__name__}")
        if bits < 2:
            raise ValueError(f"bits must be >= 2, got {bits}")
        if q_min < 1 or q_max < q_min:
            raise ValueError(f"Invalid q range: q_min={q_min}, q_max={q_max}")
        if sample_size < 1024:
            raise ValueError(f"sample_size must be >= 1024, got {sample_size}")
        self.bits = bits
        self.q_min = q_min
        self.q_max = q_max
        self.sample_size = sample_size
        self.r = 37
        self.scale = 1.0
        self._samples: Tensor | None = None
        self.calibrating = False
        self.calibrated = False
        self._last_num_samples = 0
        self.register_buffer("q", torch.tensor(int(self.r), dtype=torch.int32))
        self.register_buffer("table1", torch.zeros((1 << bits), dtype=torch.float32))
        self.register_buffer("table2", torch.zeros((1 << bits), dtype=torch.float32))
        self._update_table()

    @property
    def n_levels(self) -> int:
        return 1 << (self.bits - 1)

    def extra_repr(self) -> str:
        return (
            f"bits={self.bits}, q={int(self.q.item())}, "
            f"q_range=[{self.q_min},{self.q_max}], calibrated={self.calibrated}"
        )

    def _update_table(self) -> None:
        scale_factor = 4 * self.n_levels - 2
        q_value = int(self.q.item())
        for i in range(0, self.n_levels * 2):
            val = round((2 ** (-((q_value * i) % self.r) / self.r)) * scale_factor) / scale_factor
            self.table1[i] = float((i * q_value) // self.r)
            self.table2[i] = float(val)

    def _quantize_with_q(self, x: Tensor, q_value: int) -> Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        scaled_x = torch.clamp(x_fp32 / self.scale, min=1e-15, max=1.0)
        x_quant = torch.round(-torch.log2(scaled_x) * self.r / float(q_value))
        mask = x_quant < (2 * self.n_levels)
        x_quant = torch.clamp(x_quant, 0, 2 * self.n_levels - 1).to(torch.long)

        table1 = torch.empty(2 * self.n_levels, dtype=torch.float32, device=x_fp32.device)
        table2 = torch.empty(2 * self.n_levels, dtype=torch.float32, device=x_fp32.device)
        scale_factor = 4 * self.n_levels - 2
        for i in range(0, 2 * self.n_levels):
            val = round((2 ** (-((q_value * i) % self.r) / self.r)) * scale_factor) / scale_factor
            table1[i] = float((i * q_value) // self.r)
            table2[i] = float(val)

        x_dequant = (2.0 ** (-table1[x_quant])) * table2[x_quant] * self.scale
        x_dequant = torch.where(mask, x_dequant, torch.zeros_like(x_dequant))
        return x_dequant.to(input_dtype)

    def _merge_samples(self, new_samples: Tensor) -> None:
        new_samples = new_samples.detach().to(torch.float32).flatten().cpu()
        if new_samples.numel() > self.sample_size:
            perm = torch.randperm(new_samples.numel())[: self.sample_size]
            new_samples = new_samples[perm]
        if self._samples is None:
            self._samples = new_samples
        else:
            merged = torch.cat([self._samples, new_samples], dim=0)
            if merged.numel() > self.sample_size:
                perm = torch.randperm(merged.numel())[: self.sample_size]
                merged = merged[perm]
            self._samples = merged
        self._last_num_samples = int(self._samples.numel())

    def begin_calibration(self) -> None:
        self._samples = None
        self._last_num_samples = 0
        self.calibrating = True
        self.calibrated = False

    def finish_calibration(self) -> None:
        if self._samples is None or self._samples.numel() == 0:
            self.calibrating = False
            self.calibrated = True
            return
        samples = self._samples.to(torch.float32)
        best_q = int(self.q.item())
        best_loss = float("inf")
        for q_value in range(self.q_min, self.q_max + 1):
            dequant = self._quantize_with_q(samples, q_value).to(torch.float32)
            loss = float(_lp_loss(samples, dequant, p=2.0).item())
            if loss < best_loss:
                best_loss = loss
                best_q = q_value
        self.q.fill_(int(best_q))
        self._update_table()
        self.calibrating = False
        self.calibrated = True
        self._samples = None

    def calibration_summary(self) -> dict[str, int | bool]:
        return {
            "q": int(self.q.item()),
            "num_samples": int(self._last_num_samples),
            "calibrated": bool(self.calibrated),
        }

    def forward(self, attn_probs: Tensor) -> Tensor:
        _validate_attn_probs(attn_probs)
        if self.calibrating:
            self._merge_samples(attn_probs)
            return attn_probs
        return self._quantize_with_q(attn_probs, int(self.q.item()))


class AGQBQuant(nn.Module):
    """AGQB-style adaptive-granularity log quantizer for post-softmax probabilities."""

    def __init__(
        self,
        bits: int = 4,
        n_min: int = 64,
        n_max: int = 127,
        sample_size: int = 131072,
    ) -> None:
        super().__init__()
        if not isinstance(bits, int):
            raise TypeError(f"bits must be int, got {type(bits).__name__}")
        if bits < 2:
            raise ValueError(f"bits must be >= 2, got {bits}")
        if n_min < 1 or n_max < n_min:
            raise ValueError(f"Invalid n range: n_min={n_min}, n_max={n_max}")
        if sample_size < 1024:
            raise ValueError(f"sample_size must be >= 1024, got {sample_size}")
        self.bits = bits
        self.n_min = n_min
        self.n_max = n_max
        self.sample_size = sample_size
        self.q = 37
        self.scale = 1.0
        self._samples: Tensor | None = None
        self._last_num_samples = 0
        self.calibrating = False
        self.calibrated = False
        self.register_buffer("n", torch.tensor(int(self.q), dtype=torch.int32))
        self.register_buffer("table1", torch.zeros((1 << bits), dtype=torch.float32))
        self.register_buffer("table2", torch.zeros((1 << bits), dtype=torch.float32))
        self._update_table()

    @property
    def n_levels(self) -> int:
        return 1 << (self.bits - 1)

    def extra_repr(self) -> str:
        return (
            f"bits={self.bits}, n={int(self.n.item())}, "
            f"n_range=[{self.n_min},{self.n_max}], calibrated={self.calibrated}"
        )

    def _update_table(self) -> None:
        n_value = int(self.n.item())
        scale_factor = 4 * self.n_levels - 2
        for i in range(0, self.n_levels * 2):
            val = round((2 ** (-((self.q * i) % n_value) / n_value)) * scale_factor) / scale_factor
            self.table1[i] = float((i * self.q) // n_value)
            self.table2[i] = float(val)

    def _quantize_with_n(self, x: Tensor, n_value: int) -> Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        scaled_x = torch.clamp(x_fp32 / self.scale, min=1e-15, max=1.0)
        x_quant = torch.round(-torch.log2(scaled_x) * n_value / float(self.q))
        mask = x_quant < (2 * self.n_levels)
        x_quant = torch.clamp(x_quant, 0, 2 * self.n_levels - 1).to(torch.long)

        table1 = torch.empty(2 * self.n_levels, dtype=torch.float32, device=x_fp32.device)
        table2 = torch.empty(2 * self.n_levels, dtype=torch.float32, device=x_fp32.device)
        scale_factor = 4 * self.n_levels - 2
        for i in range(0, 2 * self.n_levels):
            val = round((2 ** (-((self.q * i) % n_value) / n_value)) * scale_factor) / scale_factor
            table1[i] = float((i * self.q) // n_value)
            table2[i] = float(val)

        x_dequant = (2.0 ** (-table1[x_quant])) * table2[x_quant] * self.scale
        x_dequant = torch.where(mask, x_dequant, torch.zeros_like(x_dequant))
        return x_dequant.to(input_dtype)

    def _merge_samples(self, new_samples: Tensor) -> None:
        new_samples = new_samples.detach().to(torch.float32).flatten().cpu()
        if new_samples.numel() > self.sample_size:
            perm = torch.randperm(new_samples.numel())[: self.sample_size]
            new_samples = new_samples[perm]
        if self._samples is None:
            self._samples = new_samples
        else:
            merged = torch.cat([self._samples, new_samples], dim=0)
            if merged.numel() > self.sample_size:
                perm = torch.randperm(merged.numel())[: self.sample_size]
                merged = merged[perm]
            self._samples = merged
        self._last_num_samples = int(self._samples.numel())

    def begin_calibration(self) -> None:
        self._samples = None
        self._last_num_samples = 0
        self.calibrating = True
        self.calibrated = False

    def finish_calibration(self) -> None:
        if self._samples is None or self._samples.numel() == 0:
            self.calibrating = False
            self.calibrated = True
            return
        samples = self._samples.to(torch.float32)
        best_n = int(self.n.item())
        best_loss = float("inf")
        for n_value in range(self.n_min, self.n_max + 1):
            dequant = self._quantize_with_n(samples, n_value).to(torch.float32)
            loss = float(_lp_loss(samples, dequant, p=2.0).item())
            if loss < best_loss:
                best_loss = loss
                best_n = n_value
        self.n.fill_(int(best_n))
        self._update_table()
        self.calibrating = False
        self.calibrated = True
        self._samples = None

    def calibration_summary(self) -> dict[str, int | bool]:
        return {
            "n": int(self.n.item()),
            "num_samples": int(self._last_num_samples),
            "calibrated": bool(self.calibrated),
        }

    def forward(self, attn_probs: Tensor) -> Tensor:
        _validate_attn_probs(attn_probs)
        if self.calibrating:
            self._merge_samples(attn_probs)
            return attn_probs
        return self._quantize_with_n(attn_probs, int(self.n.item()))


def compute_emax(p_original: Tensor, p_quantized: Tensor) -> Tensor:
    """Compute E_max = max_k |cumsum(p_hat - p)[k]| for each row."""
    _validate_attn_probs(p_original)
    _validate_attn_probs(p_quantized)
    if p_original.shape != p_quantized.shape:
        raise ValueError(
            "p_original and p_quantized must have the same shape, "
            f"got {tuple(p_original.shape)} and {tuple(p_quantized.shape)}"
        )

    prefix_err = torch.cumsum(
        p_quantized.to(torch.float32) - p_original.to(torch.float32),
        dim=-1,
    )
    return prefix_err.abs().amax(dim=-1)


class _PatchedAttnDrop(nn.Module):
    def __init__(
        self,
        base_drop: nn.Module,
        bits: int,
        mode: QuantMode,
        uniform_renorm: bool,
        enforce_monotone: bool,
        use_integer_cdf: bool,
        cdf_order: CDFOrder,
        cdf_perm_seed: int,
    ) -> None:
        super().__init__()
        self.base_drop = base_drop
        self.mode = mode
        self.uniform_renorm = uniform_renorm
        self.uniform_quant = UniformQuant(bits=bits)
        self.cdf_quant = CDFQuant(
            bits=bits,
            use_integer=use_integer_cdf,
            enforce_monotone=enforce_monotone,
            order=cdf_order,
            permutation_seed=cdf_perm_seed,
        )
        self.repq_log_quant = RepQLogQuant(bits=bits)
        self.adalog_quant = AdaLogQuant(bits=bits)
        self.agqb_quant = AGQBQuant(bits=bits)

    def forward(self, attn_probs: Tensor) -> Tensor:
        if self.mode == "fp":
            quantized = attn_probs
        elif self.mode == "uniform":
            quantized = self.uniform_quant(attn_probs, renorm=self.uniform_renorm)
        elif self.mode == "cdfquant":
            quantized = self.cdf_quant(attn_probs)
        elif self.mode == "repqlog":
            quantized = self.repq_log_quant(attn_probs)
        elif self.mode == "adalog":
            quantized = self.adalog_quant(attn_probs)
        elif self.mode == "agqb":
            quantized = self.agqb_quant(attn_probs)
        else:
            raise ValueError(f"Unsupported quantization mode: {self.mode}")
        return self.base_drop(quantized)

    def begin_calibration(self) -> None:
        if self.mode == "adalog":
            self.adalog_quant.begin_calibration()
        if self.mode == "agqb":
            self.agqb_quant.begin_calibration()

    def finish_calibration(self) -> None:
        if self.mode == "adalog":
            self.adalog_quant.finish_calibration()
        if self.mode == "agqb":
            self.agqb_quant.finish_calibration()

    def calibration_summary(self) -> dict[str, int | bool] | None:
        if self.mode == "adalog":
            return self.adalog_quant.calibration_summary()
        if self.mode == "agqb":
            return self.agqb_quant.calibration_summary()
        return None


def _is_timm_attention_module(module: nn.Module) -> bool:
    return (
        module.__class__.__name__ == "Attention"
        and module.__class__.__module__.startswith("timm.")
    )


def patch_model_with_cdfquant(
    model: nn.Module,
    bits: int = 4,
    mode: QuantMode = "cdfquant",
    uniform_renorm: bool = True,
    enforce_monotone: bool = False,
    use_integer_cdf: bool = False,
    cdf_order: CDFOrder = "original",
    cdf_perm_seed: int = 0,
) -> nn.Module:
    """Patch timm Attention modules at `attn_drop` to insert quantization."""
    if mode not in ("fp", "uniform", "cdfquant", "repqlog", "adalog", "agqb"):
        raise ValueError(f"Unsupported mode: {mode}")
    if cdf_order not in ("original", "random"):
        raise ValueError(f"Unsupported cdf_order: {cdf_order}")

    unpatch_model_with_cdfquant(model)

    patch_records: list[tuple[nn.Module, nn.Module]] = []
    for module in model.modules():
        if not _is_timm_attention_module(module):
            continue
        if not hasattr(module, "attn_drop"):
            continue
        if not isinstance(module.attn_drop, nn.Module):
            continue

        original_drop = module.attn_drop
        module.attn_drop = _PatchedAttnDrop(
            base_drop=original_drop,
            bits=bits,
            mode=mode,
            uniform_renorm=uniform_renorm,
            enforce_monotone=enforce_monotone,
            use_integer_cdf=use_integer_cdf,
            cdf_order=cdf_order,
            cdf_perm_seed=cdf_perm_seed,
        )
        patch_records.append((module, original_drop))

    setattr(model, "_cdfquant_patch_records", patch_records)
    return model


def unpatch_model_with_cdfquant(model: nn.Module) -> nn.Module:
    """Restore all patched timm Attention modules."""
    patch_records = getattr(model, "_cdfquant_patch_records", None)
    if not patch_records:
        return model

    for module, original_drop in patch_records:
        module.attn_drop = original_drop

    delattr(model, "_cdfquant_patch_records")
    return model


def test_cdfquant() -> None:
    torch.manual_seed(0)

    b, h, n = 2, 3, 8
    eps = 1e-6

    for bits in (2, 3, 4):
        m = (1 << bits) - 1
        delta = 1.0 / m

        logits = torch.randn(b, h, n, n, dtype=torch.float32)
        p = torch.softmax(logits, dim=-1)

        cdf_quant_fp = CDFQuant(bits=bits, use_integer=False, enforce_monotone=True)
        p_hat_fp = cdf_quant_fp(p)

        assert p_hat_fp.shape == p.shape
        assert bool((p_hat_fp >= 0).all())
        assert float((p_hat_fp.sum(dim=-1) - 1.0).abs().max()) < 1e-6

        emax = compute_emax(p, p_hat_fp)
        assert float(emax.max()) <= (delta / 2.0 + eps)

        cdf_quant_int = CDFQuant(bits=bits, use_integer=True, enforce_monotone=True)
        p_hat_int, w_int = cdf_quant_int.quantize_integer(p)

        assert p_hat_int.shape == p.shape
        assert bool((p_hat_int >= 0).all())
        assert float((p_hat_int.sum(dim=-1) - 1.0).abs().max()) < 1e-6
        assert bool((w_int.sum(dim=-1) == m).all())

        # Random-order variant should still keep valid probability constraints.
        cdf_quant_rand = CDFQuant(
            bits=bits,
            use_integer=False,
            enforce_monotone=True,
            order="random",
            permutation_seed=123,
        )
        p_hat_rand = cdf_quant_rand(p)
        assert p_hat_rand.shape == p.shape
        assert bool((p_hat_rand >= 0).all())
        assert float((p_hat_rand.sum(dim=-1) - 1.0).abs().max()) < 1e-6

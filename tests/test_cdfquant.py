import torch

from cdfquant import CDFQuant, UniformQuant, compute_emax


def _make_probs(seed: int = 0, n: int = 8) -> torch.Tensor:
    torch.manual_seed(seed)
    logits = torch.randn(2, 3, n, n, dtype=torch.float32)
    return torch.softmax(logits, dim=-1)


def test_cdfquant_preserves_simplex_in_float_mode() -> None:
    probs = _make_probs()
    quant = CDFQuant(bits=4, use_integer=False, enforce_monotone=True)

    quantized = quant(probs)

    assert quantized.shape == probs.shape
    assert torch.all(quantized >= 0)
    assert torch.allclose(
        quantized.sum(dim=-1),
        torch.ones_like(quantized.sum(dim=-1)),
        atol=1e-6,
    )


def test_cdfquant_preserves_simplex_in_integer_mode() -> None:
    probs = _make_probs()
    quant = CDFQuant(bits=4, use_integer=True, enforce_monotone=True)

    quantized, integer_codes = quant.quantize_integer(probs)

    assert quantized.shape == probs.shape
    assert torch.all(quantized >= 0)
    assert torch.allclose(
        quantized.sum(dim=-1),
        torch.ones_like(quantized.sum(dim=-1)),
        atol=1e-6,
    )
    assert torch.all(integer_codes.sum(dim=-1) == ((1 << 4) - 1))


def test_cdfquant_prefix_error_matches_theoretical_bound() -> None:
    probs = _make_probs(seed=1)
    bits = 4
    delta = 1.0 / ((1 << bits) - 1)
    quant = CDFQuant(bits=bits, use_integer=False, enforce_monotone=True)

    quantized = quant(probs)
    emax = compute_emax(probs, quantized)

    assert float(emax.max()) <= delta / 2.0 + 1e-6


def test_random_order_variant_still_returns_valid_probabilities() -> None:
    probs = _make_probs(seed=2)
    quant = CDFQuant(
        bits=3,
        use_integer=False,
        enforce_monotone=True,
        order="random",
        permutation_seed=123,
    )

    quantized = quant(probs)

    assert torch.all(quantized >= 0)
    assert torch.allclose(
        quantized.sum(dim=-1),
        torch.ones_like(quantized.sum(dim=-1)),
        atol=1e-6,
    )


def test_uniform_renorm_falls_back_for_all_zero_rows() -> None:
    probs = torch.full((1, 1, 8, 8), 1.0 / 8.0, dtype=torch.float32)
    quant = UniformQuant(bits=2)

    quantized = quant(probs, renorm=True)

    assert torch.allclose(quantized, probs, atol=1e-6)

"""CPU tests for sglang_spyre_backend.host_sampling (no card). Seeds go through the CPU generator only:
torch.manual_seed would also seed the registered Spyre device and start its runtime."""

import os

import pytest
import torch

from sglang_spyre_backend.host_sampling import inverse_cdf_sample


def _freqs(probs_row, n_batches, block):
    vocab = probs_row.numel()
    probs = probs_row.unsqueeze(0).repeat(4096, 1)
    counts = torch.zeros(vocab, dtype=torch.float64)
    for _ in range(n_batches):
        counts += torch.bincount(inverse_cdf_sample(probs, block=block).long(), minlength=vocab).double()
    return counts, 4096 * n_batches


@pytest.mark.parametrize("vocab,block", [(1000, 64), (1000, 256), (4099, 256), (256, 256)])
def test_matches_distribution(vocab, block):
    torch.default_generator.manual_seed(0)
    logits = torch.randn(vocab) * 3
    logits[::7] = -float("inf")
    probs = torch.softmax(logits, -1)
    counts, n = _freqs(probs, 60, block)
    assert counts[probs == 0].sum() == 0
    expected = probs.double() * n
    mask = expected > 5
    chi2 = (((counts - expected) ** 2) / expected)[mask].sum().item()
    dof = int(mask.sum())
    # chi2 mean = dof, sd = sqrt(2 dof); 5 sd bound
    assert chi2 < dof + 5 * (2 * dof) ** 0.5, (chi2, dof)


def test_unnormalized_and_peaked_rows():
    torch.default_generator.manual_seed(1)
    probs = torch.zeros(3, 49159)
    probs[0, 49158] = 2.0  # last token only, row sum 2
    probs[1, 0] = 1e-3  # first token only
    probs[2, 300] = 0.25
    probs[2, 40000] = 0.75
    out = torch.stack([inverse_cdf_sample(probs) for _ in range(2000)])
    assert out.dtype == torch.int32 and out.shape == (2000, 3)
    assert (out[:, 0] == 49158).all() and (out[:, 1] == 0).all()
    assert set(out[:, 2].tolist()) == {300, 40000}
    frac = (out[:, 2] == 40000).double().mean().item()
    assert abs(frac - 0.75) < 0.05


def test_same_seed_same_tokens():
    probs = torch.softmax(torch.randn(4, 49159) * 5, -1)
    torch.default_generator.manual_seed(123)
    a = [inverse_cdf_sample(probs) for _ in range(5)]
    torch.default_generator.manual_seed(123)
    b = [inverse_cdf_sample(probs) for _ in range(5)]
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_install_patches_sglang_simple_path(monkeypatch):
    sampler_mod = pytest.importorskip("sglang.srt.layers.sampler")
    from sglang_spyre_backend import host_sampling

    stock = sampler_mod.sampling_from_probs_torch
    stock = getattr(stock, "__wrapped__", stock)
    calls = []

    def fake_stock(probs, sampling_seeds=None, positions=None):  # stands in for SGLang's seeded (compiled) path
        calls.append(sampling_seeds)
        return torch.zeros(probs.shape[0], dtype=torch.int32)

    try:
        sampler_mod.sampling_from_probs_torch = fake_stock
        monkeypatch.setenv("SPYRE_HOST_SAMPLING", "1")
        assert host_sampling.install()
        patched = sampler_mod.sampling_from_probs_torch
        assert patched._spyre_host_sampling and patched.__wrapped__ is fake_stock
        assert host_sampling.install() and sampler_mod.sampling_from_probs_torch is patched  # idempotent
        probs = torch.softmax(torch.randn(4, 1000), -1)
        torch.default_generator.manual_seed(5)
        got = patched(probs)
        torch.default_generator.manual_seed(5)
        assert torch.equal(got, inverse_cdf_sample(probs)) and calls == []
        # seeded requests keep SGLang's deterministic path
        seed = torch.tensor([1, 2, 3, 4])
        patched(probs, sampling_seeds=seed, positions=torch.arange(4))
        assert len(calls) == 1 and calls[0] is seed
    finally:
        sampler_mod.sampling_from_probs_torch = stock


def test_disabled_by_env(monkeypatch):
    pytest.importorskip("sglang.srt.layers.sampler")
    from sglang_spyre_backend import host_sampling

    monkeypatch.setenv("SPYRE_HOST_SAMPLING", "0")
    assert host_sampling.install() is False

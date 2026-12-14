"""Card-free: the grouped in-graph expert loop (spyre-inference #1630, G experts per trip) equals
the one-expert-per-trip loop and a dense reference."""

import pytest
import torch

pytest.importorskip("torch_spyre")
import torch_spyre  # noqa: E402,F401  (registers the spyre ops for_each_tile's markers use)
from sglang_spyre_backend.attn_select import torch_spyre_runs_port  # noqa: E402
from sglang_spyre_backend.moe import SpyreMoERecipe, _moe_persistent_in_graph  # noqa: E402

# An eager for_each_tile compiles through torch-spyre's lazy PrivateUse1 path, which starts the Spyre
# runtime (the CPU suite's card guard refuses it, on cab4721 and 57f6bd95 alike): this is a card test,
# run only with SPYRE_CARD_TESTS=1 on a pinned card; the grouped loop also needs torch-spyre >= 57f6bd95.
import os  # noqa: E402

needs_port_stack = pytest.mark.skipif(
    os.environ.get("SPYRE_CARD_TESTS") != "1" or not torch_spyre_runs_port(),
    reason="card test (SPYRE_CARD_TESTS=1) on torch-spyre >= 57f6bd95",
)


@needs_port_stack
@pytest.mark.parametrize("group", [2, 4])
def test_grouped_loop_matches_one_per_trip(group):
    from torch_spyre._inductor import config as spyre_config

    # A host Generator, not torch.manual_seed: with torch_spyre imported, manual_seed also seeds the
    # Spyre device and starts its runtime (the CPU suite's card guard refuses that).
    g = torch.Generator().manual_seed(0)
    t, h, m, e = 256, 16, 24, 8
    f64 = dict(dtype=torch.float64, generator=g)
    x = torch.randn(t, h, **f64)
    route = torch.rand(t, e, 1, **f64)
    gate, up, down = torch.randn(e, h, m, **f64), torch.randn(e, h, m, **f64), torch.randn(e, m, h, **f64)
    one = _moe_persistent_in_graph(x, route, gate, up, down, "gelu_tanh", group=1)
    with spyre_config.patch({"sencores": 32}):
        grouped = _moe_persistent_in_graph(x, route, gate, up, down, "gelu_tanh", group=group)
    act = torch.nn.functional.gelu(torch.einsum("th,ehm->etm", x, gate), approximate="tanh") * torch.einsum(
        "th,ehm->etm", x, up)
    dense = (torch.einsum("etm,emh->eth", act, down) * route.permute(1, 0, 2)).sum(0)
    assert torch.allclose(one, dense, rtol=1e-10, atol=1e-10)
    assert torch.allclose(grouped, one, rtol=1e-10, atol=1e-10)


def test_experts_per_trip_range():
    r = SpyreMoERecipe(activation="gelu_tanh", routing="full_softmax", expert_group=4, expert_group_tokens=(128, 512))
    assert [r.experts_per_trip(n) for n in (64, 128, 512, 1024)] == [1, 4, 4, 1]

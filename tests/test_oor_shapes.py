"""oor_closer: the chunk prefill (K16/K32) at every F1 bucket the e2e reaches, Qwen3.8 TP4 rank shapes, vs the fp32
host recurrence: same gates as test_qwen38_rank_shapes_dl16_gate (y <= max(2*DL16, 5e-3), ssm <= 1e-5, conv exact)."""
import pytest
import test_gdn_prefill_device as p

CASES = [(40, 64), (100, 128), (192, 256), (457, 512)]


@pytest.mark.parametrize("form", [("chunk", 16), ("chunk", 32)])
@pytest.mark.parametrize("T,R", CASES)
def test_oor_bucket_shapes(T, R, form, monkeypatch):
    layer = p._Layer(4, 12, 128, 128, seed=7)
    y, ref_y, conv, ref_conv, ssm, ref_ssm, *_ = p._run(layer, T, R, [T], form=form, monkeypatch=monkeypatch)
    y_rel, s_rel = p._rel(y, ref_y), p._rel(ssm, ref_ssm)
    dl16 = p._rel(p.dev.round_dl16(ref_y.float()), ref_y)
    gate = max(2 * dl16, 5e-3)
    print(f"OOR_CPU {form} T={T} R={R}: y rel {y_rel:.2e} gate {gate:.2e} ssm rel {s_rel:.2e}")
    assert y_rel <= gate and s_rel <= 1e-5
    assert p.torch.equal(conv, ref_conv)

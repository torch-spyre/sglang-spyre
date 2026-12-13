"""speed_pusher: card-free torch_spyre lowering (TORCH_SPYRE_FRONTEND_ONLY=1, the card runtime refuses to start) of the
on-card GDN prefill chunk graph at Qwen3.8-27B TP4 rank shapes (HK 4, HV 12, Dk = Dv 128). Port of
agent-aar/tools/aar_lower.py's mechanism. One process lowers every case in sequence:

  new<R>k<K>   gdn_device._prefill_chunk_graph (per-row y placement)
  old<R>k<K>   the variant that failed on the card 2026-11-29 (selkT @ y matmul) -- the detector control
  node<R>      gdn_device._tree_node_graph (card-proven control)

Each case prints SPD_LOWER <case> PASS|FAIL <reason>. FAIL = a lowering error (torch-spyre "Unsupported", stick /
canonicalize / layout errors) raised before code generation finished; the frontend-only end-of-compile error
(no runtime) counts as PASS once an SDSC bundle was produced. usage: python spd_lower.py new256k16 old256k16 ..."""
import glob, importlib, os, re, sys, time, traceback
os.environ.setdefault("TORCH_SPYRE_FRONTEND_ONLY", "1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
assert os.environ["TORCH_SPYRE_FRONTEND_ONLY"] == "1"


def _refuse(*a, **k):
    raise RuntimeError("spd_lower tried to open a Spyre card")


_C = importlib.import_module("torch_spyre._C")
_C.start_runtime = _refuse
import torch  # noqa: E402
import torch_spyre  # noqa: E402
torch_spyre._autoload()
torch.spyre._impl._initialized = True
from torch_spyre._C import SpyreTensorLayout  # noqa: E402
import torch_spyre._inductor.propagate_layouts as _PL  # noqa: E402
_orig_dtl = torch.Tensor.device_tensor_layout


def _fake_dtl(self):
    if isinstance(self, torch._subclasses.FakeTensor) and self.device.type == "spyre":
        return SpyreTensorLayout(list(self.shape), self.dtype)
    return _orig_dtl(self)


torch.Tensor.device_tensor_layout = _fake_dtl
_orig_pft = _PL.placement_from_tensor
_PL.placement_from_tensor = lambda t: None if isinstance(t, torch._subclasses.FakeTensor) else _orig_pft(t)
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: E402
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402
from sglang_spyre_backend import gdn_device as dev  # noqa: E402

HK, HV, DK, DV, KC = 4, 12, 128, 128, 4
C = 2 * HK * DK + HV * DV
WQ = 2 * HK * DK + 2 * HV * DV
BA = dev.ba_layout(HV)[0]
EPS = 1e-6
h = torch.float16
P = [((KC, C), h), ((KC, C), h), ((BA, HV * (DK + DV)), h), ((HV, 1, DK), h), ((HV, 1, DK), h),
     ((HV, 1, DK), h), ((HV, 1, DK), h), ((DV, DV), h), ((DV,), h), ((DV,), h)]
ROOT = [((1, 3, C), h), ((1, HV, DV, DK), h), ((1, HV, DV, DK), h)]


def build(name):
    m = re.match(r"(new|old|node)(\d+)(?:k(\d+))?$", name)
    kind, R, K = m.group(1), int(m.group(2)), int(m.group(3) or 1)
    if kind == "node":
        specs = [((R, WQ), h), ((R, BA), h), ((R, 1), h), ((R, HV * DV), h)] + ROOT + P
        return (lambda *a: dev._tree_node_graph(*a, HK, HV, DK, DV, EPS)), specs
    specs = [((R, WQ), h), ((R, BA), h), ((K, R), h), ((R, K), h), ((R, HV * DV), h)] + ROOT + \
        [((3 * K, 3 + K), h), ((3, 3 + K), h), ((K, 1, 1, 1), h), ((K, K, 1, 1, 1), h)] + P
    if kind == "new":
        specs[3] = ((K, R, 1), h)  # oor_closer: selkT as [K, R, 1]
        return (lambda *a: dev._prefill_chunk_graph(*a, HK, HV, DK, DV, EPS)), specs

    def old(*a):  # the 2026-11-29 card-failing tail y_acc + selkT @ y (detector control; never on a card)
        dev._PREFILL_MATMUL_TAIL = True
        try:
            return dev._prefill_chunk_graph(*a, HK, HV, DK, DV, EPS)
        finally:
            dev._PREFILL_MATMUL_TAIL = False
    return old, specs


def main():
    from torch._inductor.compile_fx import compile_fx
    for name in sys.argv[1:]:
        t0 = time.time()
        before = set(glob.glob(os.path.join(os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/tmp"), "**", "*sdsc*"),
                               recursive=True))
        verdict, why = "PASS", "lowered"
        try:
            fn, specs = build(name)
            with FakeTensorMode(allow_non_fake_inputs=False):
                fakes = [torch.empty(s, dtype=d, device="spyre") for s, d in specs]
                gm = make_fx(fn)(*fakes)
            try:
                compile_fx(gm, fakes)
            except Exception as e:  # frontend-only: no runnable kernel; a LOWERING error is a fail
                msg = f"{type(e).__name__} {e}"
                bad = re.search(r"Unsupported|canonicalize|stick incompat|does not support|LayoutError|"
                                r"no mechanism|propagate_layouts", msg)
                if bad:
                    verdict, why = "FAIL", msg[:400].replace("\n", " ")
                else:
                    why = "frontend-only end: " + msg[:160].replace("\n", " ")
        except Exception as e:
            traceback.print_exc()
            verdict, why = "FAIL", f"{type(e).__name__} {str(e)[:300]}".replace("\n", " ")
        after = set(glob.glob(os.path.join(os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/tmp"), "**", "*sdsc*"),
                              recursive=True))
        print(f"SPD_LOWER {name} {verdict} new_sdsc={len(after - before)} {time.time() - t0:.1f}s {why}", flush=True)


if __name__ == "__main__":
    main()

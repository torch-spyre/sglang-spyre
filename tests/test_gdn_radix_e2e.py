"""Card-free: SGLang's mamba radix cache (``extra_buffer``) on the Spyre GDN backend, end to end.

An in-process sglang ``Scheduler`` (tests/eagle_harness_cpu.py: tiny random Qwen3.5 target, GDN + gated full
attention on the Spyre paged attention / GDN backends' host code, fp32) serves a shared-prefix workload with the
radix cache ON and OFF. Every request's greedy output must be token-identical, and the ON run must really hit
(``Req.cached_tokens`` > 0, so the GDN layers start from a tracked state snapshot restored by copy-on-write):

- prefixes longer than one chunked-prefill chunk (``chunked_prefill_size`` 128 < prompt), so a chunk ends
  inside the shared prefix and tracking continues across chunks;
- repeats, partial-prefix matches and generated-token reuse (a follow-up turn whose prompt contains the
  previous answer: the decode-time track snapshots);
- a small mamba pool (``max_mamba_cache_size``), so tree states are evicted between requests;
- GDN modes: host, ``SPYRE_GDN_DEVICE=1`` (card-resident decode states, here a CPU ``DeviceGDNStates``: track
  snapshots and copy-on-write are entry aliases), and that plus ``SPYRE_GDN_PREFILL_DEVICE=1`` (the prefill
  chunk graphs write the track snapshot).

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import tempfile  # noqa: E402
from array import array  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

NEW = 24
CHUNK = 128  # chunked prefill: a 200+-token prompt takes two chunks, the first ends inside the shared prefix


def _prompts():
    g = torch.Generator().manual_seed(3)

    def toks(n):
        return [int(x) for x in torch.randint(3, cpu.VOCAB, (n,), generator=g)]

    sys_a, sys_b = toks(200), toks(150)
    q = [toks(n) for n in (20, 33, 7, 41)]
    return [
        ("a0", sys_a + q[0]),
        ("a1", sys_a + q[1]),  # shares the 200-token prefix (tracked at 128 inside it)
        ("a0r", sys_a + q[0]),  # exact repeat
        ("b0", sys_b + q[2]),
        ("a2", sys_a[:140] + q[3]),  # partial prefix
        ("b1", sys_b + q[0]),
        ("a3", sys_a + q[2]),
    ]


@pytest.fixture(scope="module")
def target():
    root = tempfile.mkdtemp(prefix="gdn-radix-e2e-")
    return cpu.write_target(os.path.join(root, "target"))


def _run(sched, rid, prompt, new=NEW):
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(max_new_tokens=new, temperature=0.0, ignore_eos=True)
    params.normalize(None)
    params.verify(cpu.VOCAB)
    sched.handle_generate_request(TokenizedGenerateReqInput(
        rid=rid, input_text=None, input_ids=array("q", prompt), input_embeds=None, mm_inputs=None,
        token_type_ids=None, sampling_params=params, return_logprob=False, logprob_start_len=-1,
        top_logprobs_num=0, token_ids_logprob=None, stream=False))
    req = [r for r in sched.waiting_queue if r.rid == rid][0]
    for _ in range(10_000):
        plan = sched.get_next_batch_to_run(running_batch=sched.running_batch, last_batch=sched.last_batch)
        sched.running_batch = plan.running_batch
        batch = plan.batch_to_run
        if batch:
            sched.process_batch_result(batch, sched.run_batch(batch))
        sched.last_batch = batch
        if req.finished():
            out, cap = list(req.output_ids), getattr(req, "finished_len", None)
            return (out[:cap] if cap is not None else out), int(req.cached_tokens)
    raise RuntimeError(f"{rid} did not finish")


def _serve(target, radix: bool, workload, **kw):
    cpu.load_plugins()
    args = dict(chunked_prefill_size=CHUNK, disable_radix_cache=not radix, max_mamba_cache_size=8,
                mamba_track_interval=128)
    args.update(kw)
    with cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(target, None, **args))
        assert sched.server_args.disable_radix_cache == (not radix)
        out = {rid: _run(sched, rid, prompt) for rid, prompt in workload}
        _assert_no_free_slot_entries(sched)
        return out


def _assert_no_free_slot_entries(sched):
    """Card entries live only on allocated mamba slots: a freed slot's entries are dropped with it."""
    from sglang_spyre_backend import gdn_backend

    backend = gdn_backend._ACTIVE[0]
    if backend is None or backend.dev_states is None:
        return
    free = {int(x) for x in torch.as_tensor(sched.req_to_token_pool.mamba_allocator.free_slots).tolist()}
    stale = sorted({slot for _, slot in backend.dev_states.entries} & free)
    assert not stale, f"card entries on freed mamba slots {stale}"


GDN_MODES = {
    "host": {},
    "device": {"SPYRE_GDN_DEVICE": "1"},
    "device_prefill": {"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_PREFILL_DEVICE": "1"},
}


@pytest.mark.parametrize("gdn", list(GDN_MODES))
def test_radix_on_equals_off(target, gdn, monkeypatch):
    for k, v in GDN_MODES[gdn].items():
        monkeypatch.setenv(k, v)
    workload = _prompts()
    off = _serve(target, False, workload)
    on = _serve(target, True, workload)
    for rid, _ in workload:
        assert on[rid][0] == off[rid][0], f"{gdn} {rid}: radix ON {on[rid][0]} != OFF {off[rid][0]}"
        assert off[rid][1] == 0
    hits = {rid: on[rid][1] for rid, _ in workload}
    # page 64 / track grid 128: a1 restores the state tracked at 128 tokens of a0's prefix (or deeper)
    assert hits["a1"] >= 128 and hits["a0r"] >= 128 and hits["b1"] >= 128, hits
    assert sum(hits.values()) > 0


@pytest.mark.parametrize("gdn", ["host", "device"])
def test_radix_multiturn_decode_tracks(target, gdn, monkeypatch):
    """Turn 2's prompt = turn 1's prompt + answer + a new question: its hit reaches past the prompt, into the
    tokens turn 1 generated, i.e. a state snapshot taken during decode."""
    for k, v in GDN_MODES[gdn].items():
        monkeypatch.setenv(k, v)
    g = torch.Generator().manual_seed(9)
    p1 = [int(x) for x in torch.randint(3, cpu.VOCAB, (100,), generator=g)]
    q2 = [int(x) for x in torch.randint(3, cpu.VOCAB, (9,), generator=g)]
    new = 180  # turn 1 ends at 280 tokens: a decode-time track boundary at 256 (interval 128)

    def serve(radix):
        cpu.load_plugins()
        with cpu.host_spyre_kernels(), torch.no_grad():
            sched = cpu.build_scheduler(cpu.server_args(
                target, None, chunked_prefill_size=CHUNK, disable_radix_cache=not radix, max_mamba_cache_size=8,
                mamba_track_interval=128))
            out1, _ = _run(sched, "t1", p1, new)
            out2, hit2 = _run(sched, "t2", p1 + out1 + q2, 16)
            return out1, out2, hit2

    off, on = serve(False), serve(True)
    assert on[0] == off[0] and on[1] == off[1]
    assert on[2] >= 256, f"turn 2 hit {on[2]} tokens: the decode-time snapshot at 256 was not reused"


def _vfio_fds():
    out = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if t.startswith("/dev/vfio"):
            out.append(t)
    return out


@pytest.mark.parametrize("gdn", ["host", "device"])
def test_decode_track_never_pins_or_starts_the_runtime(target, gdn, monkeypatch):
    """Regression: SGLang's ``prepare_for_decode`` stages the decode track mask with ``pin_memory()``, which under
    torch_spyre starts the runtime on card 0 whatever the process's card. A radix decode that crosses a track
    boundary must neither pin a tensor nor start the runtime, and must leave no /dev/vfio fd open."""
    for k, v in GDN_MODES[gdn].items():
        monkeypatch.setenv(k, v)
    calls, tracks = [], []

    def no_pin(t, *a, **k):  # never the real pin_memory: it would open a card
        calls.append("pin_memory")
        return t

    def no_runtime(*a, **k):
        calls.append("start_runtime")
        raise RuntimeError("card-free test started the Spyre runtime")

    monkeypatch.setattr(torch.Tensor, "pin_memory", no_pin)
    try:
        import torch_spyre._C as spyre_c

        monkeypatch.setattr(spyre_c, "start_runtime", no_runtime)
    except ImportError:
        pass
    from sglang_spyre_backend import gdn_backend

    build = gdn_backend.SpyreGDNAttnBackend._build_track

    def spy(self, forward_batch, step):
        out = build(self, forward_batch, step)
        if out and step.mode == "decode":
            tracks.append(out)
        return out

    monkeypatch.setattr(gdn_backend.SpyreGDNAttnBackend, "_build_track", spy)
    assert not _vfio_fds()
    g = torch.Generator().manual_seed(13)
    p1 = [int(x) for x in torch.randint(3, cpu.VOCAB, (100,), generator=g)]
    cpu.load_plugins()
    with cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(
            target, None, chunked_prefill_size=CHUNK, disable_radix_cache=False, max_mamba_cache_size=8,
            mamba_track_interval=128))
        _run(sched, "p", p1, 40)  # decode crosses seq_len 128: a decode-time track
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    assert ScheduleBatch.prepare_for_decode._spyre_unpinned
    assert tracks, "no decode-time track ran: the check did not reach the pinned staging"
    assert calls == [], calls
    assert not _vfio_fds(), _vfio_fds()


# --------------------------------------------------------------------------- unit pieces of the track


def test_chunked_state_at_is_the_prefix_state():
    """``gdn_chunked_prefill(state_at=[L])``: outputs bit-identical to the untracked call; the snapshot equals the
    final state of running only the first L tokens (the radix-OFF value a later hit would have computed)."""
    from sglang_spyre_backend import qwen3_5_gdn as gdn

    g = torch.Generator().manual_seed(1)
    B, T, H, K, V = 1, 200, 4, 16, 8
    q = torch.nn.functional.normalize(torch.randn(B, T, H, K, generator=g), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, T, H, K, generator=g), dim=-1)
    v = torch.randn(B, T, H, V, generator=g)
    gg = -torch.rand(B, T, H, generator=g)
    beta = torch.rand(B, T, H, generator=g)
    s0 = torch.randn(B, H, V, K, generator=g) * 0.1
    out, fin = gdn.gdn_chunked_prefill(q, k, v, gg, beta, s0)
    out2, fin2, snaps = gdn.gdn_chunked_prefill(q, k, v, gg, beta, s0, state_at=[128, 200])
    assert torch.equal(out, out2) and torch.equal(fin, fin2) and torch.equal(snaps[200], fin)
    _, pre = gdn.gdn_chunked_prefill(q[:, :128], k[:, :128], v[:, :128], gg[:, :128], beta[:, :128], s0)
    torch.testing.assert_close(snaps[128], pre, rtol=1e-6, atol=1e-7)
    _, ref = gdn.gdn_recurrence(q[:, :128], k[:, :128], v[:, :128], gg[:, :128], beta[:, :128], s0)
    torch.testing.assert_close(snaps[128], ref, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        gdn.gdn_chunked_prefill(q, k, v, gg, beta, s0, state_at=[100])


def test_device_commit_tracks_an_ancestor_and_cow_aliases():
    """DeviceGDNStates: the verify commit with a track step puts that node's entry in the track slot (the same
    tuple, no copy); alias() is the copy-on-write; a missing source reports False."""
    from sglang_spyre_backend import gdn_device

    ds = gdn_device.DeviceGDNStates("cpu")
    nodes = [tuple(torch.full((1, 2), float(10 * r + j)) for j in range(3)) for r in range(4)]
    ds.pending = {0: (5, list(nodes)), 2: (5, list(nodes))}
    ds.commit(5, 3, track_slot=9, track_step=1)
    for layer in (0, 2):
        assert ds.entries[(layer, 5)] is nodes[3] and ds.entries[(layer, 9)] is nodes[1]
    assert ds.alias(0, 9, 11) and ds.entries[(0, 11)] is nodes[1]
    assert not ds.alias(1, 9, 12) and (1, 12) not in ds.entries

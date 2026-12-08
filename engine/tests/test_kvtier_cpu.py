"""CPU checks of k31_engine/kvtier.py's start-up pieces and development switches (no GPU; in the kimi-k31 image:
engine/tests/test_kvtier_sim.sh runs the scheduler side, this file the rest).
  memory   check_memory: fits / refused with the largest KV_HOST_GB that fits (host, container limit, both, nothing
           fits); cgroup_room from memory.max / memory.current / memory.stat (shared memory stays counted)
  sizing   the automatic size over a grid of hosts (memory available after the model loaded, the container's room,
           the size k31.sh offered): the most that fits, shrunk, or off under 20 GiB; the worker's wrapper sets the
           block count before the pool is allocated (the count vLLM hands the scheduler) and pins one block when off
  config   vLLM's refusal of a KV connector beside expandable_segments:True, as the server meets it: the offloading
           flags through EngineArgs; refused without the exemption, accepted with it; the exemption leaves other
           connectors' refusal and other errors alone
  alloc    the KV allocation context turns expandable_segments off inside and restores the setting after
  layout   the digest's per-part layout from a KV cache config shaped like the server's (block-outermost, two groups
           overlaying one buffer: 24 MLA + 24 index + 5 drafter pages; 69 KDA states)
  digest   equal bytes give equal digests; one changed byte, two swapped words, a changed byte in each part change
           them; deterministic over repeated runs
   python3 -I test_kvtier_cpu.py [sections]
"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("VLLM_USE_SIMPLE_KV_OFFLOAD", "1")
from k31_engine import kvtier   # noqa: E402

GIB = 1 << 30
FAIL = []
SECTIONS = sys.argv[1:] or ["memory", "sizing", "config", "alloc", "layout", "digest"]


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def raises(f):
    try:
        f()
    except Exception as e:                      # noqa: BLE001
        return e
    return None


# ---------------------------------------------------------------------------------------------------------- memory
if "memory" in SECTIONS:
    BPB = 613_941_248
    pool = 76 * BPB
    mi = {"MemAvailable": int(67.4 * GIB), "MemTotal": 494 * GIB}
    out = kvtier.check_memory(pool, BPB, "KV_HOST_GB=44", mi=mi, cg=None)
    check("memory: 43.46 GiB fit beside 67.4 GiB available (20 GiB kept)", "67.4 GiB" in out, f"({out})")
    e = raises(lambda: kvtier.check_memory(pool, BPB, "KV_HOST_GB=44", mi={"MemAvailable": 50 * GIB}, cg=None))
    check("memory: refused with 50 GiB available, names KV_HOST_GB=30", isinstance(e, RuntimeError)
          and "KV_HOST_GB=30 or less fits" in str(e) and "50.0 GiB" in str(e) and "KV_HOST_GB=44" in str(e), f"({e})")
    cg = (464 * GIB, 60 * GIB)
    out = kvtier.check_memory(pool, BPB, None, mi=mi, cg=cg)
    check("memory: fits in a container with 60 GiB of room", "container room 60.0 of 464 GiB" in out, f"({out})")
    e = raises(lambda: kvtier.check_memory(pool, BPB, "KV_HOST_GB=44", mi=mi, cg=(420 * GIB, 40 * GIB)))
    check("memory: refused by the container limit, names MEM_LIMIT and KV_HOST_GB=36", isinstance(e, RuntimeError)
          and "MEM_LIMIT" in str(e) and "KV_HOST_GB=36 or less fits" in str(e), f"({e})")
    e = raises(lambda: kvtier.check_memory(pool, BPB, "KV_HOST_GB=44", mi={"MemAvailable": 20 * GIB}, cg=None))
    check("memory: nothing fits: start with KV_HOST_GB=0", isinstance(e, RuntimeError)
          and "KV_HOST_GB=0" in str(e) and "no room" in str(e), f"({e})")
    d = tempfile.mkdtemp()
    open(os.path.join(d, "memory.max"), "w").write("450971566080\n")
    open(os.path.join(d, "memory.current"), "w").write("449359708160\n")
    open(os.path.join(d, "memory.stat"), "w").write("anon 7751663616\nfile 441158402048\nshmem 387539468288\n"
                                                     "kernel 226099200\n")
    lim, room = kvtier.cgroup_room(d)
    want = 450971566080 - (449359708160 - (441158402048 - 387539468288))
    check("memory: cgroup room = limit - (usage - page cache of files); shared memory stays", lim == 450971566080
          and room == want, f"(room {room / GIB:.1f} GiB, want {want / GIB:.1f})")
    open(os.path.join(d, "memory.max"), "w").write("max\n")
    check("memory: no cgroup limit -> None", kvtier.cgroup_room(d) is None)
    m = kvtier.meminfo()
    check("memory: /proc/meminfo read in bytes", m.get("MemTotal", 0) > GIB and m.get("MemAvailable", 0) > 0)

# ---------------------------------------------------------------------------------------------------------- sizing
if "sizing" in SECTIONS:
    BPB = 614_135_808                                    # the server's block (16,384 tokens)
    cap = (44 << 30) // BPB                              # 76: what --kv-offloading-size 44 gives
    G = lambda x: int(x * GIB)                           # noqa: E731
    grid = [  # (name, MemAvailable, container (limit, room) or None, cap, blocks wanted)
        ("a measured boot (74.3 available, 96.0 room under 464)", 74.3, (G(464), G(96.0)), cap, cap),
        ("other work holds 20 GiB more (54.3 available)", 54.3, (G(464), G(76.0)), cap, int(G(34.3) // BPB)),
        ("38 GiB available: 18 left, under 20", 38.0, (G(464), G(60.0)), cap, 1),
        ("the container is the limit (30 GiB of room)", 100.0, (G(450), G(30.0)), cap, int(G(26.0) // BPB)),
        ("no container limit, 70 available", 70.0, None, cap, cap),
        ("nortx-like: 34 offered, 52 available, 98 room", 52.0, (G(494), G(98.0)), (34 << 30) // BPB, int(G(32.0) // BPB)),
        ("10 GiB available", 10.0, None, cap, 1),
        ("exactly 20 GiB left (34 blocks = 19.45 GiB: under 20)", 40.0, None, cap, 1),
        ("21 GiB left", 41.0, None, cap, int(G(21.0) // BPB)),
    ]
    for name, av, cg, c, want in grid:
        n, why = kvtier.auto_blocks(c, BPB, mi={"MemAvailable": G(av)}, cg=cg)
        ok = n == want and ((n == 1) == why.startswith("the KV store in host memory is off"))
        check(f"sizing: {name}: {want} block(s)", ok, f"(got {n}: {why[:110]})")
    # the worker's wrapper on a stand-in module: it sets the count before the pool is allocated
    seen = {}

    class W:
        def __init__(self):
            self.num_cpu_blocks = cap
            self.kv_cache_config = None
            self.gpu_kv_caches = None
            self.device = None

        def _init_cpu_mode(self, caches, bpb, device):
            seen["blocks_at_alloc"] = self.num_cpu_blocks

        def wait_for_save(self):
            pass

        def start_load_kv(self):
            pass

        def get_finished(self, ids):
            return None, None
    mod = types.SimpleNamespace(SimpleCPUOffloadWorker=W)
    kvtier.patch_worker(mod)
    saved = (kvtier.AUTO, kvtier.meminfo, kvtier.cgroup_room, kvtier._LOG)
    lines = []
    try:
        kvtier.AUTO, kvtier._LOG = True, lines.append
        for av, room, want in ((74.3, 96.0, cap), (54.3, 76.0, int(G(34.3) // BPB)), (30.0, 60.0, 1)):
            kvtier.meminfo = lambda av=av: {"MemAvailable": G(av)}
            kvtier.cgroup_room = lambda room=room: (G(464), G(room))
            w = W()
            w._init_cpu_mode({}, BPB, None)
            check(f"sizing: the worker allocates {want} block(s) with {av} GiB available and reports the same count",
                  seen.get("blocks_at_alloc") == want and w.num_cpu_blocks == want, f"({seen.get('blocks_at_alloc')}, "
                  f"{w.num_cpu_blocks}; {[x[:90] for x in lines if 'KV store' in x][-1:]})")
        kvtier.AUTO = False
        kvtier.meminfo = lambda: {"MemAvailable": G(30.0)}
        kvtier.cgroup_room = lambda: (G(464), G(60.0))
        e = raises(lambda: W()._init_cpu_mode({}, BPB, None))
        check("sizing: an explicit size that does not fit still stops the start", isinstance(e, RuntimeError), f"({e})")
    finally:
        kvtier.AUTO, kvtier.meminfo, kvtier.cgroup_room, kvtier._LOG = saved

# ---------------------------------------------------------------------------------------------------------- config
if "config" in SECTIONS:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import importlib
    import vllm.config.vllm as vcm
    from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, ModelConfig, SchedulerConfig, VllmConfig
    tiny = tempfile.mkdtemp()
    open(os.path.join(tiny, "config.json"), "w").write(
        '{"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2", "n_ctx": 4096, "n_positions": 4096, '
        '"n_embd": 64, "n_head": 2, "n_layer": 2, "vocab_size": 50257}')

    def make(connector="SimpleCPUOffloadConnector", sleep=False, offload_gib=None):
        mc = ModelConfig(model=tiny, dtype="float16", skip_tokenizer_init=True, max_model_len=4096,
                         enable_sleep_mode=sleep)
        cc = CacheConfig(block_size=16, enable_prefix_caching=True)
        kt = None
        if offload_gib is not None:
            cc.kv_offloading_size = offload_gib
            cc.kv_offloading_backend = "native"
        elif connector:
            kt = KVTransferConfig(kv_connector=connector, kv_role="kv_both")
        return VllmConfig(model_config=mc, cache_config=cc, kv_transfer_config=kt,
                          scheduler_config=SchedulerConfig(max_model_len=4096, is_encoder_decoder=False),
                          device_config=DeviceConfig(device="cpu"))
    e = raises(lambda: make(offload_gib=44))
    check("config: without the exemption, --kv-offloading-size 44 --kv-offloading-backend native beside "
          "expandable_segments:True is refused", isinstance(e, ValueError) and "expandable_segments" in str(e),
          f"({type(e).__name__}: {str(e)[:120]})")
    kvtier.patch_config(vcm)
    vc = None
    e = raises(lambda: globals().__setitem__("vc", make(offload_gib=44)))
    vc = globals().get("vc")
    ok = e is None and vc is not None and vc.kv_transfer_config.kv_connector == "SimpleCPUOffloadConnector"
    check("config: with it the same flags start, as SimpleCPUOffloadConnector with 44 GiB", ok and
          vc.kv_transfer_config.kv_connector_extra_config.get("cpu_bytes_to_use") == 44 * GIB,
          f"({e or vc.kv_transfer_config.kv_connector_extra_config})")
    e = raises(lambda: make(connector="OffloadingConnector"))
    check("config: another connector beside expandable_segments:True is still refused",
          isinstance(e, ValueError) and "expandable_segments" in str(e), f"({type(e).__name__})")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ""
    e = raises(lambda: make(offload_gib=44))
    check("config: without expandable_segments the flags start as before", e is None, f"({e})")
    try:
        from vllm.engine.arg_utils import EngineArgs
        from vllm.utils.argparse_utils import FlexibleArgumentParser
        p = EngineArgs.add_cli_args(FlexibleArgumentParser())
        ns = p.parse_args(["--model", tiny, "--kv-offloading-size", "44", "--kv-offloading-backend", "native"])
        ea = EngineArgs.from_cli_args(ns)
        check("config: k31.sh's flags parse (kv_offloading_size 44, backend native)",
              ea.kv_offloading_size == 44 and ea.kv_offloading_backend == "native",
              f"({ea.kv_offloading_size}, {ea.kv_offloading_backend})")
    except RuntimeError as ex:                   # vLLM's argument parser wants a device: checked at the GPU boot
        print(f"INFO config: k31.sh's flags not parsed here ({str(ex)[:60]}...): the GPU boot parses them")

# ---------------------------------------------------------------------------------------------------------- alloc
if "alloc" in SECTIONS:
    import vllm.device_allocator.alloc_conf as ac
    calls = []
    live = {"conf": "expandable_segments:True,max_split_size_mb:512"}
    saved = (ac.current_alloc_conf, ac.set_alloc_conf, ac.expandable_segments_enabled)
    ac.current_alloc_conf = lambda: live["conf"]
    ac.set_alloc_conf = lambda c: (calls.append(c), live.__setitem__("conf", c))
    ac.expandable_segments_enabled = lambda: ac.conf_flag_enabled(live["conf"], "expandable_segments")
    inside = []
    try:
        mod = types.SimpleNamespace(SimpleCPUOffloadConnector=type("C", (), {}))
        kvtier.patch_connector(mod)
        with mod.SimpleCPUOffloadConnector().get_mem_pool_context():
            inside.append(live["conf"])
    finally:
        ac.current_alloc_conf, ac.set_alloc_conf, ac.expandable_segments_enabled = saved
    check("alloc: the KV allocation runs with expandable_segments off, every other field kept",
          inside == ["expandable_segments:False,max_split_size_mb:512"], f"({inside})")
    check("alloc: the setting is restored after it", live["conf"] == "expandable_segments:True,max_split_size_mb:512"
          and len(calls) == 2, f"({calls})")

# ---------------------------------------------------------------------------------------------------------- layout
if "layout" in SECTIONS or "digest" in SECTIONS:
    import torch
    from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor,
                                            MambaSpec, MLAAttentionSpec, SparseCacheRole,
                                            UniformTypeKVCacheSpecs)

    def kimi_like(scale=1, nb=27):
        """Kimi's block at `1 / scale` of its size: per 16,384 tokens (/ scale) 24 x (576 + 132) + 5 x 4,096 bytes
        per token; 69 KDA states (BF16 convolution + FP32 recurrent)."""
        T = 16384 // scale
        mla, idx, drf = 576 * T, 132 * T, 4096 * T
        bpb = 24 * (mla + idx) + 5 * drf
        conv_shape, rec_shape = (36864 // scale, 7), (96 // scale, 128, 128 // max(1, scale))
        conv_b = conv_shape[0] * conv_shape[1] * 2
        rec_b = rec_shape[0] * rec_shape[1] * rec_shape[2] * 4
        st = conv_b + rec_b
        assert 69 * st <= bpb
        names_mla = [f"model.layers.{i}.self_attn.attn" for i in range(24)]
        names_idx = [f"model.layers.{i}.self_attn.dsa_indexer.k_cache" for i in range(24)]
        names_drf = [f"drafter.layers.{i}.self_attn.attn" for i in range(5)]
        names_kda = [f"model.layers.{i}.self_attn.kda" for i in range(69)]
        specs = {}
        for n in names_mla:
            specs[n] = MLAAttentionSpec(block_size=T, num_kv_heads=1, head_size=576, dtype=torch.uint8)
        for n in names_idx:
            specs[n] = MLAAttentionSpec(block_size=T, num_kv_heads=1, head_size=132, dtype=torch.uint8,
                                        cache_role=SparseCacheRole.INDEXER)
        for n in names_drf:
            specs[n] = FullAttentionSpec(block_size=T, num_kv_heads=16, head_size=64, dtype=torch.bfloat16)
        kda = MambaSpec(block_size=T, shapes=(conv_shape, rec_shape), dtypes=(torch.bfloat16, torch.float32),
                        mamba_cache_mode="align", num_speculative_blocks=4)
        tensors = [KVCacheTensor(size=nb * bpb, layers=names_mla, layer_stride=mla, block_stride=bpb, offset=0),
                   KVCacheTensor(size=nb * bpb, layers=names_idx, layer_stride=idx, block_stride=bpb, offset=24 * mla),
                   KVCacheTensor(size=nb * bpb, layers=names_drf, layer_stride=drf, block_stride=bpb,
                                 offset=24 * (mla + idx)),
                   KVCacheTensor(size=nb * bpb, layers=names_kda, layer_stride=st, block_stride=bpb, offset=0)]
        groups = [KVCacheGroupSpec(names_mla + names_idx + names_drf,
                                   UniformTypeKVCacheSpecs(block_size=T, kv_cache_specs={
                                       n: specs[n] for n in names_mla + names_idx + names_drf})),
                  KVCacheGroupSpec(names_kda, kda)]
        cfg = KVCacheConfig(num_blocks=nb, kv_cache_tensors=tensors, kv_cache_groups=groups)
        return cfg, bpb, (mla, idx, drf, conv_b, rec_b)

if "layout" in SECTIONS:
    cfg, bpb, (mla, idx, drf, conv_b, rec_b) = kimi_like()
    region = types.SimpleNamespace(shape=(27, bpb), element_size=lambda: 1)
    kinds = kvtier.layout(cfg, {"model.layers.0.self_attn.attn": region})
    got = {k: (len(v), sorted({x[2] for x in v})) for k, v in (kinds or {}).items()}
    want = {"mla": (24, [mla]), "index": (24, [idx]), "draft": (5, [drf]), "conv": (69, [conv_b]), "rec": (69, [rec_b])}
    check("layout: the server's block (613,941,248 bytes) splits into MLA / index / drafter pages and KDA states",
          bpb == 613_941_248 and got == want, f"({got})")
    a = sorted((o, o + n) for _, o, n in kinds["mla"] + kinds["index"] + kinds["draft"]) if kinds else []
    tiles = all(a[i][1] == a[i + 1][0] for i in range(len(a) - 1)) and a and a[0][0] == 0 and a[-1][1] == bpb
    check("layout: the attention pages tile the whole block", bool(tiles))
    bad = KVCacheConfig(num_blocks=27, kv_cache_tensors=[KVCacheTensor(size=1, layers=["x"], layer_stride=bpb,
                                                                      block_stride=bpb)],
                        kv_cache_groups=[])
    check("layout: a placement it does not know gives None (whole-block digests only)",
          kvtier.layout(bad, {"x": region}) is None)

# ---------------------------------------------------------------------------------------------------------- digest
if "digest" in SECTIONS:
    cfg, bpb, (mla, idx, drf, conv_b, rec_b) = kimi_like(scale=64, nb=4)
    torch.manual_seed(5)
    raw = torch.randint(-128, 128, (4 * bpb,), dtype=torch.int8)
    reg = raw.view(4, bpb)
    worker = types.SimpleNamespace(gpu_kv_caches={"r": reg}, kv_cache_config=cfg, device=torch.device("cpu"))
    D = kvtier._Digest
    D.kinds = kvtier.layout(cfg, {"r": reg})

    def dig(b):
        d = D.block(worker, b)
        return {k: tuple(int(x) for x in v) for k, v in d.items()}
    check("digest: the scaled layout has all five parts", D.kinds is not None and sorted(D.kinds) ==
          ["conv", "draft", "index", "mla", "rec"], f"({sorted(D.kinds or {})})")
    reg[2].copy_(reg[1])
    d1, d2 = dig(1), dig(2)
    check("digest: equal bytes, equal digests (every part)", d1 == d2)
    check("digest: deterministic", dig(1) == d1)
    reg[2, bpb // 2] += 1
    d2 = dig(2)
    check("digest: one changed byte changes the whole-block digest", d2["all"] != d1["all"])
    reg[2].copy_(reg[1])
    w = reg[2].view(torch.int32)
    i, j = 1000, 1000 + 1024 * 3 + 7
    if int(w[i]) == int(w[j]):
        w[j] += 1
    w[i], w[j] = int(reg[1].view(torch.int32)[j]), int(reg[1].view(torch.int32)[i])
    check("digest: two swapped words (other row, other column) change it", dig(2)["all"] != d1["all"])
    for k in ("mla", "index", "draft", "conv", "rec"):
        reg[2].copy_(reg[1])
        _, off, n = D.kinds[k][3 % len(D.kinds[k])]
        reg[2, off + n // 3] += 1
        d2 = dig(2)
        check(f"digest: a byte changed in a {k} page changes '{k}' and 'all'", d2[k] != d1[k] and d2["all"] != d1["all"])
    lines = []
    old = kvtier._LOG
    kvtier._LOG = lines.append
    try:
        reg[2].copy_(reg[1])
        D.log(worker, "store", 7, [1, 2], [10, 11])
    finally:
        kvtier._LOG = old
    check("digest: one line per block, equal blocks print equal digests",
          len(lines) == 2 and lines[0].split(" ", 5)[5] == lines[1].split(" ", 5)[5]
          and lines[0].startswith("DIGEST store ev=7 gpu=1 cpu=10 all="), f"({[x[:90] for x in lines]})")

print(("KVTIER CPU: ALL PASS" if not FAIL else f"KVTIER CPU: FAILED {FAIL}"), flush=True)
sys.exit(1 if FAIL else 0)

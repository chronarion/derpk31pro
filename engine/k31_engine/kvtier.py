"""K31_KV_HOST=1 (k31.sh; on by default since 1.6, KV_HOST_GB=0 turns it off): a second level of the prefix cache in host
memory.

The GPU's KV cache holds 27 blocks of 16,384 tokens (KV_BYTES 16 GiB): about two idle 128K conversations beside a
running request. A conversation that falls out of it is read again from its first token when it comes back (~18 s at
64K, ~65 s at 240K). With the store on, every block that fills (and each prompt's tail block and KDA state) is also
copied into pinned host memory, and a returning conversation that GPU memory lost is copied back (~0.1 s) instead of
read again. The store is vLLM's own SimpleCPUOffloadConnector (--kv-offloading-size N --kv-offloading-backend native,
VLLM_USE_SIMPLE_KV_OFFLOAD=1) in its eager mode; this module adds what serving Kimi K3.1 with it needs:

start-up
  - vLLM refuses any KV connector beside PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (the profiles set it):
    registered memory could end up on remapped pages. The refusal is lifted for this connector only: its copies go by
    virtual address, and the KV cache it copies is allocated outside the expandable segments (next item), on pages that
    never move.
  - the KV cache allocation runs with expandable_segments off (vllm.device_allocator.alloc_conf.non_expandable_
    allocations); the allocator setting is back on for everything after it.
  - the store's size, decided before it is allocated, after the model has loaded (the moment the engine's own memory
    is known): host memory must keep K31_KV_HOST_RESERVE_GB (20) available beside it, and the container's memory limit
    must hold it with 4 GiB to spare.
    K31_KV_HOST_AUTO=1 (k31.sh when KV_HOST_GB is not set): the largest store up to the size k31.sh passed (44 GiB, or
    less where the container limit could not grow that far) that fits; under K31_KV_HOST_MIN_GB (20 GiB, where it
    would hold little that GPU memory does not) the store is off: one block is allocated (vLLM's connector needs one)
    and the scheduler side neither stores nor loads anything. The worker decides the block count; vLLM hands the same
    count to the scheduler side (EngineCore reads the worker's count before it builds the scheduler).
    An explicit KV_HOST_GB=N that does not fit stops the start with a message that names the largest KV_HOST_GB that
    fits. Either way one line says what the store got: blocks, bytes per block, GiB, the time pinning took.
the store's scheduler side (vllm.v1.simple_kv_offload.manager.SimpleCPUOffloadScheduler)
  1 tail: a prompt whose length is a multiple of 64 stores its tail block. vLLM looks for the tail at n // 64 * 64,
    the attention manager registers it at (n - 1) // 64 * 64, so that block was never copied and the conversation came
    back from the store 1 to 16,383 tokens short.
  2 min store: a request whose prompt is shorter than K31_KV_HOST_MIN_STORE tokens (4,096) stores nothing. Copies
    move whole blocks: a 65-token prompt would take two host blocks (1.14 GiB) for a prefix read again in under a
    second.
  3 min hit: a host hit shorter than K31_KV_HOST_MIN_HIT tokens (1,024) is read again instead of loaded (a 64-token hit
    would load two blocks).
  4 quiet: a turn served from GPU memory whose host copy holds the same tail released its pin with a warning, once
    per such turn; the same release, without the line.
  5 audit (K31_KV_HOST_AUDIT=1): who wrote each block, followed from GPU block to its copies (copy-on-write, store,
    load); a request that takes a cached block or loads a host block written under another variant is counted (and
    logged). The variant is the request's cache salt (requests with different salts never share a block by
    construction: the salt is in the first block's hash); set_variant() refines it.
  6 leftovers first (K31_KV_HOST_DEMOTE=1, the default): when a turn stores its prompt tail, the host copies of the
    same conversation's earlier tails in that 16,384-token block (the previous turns' partial block and KDA state, of
    no use but to regenerate from that exact point) move to the front of the reuse order. They stay usable until the
    space is needed. Plain least-recently-used order evicts an idle conversation before a busy one's leftovers.
development switches (runtime flags: k31_engine/flags.py's control file can turn them on and off while the server runs)
  K31_KV_HOST_DIGEST=1  a line per stored and per loaded block with digests of the whole block and of its parts
                        (MLA pages, index key pages, the drafter's KV, KDA convolution states, KDA recurrent states),
                        computed on the GPU by the same routine before the store and after the load
                        (tools/bench/kvtier_digest.py pairs them). Synchronizes on every store and load: checks only.
  K31_KV_HOST_TRACE=1   the scheduler side's time per connector call and each copy's GPU time, in the 60-s line.
  Evicting GPU memory alone (a conversation then lives in host memory only): vLLM's POST /reset_prefix_cache, a
  development endpoint (VLLM_SERVER_DEV_MODE=1), resets GPU memory only; ?reset_external=true resets both.
"""
import contextlib
import os
import sys
import time

from . import flags

ON = os.environ.get("K31_KV_HOST", "0") == "1"
MIN_STORE = int(os.environ.get("K31_KV_HOST_MIN_STORE", "4096") or 0)
MIN_HIT = int(os.environ.get("K31_KV_HOST_MIN_HIT", "1024") or 0)
RESERVE_GB = float(os.environ.get("K31_KV_HOST_RESERVE_GB", "20") or 0)
AUTO = os.environ.get("K31_KV_HOST_AUTO", "0") == "1"
MIN_GB = float(os.environ.get("K31_KV_HOST_MIN_GB", "20") or 0)
CG_MARGIN = 4 << 30
DEMOTE = os.environ.get("K31_KV_HOST_DEMOTE", "1") != "0"
AUDIT = os.environ.get("K31_KV_HOST_AUDIT", "0") == "1"
LOG_EVERY = float(os.environ.get("K31_KV_HOST_LOG_EVERY", "60") or 60)
GIB = 1 << 30
_LOG = lambda m: sys.stderr.write(f"K31_KV_HOST {m}\n")      # noqa: E731

STATS = {"store_blocks": 0, "load_blocks": 0, "loads": 0, "load_tokens": 0, "store_skipped_short": 0,
         "hit_skipped_short": 0, "tail_fixed": 0, "demoted": 0, "audit_checked": 0, "audit_cross": 0,
         "audit_untagged": 0}
_TRACE: dict = {}                    # connector call -> [calls, seconds, max seconds] (K31_KV_HOST_TRACE)
_COPY_T: dict = {"store": [0, 0, 0.0], "load": [0, 0, 0.0]}   # copies timed: [copies, bytes, GPU seconds]
_LAST = {"t": 0.0, "stats": None}


def _trace_on() -> bool:
    return flags.on("K31_KV_HOST_TRACE")


def _timed(name, f):
    def g(*a, **kw):
        if not _trace_on():
            return f(*a, **kw)
        t = time.perf_counter()
        try:
            return f(*a, **kw)
        finally:
            dt = time.perf_counter() - t
            e = _TRACE.setdefault(name, [0, 0.0, 0.0])
            e[0] += 1
            e[1] += dt
            e[2] = max(e[2], dt)
    g.__wrapped__ = f
    return g


# ---- variants (audit) ---------------------------------------------------------------------------------------------
def _salt_variant(request) -> str:
    return getattr(request, "cache_salt", None) or ""


_VARIANT = [_salt_variant, "cache salt"]


def set_variant(fn, name: str) -> None:
    """The audit's variant of a request: fn(request) -> a hashable tag (default: its cache salt). The tags of a
    block's writer and of a request that reuses the block must be equal."""
    _VARIANT[0], _VARIANT[1] = fn, name


def variant(request):
    return _VARIANT[0](request)


def enable_audit(fn=None, name: str = "") -> None:
    """Turn the audit on (also without K31_KV_HOST_AUDIT=1), with set_variant(fn, name) when fn is given. Call it
    before the scheduler's modules are imported (sitecustomize time)."""
    if _AUDIT[0] is None:
        _AUDIT[0] = Audit()
    if fn is not None:
        set_variant(fn, name)


class Audit:
    """Who wrote each block. GPU block tags: set for every block of a scheduled request's table, carried by the step's
    copy-on-write copies; host block tags: the GPU block's tag when a store is issued; a load gives the GPU blocks the
    loading request's tag after checking the host blocks'. A request's first step checks the cached blocks it took
    (the attention blocks below its computed tokens and the KDA state at that position)."""

    def __init__(self):
        self.gpu: dict = {}
        self.cpu: dict = {}
        self.null = {0}

    def _check(self, request, tags, what) -> int:
        v = variant(request)
        bad = [t for t in tags if t is not None and t != v]
        STATS["audit_checked"] += len(tags)
        STATS["audit_untagged"] += sum(1 for t in tags if t is None)
        if bad:
            STATS["audit_cross"] += len(bad)
            _LOG(f"AUDIT cross: request {request.request_id} ({_VARIANT[1]} {v!r}) {what} {len(bad)} block(s) written "
                 f"under {sorted(set(map(repr, bad)))}")
        return len(bad)

    def copied(self, src: int, dst: int) -> None:
        self.gpu[dst] = self.gpu.get(src)

    def stored(self, gpu_ids, cpu_ids) -> None:
        for g, c in zip(gpu_ids, cpu_ids):
            self.cpu[c] = self.gpu.get(g)

    def loading(self, request, gpu_ids, cpu_ids) -> int:
        bad = self._check(request, [self.cpu.get(c) for c in cpu_ids], "loads")
        v = variant(request)
        for g in gpu_ids:
            self.gpu[g] = v
        return bad

    def adopted(self, request, block_ids) -> int:
        return self._check(request, [self.gpu.get(b) for b in block_ids if b not in self.null], "takes cached")

    def wrote(self, request, block_ids) -> None:
        v = variant(request)
        for b in block_ids:
            if b not in self.null:
                self.gpu[b] = v


_AUDIT: list = [None]


# ---- start-up: the exemption and the allocation context ---------------------------------------------------------------
def patch_config(module) -> None:
    """vllm.config.vllm: VllmConfig._verify_kv_transfer_compat lets SimpleCPUOffloadConnector start beside
    expandable_segments:True (only that connector, only that refusal)"""
    cls = module.VllmConfig
    check = cls._verify_kv_transfer_compat
    if getattr(check, "_k31_kv", False):
        return

    def _verify_kv_transfer_compat(self):
        try:
            return check(self)
        except ValueError as e:
            kt = getattr(self, "kv_transfer_config", None)
            if kt is not None and kt.kv_connector == "SimpleCPUOffloadConnector" and "expandable_segments" in str(e):
                return None
            raise
    _verify_kv_transfer_compat._k31_kv = True
    cls._verify_kv_transfer_compat = _verify_kv_transfer_compat


@contextlib.contextmanager
def _kv_allocation():
    from vllm.device_allocator.alloc_conf import expandable_segments_enabled, non_expandable_allocations
    with non_expandable_allocations():
        _LOG(f"the KV cache is allocated with PyTorch's expandable segments off (live setting: "
             f"{expandable_segments_enabled()})")
        yield


def patch_connector(module) -> None:
    """vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector: the KV cache allocation context"""
    cls = module.SimpleCPUOffloadConnector
    if cls.__dict__.get("_k31_kv"):
        return
    cls.get_mem_pool_context = lambda self: _kv_allocation()
    cls._k31_kv = True


# ---- start-up: the memory check (worker) ---------------------------------------------------------------------------
def meminfo(path="/proc/meminfo") -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            k, _, v = line.partition(":")
            parts = v.split()
            if parts:
                out[k.strip()] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1] == "kB" else 1)
    return out


def cgroup_room(root="/sys/fs/cgroup"):
    """(limit, room) in bytes for this container's cgroup (v2), or None without a limit. room = limit - what the
    cgroup holds that reclaim cannot give back: its usage minus the page cache of files (memory.stat "file" counts
    shared memory too, the expert bank's among it, which stays)."""
    try:
        lim = open(os.path.join(root, "memory.max")).read().strip()
        if lim == "max":
            return None
        cur = int(open(os.path.join(root, "memory.current")).read())
        stat = {k: int(v) for k, v in (line.split() for line in open(os.path.join(root, "memory.stat")) if line.strip())}
        return int(lim), int(lim) - (cur - max(0, stat.get("file", 0) - stat.get("shmem", 0)))
    except (OSError, ValueError):
        return None


def check_memory(pool_bytes: int, bpb: int, setting=None, mi=None, cg="read") -> str:
    """Raises RuntimeError (a plain message naming the largest KV_HOST_GB that fits) unless the store fits; returns
    the numbers for the start-up line. mi: /proc/meminfo's numbers (read when None); cg: (limit, room) of the
    container, None for no limit, "read" to read them."""
    mi = meminfo() if mi is None else mi
    avail = mi.get("MemAvailable", 0)
    reserve = int(RESERVE_GB * GIB)
    cg = cgroup_room() if cg == "read" else cg
    fits = avail - reserve
    why = []
    if pool_bytes > fits:
        why.append(f"this host has {avail / GIB:.1f} GiB of memory available and keeps {RESERVE_GB:g} GiB free "
                   f"(K31_KV_HOST_RESERVE_GB)")
    if cg is not None:
        lim, room = cg
        margin = 4 * GIB
        fits = min(fits, room - margin)
        if pool_bytes > room - margin:
            why.append(f"the engine container's memory limit ({lim / GIB:.0f} GiB, MEM_LIMIT) has {room / GIB:.1f} GiB "
                       f"left and keeps 4 GiB of it free")
    if why:
        n = int(max(fits, 0) // GIB)
        need = setting if setting is not None else f"{pool_bytes / GIB:.1f} GiB"
        hint = (f"KV_HOST_GB={n} or less fits" if n * GIB >= bpb else
                "there is no room for even one block: start with KV_HOST_GB=0 (the store off)")
        raise RuntimeError(f"K31_KV_HOST: the KV store in host memory ({need}: {pool_bytes / GIB:.2f} GiB) does not "
                           f"fit: {'; '.join(why)}. {hint[0].upper() + hint[1:]}"
                           + ("" if n * GIB < bpb else " (KV_HOST_GB=0 turns the store off)") + ".")
    return f"host memory available {avail / GIB:.1f} GiB" + (
        f", container room {cg[1] / GIB:.1f} of {cg[0] / GIB:.0f} GiB" if cg is not None else "")


def auto_blocks(cap_blocks: int, bpb: int, mi=None, cg="read"):
    """(blocks, why) for the automatic size: the most blocks, up to cap_blocks, that leave RESERVE_GB of MemAvailable
    and CG_MARGIN of the container's room; (1, why) when that is under MIN_GB (the store off)."""
    mi = meminfo() if mi is None else mi
    cg = cgroup_room() if cg == "read" else cg
    avail = mi.get("MemAvailable", 0)
    fit = avail - int(RESERVE_GB * GIB)
    why = f"{avail / GIB:.1f} GiB of host memory available, {RESERVE_GB:g} GiB kept free"
    if cg is not None:
        fit = min(fit, cg[1] - CG_MARGIN)
        why += f"; {cg[1] / GIB:.1f} GiB of room under the engine's memory limit, 4 GiB kept free"
    n = int(max(0, min(cap_blocks, fit // bpb)))
    if n * bpb < MIN_GB * GIB:
        return 1, (f"the KV store in host memory is off: after the model loaded, this host had {why}, which leaves "
                   f"{max(fit, 0) / GIB:.1f} GiB, under the {MIN_GB:g} GiB a useful store needs. KV_HOST_GB=N in "
                   f"config.env sets a size (the start stops if it does not fit); KV_HOST_GB=0 turns this check off.")
    return n, f"sized automatically, {'the most k31.sh offered' if n == cap_blocks else 'the most that fits'}: {why}"


def patch_worker(module) -> None:
    """vllm.v1.simple_kv_offload.worker: the memory check and the start-up line; the digest switch"""
    cls = module.SimpleCPUOffloadWorker
    if cls.__dict__.get("_k31_kv"):
        return
    orig_init = cls._init_cpu_mode

    def _init_cpu_mode(self, unique_gpu_caches, total_bytes_per_block, device):
        gb = os.environ.get("KV_HOST_GB") or os.environ.get("K31_KV_HOST_GB")
        if AUTO:                              # the size from the memory the loaded engine left (vLLM reads it back)
            self.num_cpu_blocks, why = auto_blocks(self.num_cpu_blocks, total_bytes_per_block)
            before = None
        else:
            why = None
            before = check_memory(self.num_cpu_blocks * total_bytes_per_block, total_bytes_per_block,
                                  setting=f"KV_HOST_GB={gb}" if gb else None)
        pool = self.num_cpu_blocks * total_bytes_per_block
        t = time.perf_counter()
        out = orig_init(self, unique_gpu_caches, total_bytes_per_block, device)
        dt = time.perf_counter() - t
        after = meminfo().get("MemAvailable", 0) / GIB
        if why is not None and self.num_cpu_blocks <= 1:
            _LOG(why)
        else:
            _LOG(f"KV store in host memory: {self.num_cpu_blocks} blocks x {total_bytes_per_block:,} bytes = "
                 f"{pool / GIB:.2f} GiB" + (f" ({why})" if why else f" (KV_HOST_GB={gb}; {before})" if gb else
                                            f" ({before})")
                 + f"; {len(unique_gpu_caches)} region(s), allocated and pinned in {dt:.1f} s, {after:.1f} GiB "
                 f"available after." + (" KV_HOST_GB=N in config.env sets a size, KV_HOST_GB=0 turns the store off."
                                        if why else ""))
        _Digest.init(self)
        return out

    cls._init_cpu_mode = _init_cpu_mode

    orig_save = cls.wait_for_save

    def wait_for_save(self):
        md = self._connector_metadata
        if md is not None and md.store_gpu_blocks and flags.on("K31_KV_HOST_DIGEST"):
            _Digest.log(self, "store", md.store_event, md.store_gpu_blocks, md.store_cpu_blocks)
        return orig_save(self)
    cls.wait_for_save = wait_for_save

    orig_load = cls.start_load_kv

    def start_load_kv(self):
        md = self._connector_metadata
        if md is not None and md.load_cpu_blocks and flags.on("K31_KV_HOST_DIGEST"):
            _Digest.pending[md.load_event] = (list(md.load_cpu_blocks), list(md.load_gpu_blocks))
        return orig_load(self)
    cls.start_load_kv = start_load_kv

    orig_fin = cls.get_finished

    def get_finished(self, finished_req_ids):
        out = orig_fin(self, finished_req_ids)
        if _Digest.pending:
            for ev in [e for e in _Digest.pending if e <= self._load_hwm]:
                cpu, gpu = _Digest.pending.pop(ev)
                _Digest.log(self, "load", ev, gpu, cpu)
        if _COPY_PENDING:
            _copy_poll()
        return out
    cls.get_finished = get_finished
    cls._k31_kv = True


# ---- digests (development) -----------------------------------------------------------------------------------------
def _kind_of(name, spec) -> str:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    if isinstance(spec, MLAAttentionSpec):
        role = str(getattr(spec, "cache_role", "") or "")
        return "index" if ("INDEXER" in role.upper() or "indexer" in name) else "mla"
    return "draft"


def layout(kv_cache_config, regions: dict) -> dict | None:
    """kind -> list of (region name, byte offset in the block's row, length), from the KV cache config's placement
    (KVCacheTensor: layer l's page of block b at offset + l * layer_stride + b * block_stride). None when the placement
    is not one the digest understands (the whole-block digest still runs)."""
    from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs
    specs = {}
    for g in kv_cache_config.kv_cache_groups:
        s = g.kv_cache_spec
        for n in g.layer_names:
            specs[n] = s.kv_cache_specs[n] if isinstance(s, UniformTypeKVCacheSpecs) else s
    nb = kv_cache_config.num_blocks
    if len(regions) == 1:
        rname, reg = next(iter(regions.items()))
        row = reg.shape[1] * reg.element_size()
        kinds: dict = {}
        for t in kv_cache_config.kv_cache_tensors:
            if t.layer_stride >= nb * t.block_stride or t.block_stride != row:
                return None
            for i, n in enumerate(t.layers):
                sp = specs.get(n)
                if sp is None:
                    return None
                off = t.offset + i * t.layer_stride
                if isinstance(sp, MambaSpec):
                    o = off
                    for j, (shape, dt) in enumerate(zip(sp.shapes, sp.dtypes)):
                        ln = 1
                        for x in shape:
                            ln *= int(x)
                        ln *= dt.itemsize
                        kinds.setdefault("rec" if j == len(sp.shapes) - 1 else "conv", []).append((rname, o, ln))
                        o += ln
                    if o - off > t.layer_stride or o > row:
                        return None
                else:
                    ln = sp.page_size_bytes
                    if ln > t.layer_stride or off + ln > row:
                        return None
                    kinds.setdefault(_kind_of(n, sp), []).append((rname, off, ln))
        return kinds
    kinds = {}
    for rname, reg in regions.items():                    # layer-outermost: one region per layer (or head group)
        base = rname.rsplit(".", 1)[0] if rname not in specs else rname
        sp = specs.get(rname) or specs.get(base)
        if sp is None:
            return None
        if isinstance(sp, MambaSpec):
            return None
        kinds.setdefault(_kind_of(rname, sp), []).append((rname, 0, reg.shape[1] * reg.element_size()))
    return kinds


class _Digest:
    """(sum, row-weighted sum, column-weighted sum) of a byte range as 32-bit words in int64, computed in 4 MiB
    pieces on the current stream: deterministic, no large temporaries, any differing word changes the sum."""
    kinds = None
    pending: dict = {}
    W = 1024

    @classmethod
    def init(cls, worker) -> None:
        try:
            cls.kinds = layout(worker.kv_cache_config, worker.gpu_kv_caches)
        except Exception as ex:                       # noqa: BLE001
            cls.kinds = None
            _LOG(f"digest: no per-part layout ({type(ex).__name__}: {ex})")
        if cls.kinds:
            parts = ", ".join(f"{k} {len(v)} x {sorted({x[2] for x in v})} B" for k, v in sorted(cls.kinds.items()))
            _LOG(f"digest layout: {parts}")
        else:
            _LOG("digest layout: whole block only")

    @classmethod
    def _range(cls, torch, row, off, ln, acc):
        if off % 4 or ln % 4:
            x = row[off:off + ln].to(torch.int64)
            acc[0] += x.sum()
            acc[1] += (x * torch.arange(off + 1, off + ln + 1, device=row.device, dtype=torch.int64)).sum()
            return
        w = row[off:off + ln].view(torch.int32)
        n, W, piece = w.numel(), cls.W, cls.W * cls.W
        base = off // 4
        for p0 in range(0, n, piece):
            x = w[p0:p0 + piece]
            m = x.numel() // W * W
            if m:
                y = x[:m].view(-1, W)
                rs = y.sum(dim=1)
                r0 = (base + p0) // W
                acc[0] += rs.sum()
                acc[1] += (rs * torch.arange(r0 + 1, r0 + 1 + rs.numel(), device=row.device, dtype=torch.int64)).sum()
                acc[2] += (y.sum(dim=0) * torch.arange(1, W + 1, device=row.device, dtype=torch.int64)).sum() * (r0 + 1)
            if m < x.numel():
                z = x[m:].to(torch.int64)
                k = torch.arange(base + p0 + m + 1, base + p0 + x.numel() + 1, device=row.device, dtype=torch.int64)
                acc[0] += z.sum()
                acc[1] += (z * k).sum()

    @classmethod
    def block(cls, worker, b: int) -> dict:
        import torch
        out = {}
        zero = lambda: [torch.zeros((), dtype=torch.int64, device=worker.device) for _ in range(3)]   # noqa: E731
        acc = zero()
        rows = {}
        for name, reg in worker.gpu_kv_caches.items():
            row = reg[b].view(torch.uint8) if reg.dtype != torch.uint8 else reg[b]
            rows[name] = row
            cls._range(torch, row, 0, row.numel(), acc)
        out["all"] = acc
        for k, ranges in (cls.kinds or {}).items():
            a = zero()
            for rname, off, ln in ranges:
                cls._range(torch, rows[rname], off, ln, a)
            out[k] = a
        return out

    @classmethod
    def log(cls, worker, what, ev, gpu_ids, cpu_ids) -> None:
        import torch
        if getattr(worker.device, "type", "cuda") == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        ds = [cls.block(worker, g) for g in gpu_ids]
        flat = torch.stack([v for d in ds for k in sorted(d) for v in d[k]]).tolist()   # one synchronization
        i = 0
        for g, c, d in zip(gpu_ids, cpu_ids, ds):
            parts = []
            for k in sorted(d):
                parts.append(f"{k}={flat[i] & (2**64 - 1):x}:{flat[i + 1] & (2**64 - 1):x}:{flat[i + 2] & (2**64 - 1):x}")
                i += 3
            _LOG(f"DIGEST {what} ev={ev} gpu={g} cpu={c} " + " ".join(parts))


# ---- copy timing (development) ----------------------------------------------------------------------------------
_COPY_PENDING: list = []
_LOAD_PARAMS: set = set()


def _copy_poll() -> None:
    while _COPY_PENDING and _COPY_PENDING[0][4].query():
        kind, n, nbytes, e0, e1 = _COPY_PENDING.pop(0)
        ms = e0.elapsed_time(e1)
        c = _COPY_T[kind]
        c[0] += 1
        c[1] += nbytes
        c[2] += ms / 1e3
        if kind == "load":
            _LOG(f"copy: load of {n} block(s), {nbytes / GIB:.2f} GiB in {ms:.1f} ms of GPU time "
                 f"({nbytes / GIB / max(ms / 1e3, 1e-9):.0f} GiB/s)")


def patch_copy(module) -> None:
    """vllm.v1.simple_kv_offload.copy_backend: each copy's GPU time when K31_KV_HOST_TRACE is on (events on the copy
    stream around vLLM's batched copy; read when the worker polls its transfers)"""
    if getattr(module, "_k31_kv", False):
        return
    orig = module.copy_blocks
    orig_init = module.DmaCopyBackend.init

    def init(self, *a, **kw):
        out = orig_init(self, *a, **kw)
        _LOAD_PARAMS.add(id(self._load_params))
        return out
    module.DmaCopyBackend.init = init

    def copy_blocks(src_block_ids, dst_block_ids, params):
        if not src_block_ids or not _trace_on():
            return orig(src_block_ids, dst_block_ids, params)
        import torch
        st = torch.cuda.ExternalStream(params.stream_handle)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(st)
        out = orig(src_block_ids, dst_block_ids, params)
        e1.record(st)
        nbytes = int(params.bpb.sum()) * len(src_block_ids)
        _COPY_PENDING.append(("load" if id(params) in _LOAD_PARAMS else "store", len(src_block_ids), nbytes, e0, e1))
        return out
    module.copy_blocks = copy_blocks
    module._k31_kv = True


# ---- the scheduler side ----------------------------------------------------------------------------------------------
def patch_manager(module) -> None:
    """vllm.v1.simple_kv_offload.manager: changes 1-6 on SimpleCPUOffloadScheduler"""
    cls = module.SimpleCPUOffloadScheduler
    if cls.__dict__.get("_k31_kv"):
        return
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    # -- off: in automatic mode the worker allocates one block when the host has no room for a useful store (it hands
    # vLLM that count; EngineCore passes it here). The store then neither stores (as change 2 for every prompt) nor
    # loads (as change 3 for every hit).
    orig_ctor = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_ctor(self, *args, **kwargs)
        self._k31_off = AUTO and self.num_cpu_blocks <= 1
        if self._k31_off:
            _LOG("scheduler: the store is off (no room for it on this host): nothing is stored or loaded")
    cls.__init__ = __init__

    # -- 2, 4, audit of loads --------------------------------------------------------------------------------------
    orig_alloc = cls.update_state_after_alloc

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens == 0:
            pending = self._pending_cpu_hits.pop(request.request_id, None)
            if pending is not None:                    # 4: the release vLLM does, without its warning line
                self._free_pending_cpu_hit(pending)
        had = request.request_id in self._reqs_to_load
        out = orig_alloc(self, request, blocks, num_external_tokens)
        off = getattr(self, "_k31_off", False)
        if (off or MIN_STORE and request.num_prompt_tokens < MIN_STORE) and not self._lazy_mode:
            if self._reqs_to_store.pop(request.request_id, None) is not None:     # 2: nothing of it is stored
                STATS["store_skipped_short"] += 1
        st = self._reqs_to_load.get(request.request_id)
        if st is not None and not had and st.transfer_meta is not None:
            STATS["loads"] += 1
            STATS["load_tokens"] += num_external_tokens
            n = len(st.transfer_meta.gpu_block_ids)
            _LOG(f"load: request {request.request_id}: {num_external_tokens} tokens from host memory in {n} block(s) "
                 f"after {request.num_computed_tokens} from GPU memory (prompt {request.num_prompt_tokens})")
            if _AUDIT[0] is not None:
                _AUDIT[0].loading(request, st.transfer_meta.gpu_block_ids, st.transfer_meta.cpu_block_ids)
        return out
    cls.update_state_after_alloc = _timed("update_state_after_alloc", update_state_after_alloc)

    # -- 3 ------------------------------------------------------------------------------------------------------------
    orig_match = cls.get_num_new_matched_tokens

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        n, is_async = orig_match(self, request, num_computed_tokens)
        if n and (getattr(self, "_k31_off", False) or MIN_HIT and n < MIN_HIT):
            pending = self._pending_cpu_hits.pop(request.request_id, None)
            if pending is not None:
                self._free_pending_cpu_hit(pending)
            STATS["hit_skipped_short"] += 1
            return 0, False
        return n, is_async
    cls.get_num_new_matched_tokens = _timed("get_num_new_matched_tokens", get_num_new_matched_tokens)

    # -- 1 ------------------------------------------------------------------------------------------------------------
    def _find_fa_partial_tail_source(self, request, block_ids):
        """The full-attention prompt-tail block, at the boundary the attention manager registers it
        (FullAttentionManager._cache_partial_tail_block: the prompt's last 64-token boundary below n, or at n with
        EAGLE's block drop); vLLM's own lookup takes n // 64 * 64, which misses when 64 divides n."""
        if not self.cpu_coordinator.enable_partial_hash_hits:
            return None
        assert self._gpu_block_pool is not None
        hb = self.hash_block_size
        fa_mgr = self.cpu_coordinator.single_type_managers[self.fa_gidx]
        limit = request.num_prompt_tokens if getattr(fa_mgr, "use_eagle", False) else request.num_prompt_tokens - 1
        boundary = min(limit // hb, len(request.block_hashes)) * hb
        if boundary == 0 or boundary > request.num_computed_tokens or boundary % self.fa_block_size == 0:
            return None
        fa_ids = block_ids[self.fa_gidx]
        idx = boundary // self.fa_block_size
        if idx >= len(fa_ids):
            return None
        gid = fa_ids[idx]
        gb = self._gpu_block_pool.blocks[gid]
        if gb.is_null or gid in self._in_flight_store_gpu_blocks:
            return None
        key = make_block_hash_with_group_id(request.block_hashes[boundary // hb - 1], self.fa_gidx)
        if gb.block_hash != key and key not in self._gpu_block_pool.cached_block_hashes_by_block.get(gid, ()):
            return None
        if self.cpu_block_pool.cached_block_hash_to_block.get_one_block(key):
            return None
        if request.num_prompt_tokens % hb == 0:
            STATS["tail_fixed"] += 1
        return gid
    cls._find_fa_partial_tail_source = _find_fa_partial_tail_source

    # -- 6 ------------------------------------------------------------------------------------------------------------
    orig_fin = cls.request_finished_all_groups

    def request_finished_all_groups(self, request, block_ids):
        out = orig_fin(self, request, block_ids)
        if DEMOTE and not self._lazy_mode and request.num_prompt_tokens >= MIN_STORE:
            _demote(self, request, make_block_hash_with_group_id)
        return out
    cls.request_finished_all_groups = _timed("request_finished_all_groups", request_finished_all_groups)

    # -- stores (stats, audit), trace ----------------------------------------------------------------------------------
    orig_meta = cls.build_connector_meta

    def build_connector_meta(self, scheduler_output):
        meta = orig_meta(self, scheduler_output)
        STATS["store_blocks"] += len(meta.store_gpu_blocks)
        STATS["load_blocks"] += len(meta.load_gpu_blocks)
        if _AUDIT[0] is not None and meta.store_gpu_blocks:
            _AUDIT[0].stored(meta.store_gpu_blocks, meta.store_cpu_blocks)
        return meta
    cls.build_connector_meta = _timed("build_connector_meta", build_connector_meta)
    cls.update_connector_output = _timed("update_connector_output", cls.update_connector_output)
    cls._k31_kv = True
    _LOG(f"scheduler: tail fix on, stores from {MIN_STORE} prompt tokens, hits from {MIN_HIT} tokens, leftovers "
         f"{'first' if DEMOTE else 'in plain least-recently-used order'}, audit {'on' if _AUDIT[0] is not None else 'off'}")


def _demote(self, request, make_key) -> None:
    """6: the host copies of this conversation's earlier tails in the block that holds this turn's tail go to the
    front of the reuse order, if this turn's own restore point (its tail state, in every group but attention) is in
    the store. Full blocks, blocks in use and blocks keyed under another position stay where they are."""
    hb, bt = self.hash_block_size, self.fa_block_size
    tail = (request.num_prompt_tokens - 1) // hb * hb
    if tail <= hb:
        return
    hashes = request.block_hashes
    ti = tail // hb - 1
    pool = self.cpu_block_pool
    index = pool.cached_block_hash_to_block
    if ti >= len(hashes) or request.num_computed_tokens < tail or any(
            index.get_one_block(make_key(hashes[ti], g)) is None
            for g in self.prefix_cacheable_group_ids if g != self.fa_gidx):
        return
    start = (tail - 1) // bt * bt
    moved = []
    for pos in range(start + hb, tail, hb):
        i = pos // hb - 1
        if i >= len(hashes):
            break
        for g in self.prefix_cacheable_group_ids:
            key = make_key(hashes[i], g)
            b = index.get_one_block(key)
            if (b is None or b.is_null or b.ref_cnt != 0 or b.block_hash != key or b.block_hash_num_tokens is None
                    or b.block_hash_num_tokens % bt == 0):
                continue
            pool.free_block_queue.remove(b)
            moved.append(b)
    if moved:
        pool.free_block_queue.prepend_n(moved)
        STATS["demoted"] += len(moved)


def patch_scheduler(module) -> None:
    """vllm.v1.core.sched.scheduler: the audit's GPU-side bookkeeping and the 60-s line, at Scheduler.
    _build_kv_connector_meta (every step with the connector; the step's copy-on-write copies, its new and resumed
    requests and its scheduled requests are known there)"""
    cls = module.Scheduler
    if cls.__dict__.get("_k31_kv"):
        return
    orig = cls._build_kv_connector_meta

    def _build_kv_connector_meta(self, connector, scheduler_output):
        au = _AUDIT[0]
        if au is not None:
            for cp in scheduler_output.kv_cache_block_copies or ():
                au.copied(cp.src_block_id, cp.dst_block_id)
        meta = orig(self, connector, scheduler_output)
        if au is not None:
            _audit_step(self, au, scheduler_output)
        _maybe_log(self, connector)
        return meta
    cls._build_kv_connector_meta = _build_kv_connector_meta
    cls._k31_kv = True


_GROUPS: dict = {}


def _groups(sched):
    g = _GROUPS.get(id(sched))
    if g is None:
        from vllm.v1.kv_cache_interface import MambaSpec
        cfg = sched.kv_cache_config
        g = [(isinstance(x.kv_cache_spec, MambaSpec), x.kv_cache_spec.block_size) for x in cfg.kv_cache_groups]
        _GROUPS[id(sched)] = g
        au = _AUDIT[0]
        if au is not None:
            au.null = {sched.kv_cache_manager.block_pool.null_block.block_id}
    return g


def _audit_step(sched, au, so) -> None:
    groups = _groups(sched)
    first = [(d.req_id, d.num_computed_tokens, d.block_ids) for d in so.scheduled_new_reqs]
    cr = so.scheduled_cached_reqs
    for i, rid in enumerate(getattr(cr, "req_ids", ())):
        if rid in getattr(cr, "resumed_req_ids", ()):
            first.append((rid, cr.num_computed_tokens[i], None))
    for rid, a, ids in first:
        req = sched.requests.get(rid)
        if req is None or a <= 0:
            continue
        ids = ids if ids is not None else sched.kv_cache_manager.get_block_ids(rid)
        took = []
        for (mamba, bs), gids in zip(groups, ids):
            n = -(-a // bs)                            # blocks that hold positions below a
            if not mamba:
                took += list(gids[:n])                 # attention: every block below a
            elif n - 1 < len(gids):
                took.append(gids[n - 1])               # KDA states: the state at a (align mode: column n - 1)
        au.adopted(req, took)
    for rid in so.num_scheduled_tokens:
        req = sched.requests.get(rid)
        if req is not None:
            au.wrote(req, [b for gids in sched.kv_cache_manager.get_block_ids(rid) for b in gids])


def _maybe_log(sched, connector) -> None:
    now = time.monotonic()
    if now - _LAST["t"] < LOG_EVERY:
        return
    _LAST["t"] = now
    flags.refresh()
    snap = (tuple(STATS.values()), tuple((k, v[0]) for k, v in sorted(_TRACE.items())),
            tuple(v[0] for v in _COPY_T.values()))
    if snap == _LAST["stats"]:
        return
    _LAST["stats"] = snap
    mgr = getattr(connector, "scheduler_manager", None)
    used = ""
    if mgr is not None:
        used = f"{mgr.num_cpu_blocks - mgr.cpu_block_pool.get_num_free_blocks()} of {mgr.num_cpu_blocks} blocks held; "
    s = STATS
    line = (f"{used}stored {s['store_blocks']} blocks, loaded {s['load_blocks']} in {s['loads']} loads "
            f"({s['load_tokens']} tokens); skipped: {s['store_skipped_short']} short prompts, "
            f"{s['hit_skipped_short']} short hits; tails fixed {s['tail_fixed']}; leftovers moved first {s['demoted']}")
    if _AUDIT[0] is not None:
        line += (f"; audit ({_VARIANT[1]}): {s['audit_checked']} blocks checked, {s['audit_cross']} cross, "
                 f"{s['audit_untagged']} untagged")
    if _trace_on() and _TRACE:
        line += "; trace " + ", ".join(f"{k} {v[0]} calls {1e3 * v[1]:.1f} ms (max {1e3 * v[2]:.2f})"
                                        for k, v in sorted(_TRACE.items()))
        for k, (n, b, t) in _COPY_T.items():
            if n:
                line += f"; {k} copies {n}, {b / GIB:.1f} GiB in {t * 1e3:.0f} ms of GPU time"
        _TRACE.clear()
    _LOG(line)


def patches() -> dict:
    """Module name -> patch, for hook.py's import hook (K31_KV_HOST=1)."""
    if AUDIT and _AUDIT[0] is None:
        _AUDIT[0] = Audit()
    return {"vllm.config.vllm": patch_config,
            "vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector": patch_connector,
            "vllm.v1.simple_kv_offload.manager": patch_manager,
            "vllm.v1.simple_kv_offload.worker": patch_worker,
            "vllm.v1.simple_kv_offload.copy_backend": patch_copy,
            "vllm.v1.core.sched.scheduler": patch_scheduler}

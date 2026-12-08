"""CPU simulation of the KV store in host memory (k31_engine/kvtier.py): the image's own scheduler, KV cache manager
and SimpleCPUOffloadConnector (scheduler side), with kvtier's changes installed, driven with Kimi K3.1's cache
geometry against a fake worker that keeps a checkable content for every block. No GPU.

What is real: vllm.v1.core.sched.scheduler.Scheduler, KVCacheManager, HybridKVCacheCoordinator, FullAttentionManager,
MambaManager (align mode), BlockPool, SimpleCPUOffloadScheduler (the image's, unmodified) and kvtier's patches on them
(tail fix, minimum lengths, quiet release, audit, leftovers first).
What is fake: the model and the copies. A block is a row of B uint64 slots (GPU pool and host pool).
  attention group: slot (p % B) of block (p // B) holds chain[p], a 64-bit running hash of (salt, tokens[0..p]).
  state group    : slots 0 and 1 of a state block hold the state after n tokens: (chain[n - 1], n).
The worker follows vLLM's V2 model runner: block tables and positions come from the scheduler outputs (the tables
are append-only on the worker), the KDA state is handled as in align mode (a running column per request; before a
step that crosses into a new block the state is copied there; a decode step with drafts reads its initial state at
column + accepted - 1 and writes the state after each of its tokens into consecutive columns; after the step the state
at a block-aligned position the accepted tokens crossed is saved into that block's column).
Before computing a request's tokens [a, b) it CHECKS what a real forward reads: every attention slot below a and the
state after a tokens; a mismatch is a corrupt or foreign block.

Modes:
  default            one step at a time (schedule, run, update)
  --inflight 2       two steps in flight, as the engine core's batch queue runs them with async scheduling: step t+1
                     is scheduled and launched (its loads land at once, on their own stream) before step t runs; the
                     worker keeps its own token state and per-step block tables
  --drafts K         speculative decoding with K drafts per step (DSpark-like: no EAGLE block drop), each draft right
                     with probability --accept; rejected drafts leave their KV and states behind, as on the GPU
  --recover          with --drafts: vLLM's RecoverSSM option (--use-replayssm on a KDA model with drafts,
                     MambaSpec.num_speculative_blocks = 0). A decode step leaves its checkpoint (one state column)
                     unchanged during the forward; after sampling, the commit folds the accepted tokens into the column
                     of the block that holds the last accepted token, and when they reach or cross a 16,384 boundary
                     it also writes the state at the boundary into that boundary's column
                     (models/kimi_k3/nvidia/ops/recoverssm.py _prepare_commit_plan_kernel / _commit_kda_state_kernel;
                     v1/worker/gpu/model_states/recoverssm.py)
Capacity scenarios (with and without --recover): cap (N requests decoding together, each with its own prompt), gpqa (a
GPQA-like load), blocks (what one request holds, phase by phase); --expect-running / --expect-preempt / --expect-state
turn their numbers into pass conditions.

  python3 kvtier_sim.py <scenario> [options]   (in the kimi-k31 image, no GPU: tests/test_kvtier_sim.sh)
"""
import argparse
import collections
import hashlib
import os
import random
import sys
import time

os.environ.setdefault("VLLM_USE_SIMPLE_KV_OFFLOAD", "1")
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")

import numpy as np
import torch

from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor, MambaSpec
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.structured_output import StructuredOutputManager

B = 16384                  # tokens per block, both groups (the server: "kv cache group sizes (16384, 16384)")
HASH = 64                  # --prefix-match-unit 64
M64 = (1 << 64) - 1
MUL = 6364136223846793005
INC = 1442695040888963407
BPB = 613_941_248          # bytes per block on the server: 16,384 x (24 x (576 + 132) + 5 x 4,096)
PEN = "salt-b-d6c82b91517e2d8f"
TINY = os.path.join(os.environ.get("TMPDIR", "/tmp"), "kvtier-sim-model")   # a model config for vLLM's ModelConfig
os.makedirs(TINY, exist_ok=True)
with open(os.path.join(TINY, "config.json"), "w") as _f:
    _f.write('{"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2", "n_ctx": 262144, "n_positions": 262144, '
             '"n_embd": 64, "n_head": 2, "n_layer": 2, "vocab_size": 50257, "bos_token_id": 50256, '
             '"eos_token_id": 50256}')


def log(*a):
    print(*a, flush=True)


def hstep(h, t):
    return (h * MUL + t + INC) & M64


def sample(h):
    return int((int(h) >> 20) % 50000) + 1


class Chain:
    """chain[p] = running hash of (salt, tokens[0..p]); extended as the request's confirmed tokens grow."""

    def __init__(self, salt):
        self.h0 = int.from_bytes(hashlib.sha256(("salt:" + (salt or "")).encode()).digest()[:8], "little")
        self.v = np.zeros(0, dtype=np.uint64)

    def upto(self, toks, n):
        have = len(self.v)
        if n <= have:
            return self.v
        out = np.empty(n, dtype=np.uint64)
        out[:have] = self.v
        h = int(self.v[have - 1]) if have else self.h0
        for p in range(have, n):
            h = hstep(h, toks[p])
            out[p] = h
        self.v = out
        return out

    def before(self, a):
        return int(self.v[a - 1]) if a else self.h0


class SpecStub:
    """The parts of a speculative config the scheduler reads, for a DSpark-like drafter (anchor sampling, no EAGLE
    block drop, no extra drafting slots)."""
    method = "dspark"
    num_speculative_tokens_per_batch_size = None
    disable_eagle_block_drop = False
    disable_lookahead_block_hashes = True
    max_num_new_slots_for_drafting = 0

    def __init__(self, k):
        self.num_speculative_tokens = k
        self.draft_model_config = type("D", (), {"hf_config": type("H", (), {"sample_from_anchor": True})()})()

    def use_eagle(self):
        return True

    def use_eagle_block_drop(self):
        return False

    def needs_eagle_block_drop(self):
        return False

    def use_dflash(self):
        return False

    def use_dspark(self):
        return True

    def uses_draft_model(self):
        return False

    def use_multi_module_mtp(self):
        return False

    def __getattr__(self, name):
        raise AttributeError(f"SpecStub has no {name!r} (the simulation's speculative config stub)")


class WReq:
    """The worker's view of a request: its tokens (prompt, then what it sampled), its block tables (append-only), and
    the align-mode state bookkeeping of vLLM's V2 runner (running column, accepted tokens of the last step)."""
    __slots__ = ("rid", "toks", "tables", "state_idx", "num_acc")

    def __init__(self, rid, toks, tables, a):
        self.rid = rid
        self.toks = toks
        self.tables = tables
        self.state_idx = (a - 1) // B if a > 0 else -1
        self.num_acc = 1


class Sim:
    AUDIT = False

    def __init__(self, gpu_blocks=27, host_gib=48.0, spec_blocks=4, max_seqs=4, chunk=8192, async_sched=False,
                 copy_delay=0, connector=True, lazy=False, retention=0, verbose=False, ckpt=True, inflight=1,
                 drafts=0, accept=0.7, seed=0, recover=False):
        self.verbose = verbose
        self.recover = recover
        if recover:
            spec_blocks = 0
        self.copy_delay = copy_delay
        self.inflight = inflight
        self.drafts = drafts
        self.accept = accept
        self.rng = random.Random(seed * 7919 + 17)
        async_sched = async_sched or inflight > 1
        mc = ModelConfig(model=TINY, trust_remote_code=False, dtype="float16", seed=0, skip_tokenizer_init=True,
                         max_model_len=262144)
        sc = SchedulerConfig(max_num_seqs=max_seqs, max_num_batched_tokens=chunk, max_model_len=262144,
                             enable_chunked_prefill=True, async_scheduling=async_sched, is_encoder_decoder=False)
        cc = CacheConfig(block_size=B, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True,
                         prefix_match_unit=HASH)
        kt = None
        if connector:
            extra = {"cpu_bytes_to_use": int(host_gib * 2 ** 30)}
            if lazy:
                extra["lazy_offload"] = True
            kt = KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both",
                                  kv_connector_extra_config=extra)
        vc = VllmConfig(model_config=mc, scheduler_config=sc, cache_config=cc, kv_transfer_config=kt,
                        device_config=DeviceConfig(device="cpu"))
        vc.cache_config.mamba_cache_mode = "align"
        vc.cache_config.prefix_cache_retention_interval = retention
        if drafts:
            object.__setattr__(vc, "speculative_config", SpecStub(drafts))
        fa = FullAttentionSpec(block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float16)
        mb = MambaSpec(block_size=B, shapes=((1,), (1,)), dtypes=(torch.float32, torch.float32),
                       mamba_cache_mode="align", num_speculative_blocks=spec_blocks,
                       num_prefill_checkpoint_blocks=1 if ckpt else 0,
                       prefill_checkpoint_alignment=16 if ckpt else None)
        size = BPB * gpu_blocks
        kcfg = KVCacheConfig(
            num_blocks=gpu_blocks,
            kv_cache_tensors=[KVCacheTensor(size=size, layers=["attn"], layer_stride=BPB, block_stride=BPB),
                              KVCacheTensor(size=size, layers=["kda"], layer_stride=BPB, block_stride=BPB)],
            kv_cache_groups=[KVCacheGroupSpec(["attn"], fa), KVCacheGroupSpec(["kda"], mb)],
            prefix_cache_retention_interval=retention)
        vc.cache_config.num_gpu_blocks = gpu_blocks
        self.vc = vc
        self.s = Scheduler(vllm_config=vc, kv_cache_config=kcfg, structured_output_manager=StructuredOutputManager(vc),
                           block_size=B, hash_block_size=HASH, log_stats=True)
        self.km = self.s.kv_cache_manager
        self.mgr = getattr(self.s.connector, "scheduler_manager", None) if self.s.connector is not None else None
        self.ncpu = self.mgr.num_cpu_blocks if self.mgr is not None else 0
        self.gpu = np.zeros((gpu_blocks, B), dtype=np.uint64)
        self.cpu = np.zeros((max(self.ncpu, 1), B), dtype=np.uint64)
        hfn = lambda o: hashlib.sha256(repr(o).encode()).digest()      # noqa: E731
        init_none_hash(hfn)
        self.hasher = get_request_block_hasher(HASH, hfn)
        self.reqs = {}            # id -> Request
        self.chain = {}           # id -> Chain
        self.done = {}            # id -> finish info
        self.info = {}            # id -> dict(local=, ext=, preempt=)
        self.pending = []         # (due gpu step, kind, event, pairs, req ids, launch no)
        self.unreported = []      # completed copies not reported yet: (kind, event or req ids, launch no)
        self.w = {}               # the worker's requests
        self.q = collections.deque()
        self._gone = []
        self.launch_no = 0
        self.step_no = 0
        self.stat = dict(store_blocks=0, load_blocks=0, cow=0, steps=0, preempt=0, checks=0, ext_hits=0,
                         ext_tokens=0, local_tokens=0, computed=0, precopy=0, aligned_saves=0, drafts=0,
                         accepted=0, decode_steps=0, commits=0, boundary_commits=0, commit_old_block=0)
        self.null_id = self.km.block_pool.null_block.block_id
        mm = self.km.coordinator.single_type_managers
        self.fa_mgr, self.mb_mgr = mm[0], mm[1]
        self._wrap()
        log(f"sim: gpu_blocks={gpu_blocks} (usable {gpu_blocks - 1}) host_blocks={self.ncpu} "
            f"({self.ncpu * BPB / 2 ** 30:.1f} GiB at {BPB / 2 ** 20:.1f} MiB per block) spec_blocks={spec_blocks} "
            f"max_seqs={max_seqs} chunk={chunk} async={async_sched} inflight={inflight} drafts={drafts} "
            f"accept={accept} recover={recover} copy_delay={copy_delay} connector={connector} lazy={lazy} "
            f"block_free_deferred={self.s.defer_block_free} partial_hits={self.km.coordinator.enable_partial_hash_hits}"
            f" ckpt_blocks={self.s.mamba_has_prefill_checkpoint_blocks}")

    # -- instrumentation -------------------------------------------------------------------------------------------
    def _wrap(self):
        km, sim = self.km, self
        orig = km.get_computed_blocks

        def get_computed_blocks(request, *a, **k):
            out = orig(request, *a, **k)
            sim.info.setdefault(request.request_id, {})["local_seen"] = out[1]
            return out
        km.get_computed_blocks = get_computed_blocks
        if self.s.connector is not None:
            con = self.s.connector
            o2 = con.update_state_after_alloc

            def update_state_after_alloc(request, blocks, num_external_tokens):
                d = sim.info.setdefault(request.request_id, {})
                d["ext"] = d.get("ext", 0) + num_external_tokens
                if num_external_tokens:
                    sim.stat["ext_hits"] += 1
                    sim.stat["ext_tokens"] += num_external_tokens
                return o2(request, blocks, num_external_tokens)
            con.update_state_after_alloc = update_state_after_alloc

    # -- requests --------------------------------------------------------------------------------------------------
    def add(self, rid, toks, max_tokens=8, salt=None, priority=0):
        r = Request(request_id=rid, prompt_token_ids=list(toks),
                    sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True, temperature=0.0),
                    pooling_params=None, arrival_time=time.time(), cache_salt=salt, block_hasher=self.hasher,
                    priority=priority)
        self.reqs[rid] = r
        self.chain[rid] = Chain(salt)
        self.info[rid] = {"prompt": len(toks)}
        self.s.add_request(r)
        return r

    def _fail(self, msg):
        raise AssertionError(f"step {self.step_no}: {msg}")

    # -- copies ------------------------------------------------------------------------------------------------------
    def _apply(self, kind, pairs):
        if kind == "store":
            for g, c in pairs:
                self.cpu[c] = self.gpu[g]
            self.stat["store_blocks"] += len(pairs)
        else:
            for g, c in pairs:
                self.gpu[g] = self.cpu[c]
            self.stat["load_blocks"] += len(pairs)

    def _run_pending(self, force=False):
        keep = []
        for due, kind, ev, pairs, rids, no in self.pending:
            if not force and due > self.step_no:
                keep.append((due, kind, ev, pairs, rids, no))
                continue
            self._apply(kind, pairs)
            self.unreported.append((kind, ev, rids, no))
        self.pending = keep

    def _report(self, upto):
        """Completed copies the worker has seen by the end of the step it launched as `upto`."""
        fs, fr, keep = {}, set(), []
        for kind, ev, rids, no in self.unreported:
            if no > upto:
                keep.append((kind, ev, rids, no))
            elif kind == "store":
                fs[ev] = 1
            else:
                fr.update(rids)
        self.unreported = keep
        return fs, fr

    # -- the fake worker: the CPU side of a step ---------------------------------------------------------------------
    def launch(self, so):
        self.launch_no += 1
        no = self.launch_no
        for rid in list(so.finished_req_ids or ()):
            self.w.pop(rid, None)
        for rid in so.preempted_req_ids or ():
            self.w.pop(rid, None)
        a_of = {}
        for d in so.scheduled_new_reqs:
            toks = list(d.prefill_token_ids) if d.prefill_token_ids is not None else list(d.prompt_token_ids)
            self.w[d.req_id] = WReq(d.req_id, toks, [list(x) for x in d.block_ids], d.num_computed_tokens)
            a_of[d.req_id] = d.num_computed_tokens
        cr = so.scheduled_cached_reqs
        for i, rid in enumerate(cr.req_ids):
            w = self.w.get(rid)
            if w is None:
                self._fail(f"{rid}: scheduled as a running request the worker does not hold")
            nb = cr.new_block_ids[i]
            if nb is not None:
                if rid in cr.resumed_req_ids:
                    w.tables = [list(x) for x in nb]
                else:
                    for g, x in enumerate(nb):
                        if x:
                            w.tables[g].extend(x)
            a_of[rid] = cr.num_computed_tokens[i]
        items = []
        for rid, n in so.num_scheduled_tokens.items():
            w = self.w[rid]
            items.append((w, a_of[rid], n, list(so.scheduled_spec_decode_tokens.get(rid, ())),
                          tuple(list(t) for t in w.tables)))
        meta = so.kv_connector_metadata
        if meta is not None and getattr(meta, "need_flush", False):
            self._run_pending(force=True)          # handle_preemptions: every copy in flight completes first
        if meta is not None and meta.load_event >= 0:
            # loads are issued after the forward launch, on their own stream: with steps in flight they can land
            # before the previous step's forward has read its blocks
            pairs = list(zip(meta.load_gpu_blocks, meta.load_cpu_blocks))
            rids = list(meta.load_event_to_reqs.get(meta.load_event, []))
            if self.copy_delay == 0:
                self._apply("load", pairs)
                self.unreported.append(("load", meta.load_event, rids, no))
            else:
                self.pending.append((self.step_no + self.copy_delay, "load", meta.load_event, pairs, rids, no))
        return (so, no, items, meta)

    # -- the fake worker: the GPU side of a step ---------------------------------------------------------------------
    def _col(self, rid, mb, c, what):
        if c < 0 or c >= len(mb) or mb[c] == self.null_id:
            self._fail(f"{rid}: {what}: state column {c} is null or missing (table {mb})")
        return mb[c]

    def gpu_step(self, rec):
        so, no, items, meta = rec
        self.step_no += 1
        st = self.stat
        if so.new_block_ids_to_zero:
            for b in so.new_block_ids_to_zero:
                self.gpu[b] = 0
        self._run_pending()
        for cp in so.kv_cache_block_copies or ():
            self.gpu[cp.dst_block_id] = self.gpu[cp.src_block_id]
            st["cow"] += 1
        req_ids, sampled, drafts_next = [], [], {}
        for w, a, n, drafts, tables in items:
            rid = w.rid
            fa, mb = tables[0], tables[1]
            known = len(w.toks)
            decode = a == known - 1
            if a + n > known and not (decode and a + n <= known + len(drafts)):
                self._fail(f"{rid}: {n} tokens scheduled at {a} but the worker holds {known} tokens and "
                           f"{len(drafts)} drafts")
            ch = self.chain[rid].upto(w.toks, max(min(a, known), 1))
            # what a forward reads: every attention slot below a
            for k in range(0, a, B):
                e = min(a, k + B)
                if k // B >= len(fa) or fa[k // B] == self.null_id:
                    self._fail(f"{rid}: attention block {k // B} is null below computed={a}")
                blk = fa[k // B]
                if not np.array_equal(self.gpu[blk, : e - k], ch[k:e]):
                    bad = int(np.argmax(self.gpu[blk, : e - k] != ch[k:e]))
                    self._fail(f"{rid}: attention content mismatch in block {k // B} (gpu block {blk}) at token "
                               f"{k + bad} (computed={a}, hit local={self.info.get(rid, {}).get('local_seen')}, "
                               f"ext={self.info.get(rid, {}).get('ext')})")
                st["checks"] += 1
            # align mode, before the forward: a step that crosses into a new block takes the state there
            src, off = w.state_idx, w.num_acc - 1
            new = (a + n + B - 1) // B - 1
            if src >= 0 and src != new:
                sb = self._col(rid, mb, src + off, "pre-copy source")
                db = self._col(rid, mb, new, "pre-copy destination")
                self.gpu[db] = self.gpu[sb]
                w.num_acc = 1
                st["precopy"] += 1
            w.state_idx = new
            if a > 0:
                sb = self._col(rid, mb, w.state_idx + w.num_acc - 1, f"initial state at computed={a}")
                if int(self.gpu[sb, 0]) != int(ch[a - 1]) or int(self.gpu[sb, 1]) != a:
                    self._fail(f"{rid}: state mismatch at computed={a} (gpu block {sb} holds the state after "
                               f"{int(self.gpu[sb, 1])} tokens; column {w.state_idx + w.num_acc - 1}, accepted "
                               f"{w.num_acc}; hit local={self.info.get(rid, {}).get('local_seen')}, "
                               f"ext={self.info.get(rid, {}).get('ext')})")
                st["checks"] += 1
            # the tokens this step computes: known ones, then (decode) the drafts
            path = w.toks[a:a + n] if a + n <= known else w.toks[a:] + drafts[: a + n - known]
            vals, h = [], self.chain[rid].before(a) if a <= len(self.chain[rid].v) else None
            if h is None:
                self._fail(f"{rid}: no chain value below {a}")
            for t in path:
                h = hstep(h, t)
                vals.append(h)
            for k in range(a - a % B, a + n, B):
                lo, hi = max(a, k), min(a + n, k + B)
                if k // B >= len(fa) or fa[k // B] == self.null_id:
                    self._fail(f"{rid}: writes into a null or missing attention block {k // B}")
                self.gpu[fa[k // B], lo - k: hi - k] = vals[lo - a: hi - a]
            if decode and self.recover:
                pass                                        # RecoverSSM verify: the checkpoint is left unchanged
            elif decode:
                for i in range(n):                          # the state after each token, consecutive columns
                    sb = self._col(rid, mb, w.state_idx + i, f"state after draft position {i}")
                    self.gpu[sb, 0] = vals[i]
                    self.gpu[sb, 1] = a + i + 1
            else:
                sb = self._col(rid, mb, w.state_idx, f"state at computed={a + n}")
                self.gpu[sb, 0] = vals[-1]
                self.gpu[sb, 1] = a + n
            st["computed"] += n
            req_ids.append(rid)
            # sampling and acceptance
            if decode:
                st["decode_steps"] += 1
                m = 0
                while m < n - 1 and path[m + 1] == sample(vals[m]):
                    m += 1
                out = list(path[1:m + 1]) + [sample(vals[m])]
                st["drafts"] += n - 1
                st["accepted"] += m
                new_comp = a + 1 + m
            elif a + n == known:
                out = [sample(vals[-1])]
                new_comp = a + n
            else:
                out = []
                new_comp = a + n
            w.toks.extend(out)
            sampled.append(out)
            # after the step (align): the accepted count; the state at a block-aligned position the accepted tokens
            # reached is saved into that block's column
            if decode and self.recover:
                # RecoverSSM commit (after sampling): c accepted inputs folded into the checkpoint
                c = len(out)
                src = self._col(rid, mb, w.state_idx, "commit source (the checkpoint)")
                if a > 0 and (int(self.gpu[src, 0]) != int(ch[a - 1]) or int(self.gpu[src, 1]) != a):
                    self._fail(f"{rid}: the checkpoint changed during the verify (gpu block {src} holds the state "
                               f"after {int(self.gpu[src, 1])} tokens, expected {a})")
                nb = (a // B + 1) * B
                if a + c >= nb:                             # the accepted tokens reach or cross the boundary
                    bb = self._col(rid, mb, nb // B - 1, "boundary state destination")
                    self.gpu[bb, 0] = vals[nb - a - 1]
                    self.gpu[bb, 1] = nb
                    st["boundary_commits"] += 1
                fcol = (a + c - 1) // B
                fb = self._col(rid, mb, fcol, "commit destination")
                if fcol != w.state_idx:                     # drafts crossed, accepted tokens did not:
                    st["commit_old_block"] += 1             # back to the old column
                self.gpu[fb, 0] = vals[c - 1]
                self.gpu[fb, 1] = a + c
                w.state_idx = fcol
                w.num_acc = 1
                st["commits"] += 1
                running = aligned = 0
            else:
                w.num_acc = max(len(out), 1)
                running = new_comp - w.num_acc + 1
                aligned = new_comp // B * B
            if aligned and aligned >= running:
                bias, dest = aligned - running, aligned // B - 1
                if w.state_idx == dest:
                    w.num_acc = 1
                if not (w.state_idx == dest and bias == 0):
                    sb = self._col(rid, mb, w.state_idx + bias, "aligned-save source")
                    db = self._col(rid, mb, dest, "aligned-save destination")
                    self.gpu[db] = self.gpu[sb]
                    st["aligned_saves"] += 1
            if self.drafts and out:
                drafts_next[rid] = self._propose(w)
        # stores: after the forward, ordered after it
        if meta is not None and meta.store_event >= 0:
            pairs = list(zip(meta.store_gpu_blocks, meta.store_cpu_blocks))
            if self.copy_delay == 0:
                self._apply("store", pairs)
                self.unreported.append(("store", meta.store_event, [], no))
            else:
                self.pending.append((self.step_no + self.copy_delay, "store", meta.store_event, pairs, [], no))
        fs, fr = self._report(no)
        kco = None
        if self.s.connector is not None:
            kco = KVConnectorOutput(finished_recving=fr or None,
                                    kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(fs) if fs else None)
        mro = ModelRunnerOutput(req_ids=req_ids, req_id_to_index={r: i for i, r in enumerate(req_ids)},
                                sampled_token_ids=sampled, kv_connector_output=kco)
        return mro, drafts_next

    def _propose(self, w):
        """K drafts after the request's last sampled token: each one is the token the target will pick with
        probability `accept`, otherwise another token."""
        ch = self.chain[w.rid].upto(w.toks, len(w.toks) - 1)
        h = hstep(int(ch[len(w.toks) - 2]) if len(w.toks) >= 2 else self.chain[w.rid].h0, w.toks[-1])
        out = []
        for _ in range(self.drafts):
            t = sample(h)
            d = t if self.rng.random() < self.accept else (t % 50000) + 1
            out.append(d)
            h = hstep(h, d)
        return out

    # -- the engine loop ---------------------------------------------------------------------------------------------
    def _update(self, so, mro, drafts_next):
        outs = self.s.update_from_output(so, mro)
        if drafts_next:
            rids = [r for r in drafts_next if r in self.s.requests]
            self.s.update_draft_token_ids(DraftTokenIds(rids, [drafts_next[r] for r in rids]))
        self.stat["steps"] += 1
        for eco in outs.values():
            for o in eco.outputs:
                if o.finish_reason is not None:
                    r = self.reqs[o.request_id]
                    d = self.info[o.request_id]
                    d["finished"] = str(o.finish_reason)
                    d["tokens"] = r.num_tokens
                    self.done[o.request_id] = d
                    if self.verbose:
                        log(f"  step {self.step_no}: {o.request_id} done {d}")

    def _schedule(self):
        so = self.s.schedule()
        for rid in so.preempted_req_ids or ():
            self.stat["preempt"] += 1
            self.info[rid]["preempt"] = self.info[rid].get("preempt", 0) + 1
        if self.mb_mgr._checkpoints:
            self._fail(f"internal prefill checkpoint in use ({self.mb_mgr._checkpoints}): not emulated")
        return so

    def step(self):
        """One engine-core iteration: one step at a time, or the batch queue's two in flight."""
        if self.inflight == 1:
            so = self._schedule()
            mro, dn = self.gpu_step(self.launch(so))
            self._update(so, mro, dn)
            return so
        so = None
        if self.s.has_requests():
            so = self._schedule()
            self.q.appendleft(self.launch(so))
            if so.total_num_scheduled_tokens > 0 and len(self.q) < self.inflight:
                return so
        if self.q:
            rec = self.q.pop()
            mro, dn = self.gpu_step(rec)
            self._update(rec[0], mro, dn)
        return so

    def forget(self, rid):
        """Drop a finished request's bookkeeping (long soaks): once no step in flight can still hold it."""
        self._gone.append((self.step_no + 4, rid))
        while self._gone and self._gone[0][0] <= self.step_no:
            _, r = self._gone.pop(0)
            if r not in self.w and r not in self.s.requests:
                self.reqs.pop(r, None)
                self.chain.pop(r, None)
                self.done.pop(r, None)
                self.info.pop(r, None)

    def busy(self):
        return self.s.has_requests() or self.pending or self.q or self.unreported

    def run(self, max_steps=400000, until=None):
        n = 0
        while self.busy():
            self.step()
            n += 1
            if until is not None and until():
                break
            if n >= max_steps:
                self._fail(f"no progress after {max_steps} steps: running={len(self.s.running)} "
                           f"waiting={len(self.s.waiting)}")
        return n

    def usage(self):
        free = self.km.block_pool.get_num_free_blocks()
        cfree = self.mgr.cpu_block_pool.get_num_free_blocks() if self.mgr is not None else 0
        gc = sum(1 for b in self.km.block_pool.blocks if b.block_hash is not None)
        hc = (sum(1 for b in self.mgr.cpu_block_pool.blocks if b.block_hash is not None)
              if self.mgr is not None else 0)
        return (f"gpu free {free}/{self.gpu.shape[0] - 1} (cached {gc}), host cached {hc}/{self.ncpu} "
                f"(free {cfree})")

    def boundary(self):
        return self.mgr.get_boundary_store_stats() if self.mgr is not None else None


def toks(seed, n):
    rnd = random.Random(seed)
    return [rnd.randrange(1, 50000) for _ in range(n)]


def turn(sim, rid, prompt, max_tokens=8, salt=None):
    """Run one request alone to completion; returns (info, the conversation's tokens after the turn)."""
    c0, x0, s0, l0 = (sim.stat["computed"], sim.stat["ext_tokens"], sim.stat["store_blocks"],
                      sim.stat["load_blocks"])
    r = sim.add(rid, prompt, max_tokens=max_tokens, salt=salt)
    sim.run()
    d = sim.info[rid]
    d.update(computed=sim.stat["computed"] - c0, ext_now=sim.stat["ext_tokens"] - x0,
             stored=sim.stat["store_blocks"] - s0, loaded=sim.stat["load_blocks"] - l0)
    return d, list(r.all_token_ids)


def show(tag, d, sim):
    log(f"{tag}: prompt {d.get('prompt')} -> local hit {d.get('local_seen', 0)}, host hit {d.get('ext_now', 0)}, "
        f"computed {d.get('computed')} tokens, stored {d.get('stored')} / loaded {d.get('loaded')} blocks, "
        f"preempted {d.get('preempt', 0)}x; {sim.usage()}")


def mk(a, **kw):
    return Sim(host_gib=a.host_gib, copy_delay=a.copy_delay, async_sched=a.async_sched, verbose=a.verbose,
               inflight=a.inflight, drafts=a.drafts, accept=a.accept, seed=a.seed, recover=a.recover, **kw)


# ---- scenarios ---------------------------------------------------------------------------------------------------
def sc_basic(a):
    """One conversation of four turns; between turns 2 and 3 other conversations push it out of GPU memory."""
    sim = mk(a, connector=not a.no_connector, lazy=a.lazy)
    conv = toks(1, a.prompt)
    d, allt = turn(sim, "A1", conv, 200)
    show("A turn 1 (cold)", d, sim)
    d, allt = turn(sim, "A2", allt + toks(2, 300), 200)
    show("A turn 2 (from GPU memory)", d, sim)
    for i in range(a.fill):
        d2, _ = turn(sim, f"F{i}", toks(100 + i, a.fill_prompt), 50)
        show(f"  filler {i}", d2, sim)
    d, allt = turn(sim, "A3", allt + toks(3, 300), 200)
    show("A turn 3 (after the fillers)", d, sim)
    if not a.no_connector:
        assert d.get("ext_now", 0) > 0, "turn 3 found nothing in the host store"
    d, allt = turn(sim, "A4", allt + toks(4, 300), 200)
    show("A turn 4 (right after)", d, sim)
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_salt(a):
    """Same prompt under two salts (none and salt B): never a shared block, from GPU memory or from the host."""
    sim = mk(a)
    conv = toks(7, a.prompt)

    def none(d, what):
        assert d.get("local_seen", 0) == 0 and d.get("ext_now", 0) == 0, f"{what}: reused a block of another salt"

    def fill(tag):
        for i in range(a.fill):
            turn(sim, f"{tag}{i}", toks(hash(tag) % 1000 + i, a.fill_prompt), 20)

    d, ta = turn(sim, "stock1", conv, 100, salt=None)
    show("unsalted turn 1", d, sim)
    d, _ = turn(sim, "pen-gpu", conv, 100, salt=PEN + "-a")
    show("salt B-a, same prompt, unsalted blocks in GPU memory and in the host store", d, sim)
    none(d, "salt B-a")
    fill("F")
    d, tb = turn(sim, "pen1", conv, 100, salt=PEN)
    show("salt B, same prompt, unsalted blocks only in the host store", d, sim)
    none(d, "salt B")
    d, _ = turn(sim, "key1", conv, 100, salt=PEN + "-keyB")
    show("salt B-keyB, same prompt, salt B blocks in GPU memory", d, sim)
    none(d, "salt B-keyB")
    fill("G")
    d, _ = turn(sim, "stock2", ta + toks(8, 200), 100, salt=None)
    show("unsalted turn 2 (its own blocks, from the host store)", d, sim)
    assert d.get("ext_now", 0) > 0, "the unsalted turn 2 found nothing in the host store"
    fill("H")
    d, _ = turn(sim, "pen2", tb + toks(8, 200), 100, salt=PEN)
    show("salt B turn 2 (its own blocks, from the host store)", d, sim)
    d, _ = turn(sim, "nosalt-on-pen", tb + toks(9, 200), 100, salt=None)
    show("unsalted request on the salt B conversation's tokens", d, sim)
    assert d.get("local_seen", 0) + d.get("ext_now", 0) <= len(conv), "the unsalted request reused salt B blocks past the shared prompt"
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_full(a):
    """A small host store and many conversations: eviction, no crash, nothing corrupt."""
    sim = mk(a)
    rnd = random.Random(5)
    convs = {}
    for it in range(a.iters):
        c = rnd.randrange(a.convs)
        if c not in convs:
            convs[c] = toks(1000 + c, rnd.choice([300, 5000, 20000, 40000, 70000]))
        prompt = convs[c] + toks(rnd.randrange(1 << 30), rnd.randrange(20, 600))
        d, allt = turn(sim, f"c{c}-{it}", prompt, rnd.randrange(1, 120))
        convs[c] = allt
        if a.verbose or it % 10 == 0:
            show(f"it {it} conv {c}", d, sim)
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_preempt(a):
    """Four long generations at once: preemptions, then resumes."""
    sim = mk(a, connector=not a.no_connector, spec_blocks=a.spec_blocks)
    for i in range(4):
        sim.add(f"R{i}", toks(50 + i, a.prompt + 100 * i), max_tokens=a.gen)
    peak = 0
    while sim.busy():
        sim.step()
        peak = max(peak, len(sim.s.running))
        if sim.step_no % 5000 == 0 and sim.verbose:
            log(f"  step {sim.step_no}: running {len(sim.s.running)} waiting {len(sim.s.waiting)} {sim.usage()} "
                f"preempt {sim.stat['preempt']}")
    for i in range(4):
        d = sim.info[f"R{i}"]
        log(f"R{i}: prompt {d['prompt']} tokens {d.get('tokens')} preempted {d.get('preempt', 0)}x "
            f"host tokens loaded {d.get('ext', 0)} last local hit {d.get('local_seen', 0)}")
        assert d.get("tokens") == d["prompt"] + a.gen, f"R{i} did not finish with all its tokens"
    log("stats", sim.stat, "boundary", sim.boundary(), "peak running", peak)
    return sim


def sc_edge(a):
    """Prompt lengths at the awkward places; second turns and identical resends from the host store."""
    sim = mk(a)
    lens = [1, 5, 63, 64, 65, 127, 128, 129, 1000, 1024, B - 65, B - 64, B - 1, B, B + 1, B + 63, B + 64, B + 65,
            2 * B - 1, 2 * B, 2 * B + 1, 3 * B + 64, 50000, 50048, 50049]
    saved = {}
    for i, n in enumerate(lens):
        d, allt = turn(sim, f"e{i}", toks(400 + i, n), 3)
        saved[i] = allt
        show(f"len {n}", d, sim)
    for i in range(a.fill):
        turn(sim, f"F{i}", toks(100 + i, a.fill_prompt), 20)
    for i, n in enumerate(lens):
        d, allt = turn(sim, f"e{i}b", saved[i] + toks(900 + i, 100), 3)
        show(f"len {n} second turn", d, sim)
        d, allt = turn(sim, f"e{i}c", saved[i][:n], 3)            # the identical first prompt again
        show(f"len {n} resend", d, sim)
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_tail(a):
    """Prompts whose length is a multiple of 64, sent again after GPU memory was emptied (the reset vLLM's
    POST /reset_prefix_cache does): with the tail fix they come back from the host store at n - 64."""
    sim = mk(a)
    lens = [4096, 4160, 16320, B, B + 64, 20032, 2 * B, 50048, 65472, 3 * B + 128]
    rows = []
    for i, n in enumerate(lens):
        turn(sim, f"t{i}", toks(1200 + i, n), 3)
        assert sim.s.reset_prefix_cache(), "GPU prefix cache reset refused"
        d, _ = turn(sim, f"t{i}r", toks(1200 + i, n), 3)
        got = d.get("local_seen", 0) + d.get("ext_now", 0)
        rows.append((n, got))
        show(f"len {n} resent after the GPU reset", d, sim)
        if kvtier is not None and not a.no_tail_fix and n >= kvtier.MIN_STORE:
            assert got == n - HASH, f"len {n} came back at {got}, not {n - HASH}"
    log(f"TAIL: (prompt length, tokens found on the resend) {rows}")
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_max(a):
    """The 262,144-token maximum: a prompt that leaves 16 tokens, evicted, restored."""
    sim = mk(a)
    n = 262144 - 16 - 400
    d, allt = turn(sim, "M1", toks(77, n), 8)
    show("max turn 1", d, sim)
    for i in range(3):
        d2, _ = turn(sim, f"F{i}", toks(100 + i, 180000), 8)
        show(f"  filler {i}", d2, sim)
    d, allt = turn(sim, "M2", allt + toks(78, 380), 8)
    show("max turn 2 (host)", d, sim)
    assert d.get("ext_now", 0) > 200000, "the 261K conversation did not come back from the host store"
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_soak(a):
    """Random traffic at up to four requests at once, two salts, aborts, prefix-cache resets, every read checked."""
    sim = mk(a, spec_blocks=a.spec_blocks)
    rnd = random.Random(a.seed)
    convs, live, n_added, aborted, n_done = {}, {}, 0, 0, 0
    salts = [None, PEN]
    t0 = time.time()
    def adding():
        return n_added < a.iters and not (a.max_steps and sim.step_no >= a.max_steps)
    while adding() or sim.busy():
        while adding() and len(live) < a.conc and rnd.random() < 0.3:
            c = rnd.randrange(a.convs)
            if any(v == c for v in live.values()):
                break
            if c not in convs:
                convs[c] = (toks(3000 + c, rnd.choice([100, 2000, 9000, 17000, 33000, 60000, 100000])),
                            salts[c % 2])
            base, salt = convs[c]
            prompt = base + toks(rnd.randrange(1 << 30), rnd.randrange(10, 900))
            rid = f"c{c}-{n_added}"
            sim.add(rid, prompt, max_tokens=rnd.choice([1, 5, 40, 300, 2500]), salt=salt)
            live[rid] = c
            n_added += 1
        if sim.busy():
            sim.step()
        for rid in list(live):
            if rid in sim.done:
                c = live.pop(rid)
                convs[c] = (list(sim.reqs[rid].all_token_ids), convs[c][1])
                n_done += 1
                sim.forget(rid)
            elif rnd.random() < a.abort:
                sim.s.finish_requests([rid], RequestStatus.FINISHED_ABORTED)
                live.pop(rid)
                aborted += 1
                sim.forget(rid)
        if sim.step_no and sim.step_no % 50000 == 0:
            log(f"  step {sim.step_no}: added {n_added} done {n_done} aborted {aborted} {sim.usage()} "
                f"{sim.stat}")
        if rnd.random() < a.reset:
            ok = sim.s.reset_prefix_cache()
            if a.verbose:
                log(f"  step {sim.step_no}: reset_prefix_cache -> {ok}")
    log(f"soak: {n_added} requests, {n_done} finished, {aborted} aborted, {sim.stat['steps']} steps, "
        f"{time.time() - t0:.0f} s")
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_churn(a):
    """Conversation A (idle, a.prompt tokens) while conversation B takes a.turns short turns; then A returns."""
    sim = mk(a)
    d, ta = turn(sim, "A1", toks(1, a.prompt), 200)
    show("A turn 1", d, sim)
    d, tb = turn(sim, "B0", toks(2, a.fill_prompt), 100)
    show("B turn 0", d, sim)
    host_b = 0
    for i in range(a.turns):
        d, tb = turn(sim, f"B{i + 1}", tb + toks(500 + i, 150), 100)
        host_b += d.get("ext_now", 0) > 0
        if a.verbose:
            show(f"  B turn {i + 1}", d, sim)
    show(f"B turn {a.turns} (the last of {a.turns}; {host_b} of them came from the host)", d, sim)
    d, ta = turn(sim, "A2", ta + toks(3, 300), 200)
    show("A turn 2 (after B's turns)", d, sim)
    log(f"CHURN: A's return found {d.get('local_seen', 0)} tokens in GPU memory and {d.get('ext_now', 0)} in the host "
        f"store of {d.get('prompt')} (computed {d.get('computed')})")
    if a.expect_return:
        assert d.get("local_seen", 0) + d.get("ext_now", 0) >= d.get("prompt") - B, "A's return was not restored"
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_share(a):
    """Two sessions that share a long system prompt and differ after it; then a request aborted in the middle of a
    long prompt, sent again."""
    sim = mk(a, retention=a.retention)
    system = toks(1, a.prompt)
    d, tx = turn(sim, "X1", system + toks(2, 700), 100)
    show("session X turn 1 (cold)", d, sim)
    d, _ = turn(sim, "Y1", system + toks(3, 700), 100)
    show(f"session Y turn 1 (same first {a.prompt} tokens, X in GPU memory)", d, sim)
    for i in range(a.fill):
        turn(sim, f"F{i}", toks(100 + i, a.fill_prompt), 20)
    d, _ = turn(sim, "Z1", system + toks(4, 700), 100)
    show(f"session Z turn 1 (same first {a.prompt} tokens, X and Y only in the host store)", d, sim)
    longp = toks(9, 150000)
    r = sim.add("L1", longp, max_tokens=50)
    sim.run(until=lambda: r.num_computed_tokens >= 100000)
    sim.s.finish_requests(["L1"], RequestStatus.FINISHED_ABORTED)
    sim.run()
    d, _ = turn(sim, "L2", longp, 50)
    show("a 150,000-token prompt aborted after 100,000 tokens, sent again", d, sim)
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim


def sc_spec(a):
    """Decoding with drafts across block boundaries: conversations whose decode crosses 16,384-token boundaries
    (the state at the boundary saved from a draft column), evicted, restored from the host store, continued."""
    sim = mk(a)
    starts = [B - 300, 2 * B - 5, 3 * B - 2000, 40000, B - 120, 2 * B - 70]
    saved = {}
    for i, p in enumerate(starts):
        d, allt = turn(sim, f"S{i}", toks(700 + i, p), 2000 if i < 4 else 30)
        saved[i] = allt
        show(f"conv {i}: prompt {p}, 2,000 tokens decoded with drafts", d, sim)
    for i in range(a.fill):
        turn(sim, f"F{i}", toks(100 + i, a.fill_prompt), 20)
    for i, p in enumerate(starts):
        extra = 200 if i < 4 else 10                 # the last two: the second turn's tail just below a boundary
        d, allt = turn(sim, f"S{i}b", saved[i] + toks(800 + i, extra), 1500)
        show(f"conv {i}: second turn", d, sim)
    st = sim.stat
    log(f"drafts: {st['drafts']} proposed, {st['accepted']} accepted ({st['accepted'] / max(st['drafts'], 1):.2f}), "
        f"{st['decode_steps']} decode steps, {st['precopy']} pre-copies, {st['aligned_saves']} aligned saves")
    assert st["drafts"] and st["accepted"] < st["drafts"], "no drafts or no rejections"
    log("stats", sim.stat, "boundary", sim.boundary())
    return sim




# ---- capacity with and without per-draft state blocks (--recover) --------------------------------------------------
def held(sim, rid):
    """(attention blocks, state blocks) a request's tables hold now (null entries left out)."""
    try:
        ids = sim.km.get_block_ids(rid)
    except Exception:                                  # noqa: BLE001
        return (0, 0)
    return tuple(sum(1 for b in g if b != sim.null_id) for g in ids)


def pool(sim):
    """(blocks in use by requests, cached and reusable, free and empty) of the usable GPU blocks."""
    bp = sim.km.block_pool
    usable = sim.gpu.shape[0] - 1
    free = bp.get_num_free_blocks()
    cached_free = sum(1 for b in bp.blocks if b.block_hash is not None and b.ref_cnt == 0 and not b.is_null)
    return usable - free, cached_free, free - cached_free


def meets(value, spec):
    """spec "4", "<=3" or ">=1" against an integer"""
    spec = spec.strip()
    if spec.startswith("<="):
        return value <= int(spec[2:])
    if spec.startswith(">="):
        return value >= int(spec[2:])
    return value == int(spec)


def expect(a, running=None, preempt=None, state=None):
    """--expect-running / --expect-preempt / --expect-state as pass conditions"""
    if a.expect_running and running is not None:
        assert meets(running, a.expect_running), f"peak running {running}, expected {a.expect_running}"
    if a.expect_preempt and preempt is not None:
        assert meets(preempt, a.expect_preempt), f"preemptions {preempt}, expected {a.expect_preempt}"
    if a.expect_state and state is not None:
        want = sorted(int(v) for v in a.expect_state.split(","))
        assert sorted(state) == want, f"state blocks held while decoding {sorted(state)}, expected {want}"


def sc_blocks(a):
    """What one request holds, phase by phase: prompt reading, the first decode steps, decoding across 16,384
    boundaries, after it finishes (what stays cached)."""
    sim = mk(a, connector=not a.no_connector, gpu_blocks=a.gpu_blocks)
    r = sim.add("Q", toks(11, a.prompt), max_tokens=a.gen)
    last, rows, peak = None, [], (0, 0)
    while sim.busy():
        sim.step()
        if "Q" not in sim.s.requests:
            break
        h = held(sim, "Q")
        peak = (max(peak[0], h[0]), max(peak[1], h[1]))
        phase = "prompt" if r.num_computed_tokens < a.prompt - 1 else "decode"
        key = (phase, h)
        if key != last:
            rows.append((sim.step_no, phase, r.num_computed_tokens, h, pool(sim)))
            last = key
    for step, phase, comp, h, pl in rows[:60]:
        log(f"  step {step:6d} {phase:6s} computed {comp:7d}: attention {h[0]:2d} state {h[1]} | pool in use "
            f"{pl[0]:2d} "
            f"cached {pl[1]:2d} empty {pl[2]:2d}")
    dec = [h for _, ph, _, h, _ in rows if ph == "decode"]
    steady = collections.Counter(h[1] for h in dec)
    log(f"BLOCKS: prompt {a.prompt} gen {a.gen} drafts {a.drafts} recover {a.recover}: state blocks while decoding "
        f"{dict(steady)} (distinct holdings), peak attention {peak[0]} state {peak[1]}; after the request: pool "
        f"in use / cached / empty = {pool(sim)}")
    log("stats", sim.stat)
    expect(a, state=set(steady))
    return sim


def sc_cap(a):
    """N requests with prompts of a.prompt tokens (each its own text) decoding a.gen tokens together."""
    sim = mk(a, connector=not a.no_connector, gpu_blocks=a.gpu_blocks)
    plist = [int(v) for v in a.plist.split(",") if v] if a.plist else [a.prompt + 64 * i + 7 for i in range(a.n)]
    n = len(plist)
    for i in range(n):
        sim.add(f"R{i}", toks(50 + i, plist[i]), max_tokens=a.gen)
        for _ in range(a.stagger):
            if sim.busy():
                sim.step()
    peak_run = peak_use = 0
    run_steps = collections.Counter()
    first_tok, t_all = {}, None
    c0 = sim.stat["computed"]
    while sim.busy():
        sim.step()
        nr = len(sim.s.running)
        peak_run = max(peak_run, nr)
        run_steps[nr] += 1
        peak_use = max(peak_use, pool(sim)[0])
        for i in range(n):
            rq = sim.reqs[f"R{i}"]
            if f"R{i}" not in first_tok and rq.num_tokens > rq.num_prompt_tokens:
                first_tok[f"R{i}"] = sim.step_no
        if t_all is None and len(first_tok) == n:
            t_all = sim.step_no
    need = sum(sim.info[f"R{i}"]["prompt"] + a.gen for i in range(n))
    comp = sim.stat["computed"] - c0
    pre = [sim.info[f"R{i}"].get("preempt", 0) for i in range(n)]
    for i in range(n):
        d = sim.info[f"R{i}"]
        assert d.get("tokens") == d["prompt"] + a.gen, f"R{i} did not finish with all its tokens"
    acc = sim.stat["accepted"] / max(sim.stat["drafts"], 1)
    log(f"CAP n={n} prompt={a.plist or a.prompt} gen={a.gen} drafts={a.drafts} recover={a.recover} "
        f"blocks={a.gpu_blocks - 1}: "
        f"peak running {peak_run}, preemptions {sum(pre)} {pre}, steps {sim.stat['steps']} "
        f"(by running count {dict(sorted(run_steps.items()))}), all {n} decoding by step {t_all}, "
        f"first tokens at {sorted(first_tok.values())}, forward rows {comp} for {need} tokens "
        f"(x{comp / need:.3f}), host loads {sim.stat['ext_hits']} ({sim.stat['ext_tokens']} tokens), peak blocks in "
        f"use {peak_use}, drafts accepted {acc:.2f}, commits {sim.stat['commits']} "
        f"(boundary {sim.stat['boundary_commits']}, "
        f"to the old block {sim.stat['commit_old_block']})")
    log("stats", sim.stat)
    expect(a, running=peak_run, preempt=sum(pre))
    return sim


def sc_gpqa(a):
    """A GPQA-like load: a.reqs questions, a.conc in flight (a new one starts when one finishes), short prompts,
    output lengths log-normal with the measured median and 90th percentile."""
    import math
    sim = mk(a, connector=not a.no_connector, gpu_blocks=a.gpu_blocks)
    rnd = random.Random(a.seed)
    sigma = math.log(a.p90 / a.med) / 1.2815515655446004
    lens = [max(16, min(a.cap_out, int(rnd.lognormvariate(math.log(a.med), sigma)))) for _ in range(a.reqs)]
    prompts = [int(a.qprompt * rnd.uniform(0.7, 1.3)) for _ in range(a.reqs)]
    live, nxt, done = set(), 0, 0
    peak_run = peak_use = 0
    run_steps = collections.Counter()
    c0 = sim.stat["computed"]
    while nxt < a.reqs or sim.busy():
        while nxt < a.reqs and len(live) < a.conc:
            sim.add(f"q{nxt}", toks(9000 + nxt, prompts[nxt]), max_tokens=lens[nxt])
            live.add(f"q{nxt}")
            nxt += 1
        sim.step()
        nr = len(sim.s.running)
        peak_run = max(peak_run, nr)
        run_steps[nr] += 1
        peak_use = max(peak_use, pool(sim)[0])
        for rid in list(live):
            if rid in sim.done:
                live.discard(rid)
                done += 1
    pre = [sim.info[f"q{i}"].get("preempt", 0) for i in range(a.reqs)]
    need = sum(prompts) + sum(lens)
    comp = sim.stat["computed"] - c0
    srt = sorted(lens)
    log(f"GPQA reqs={a.reqs} conc={a.conc} drafts={a.drafts} recover={a.recover} seed={a.seed}: output tokens median "
        f"{srt[len(srt) // 2]}, p90 {srt[int(len(srt) * 0.9)]}, max {srt[-1]}, over 16,384: "
        f"{sum(1 for x in lens if x > B)}, over 32,768: {sum(1 for x in lens if x > 2 * B)}; preemptions {sum(pre)} "
        f"(requests preempted {sum(1 for x in pre if x)}, most {max(pre)}), peak running {peak_run}, steps by running "
        f"count {dict(sorted(run_steps.items()))}, forward rows {comp} for {need} tokens (x{comp / need:.3f}), peak "
        f"blocks in use {peak_use}, host loads {sim.stat['ext_hits']} ({sim.stat['ext_tokens']} tokens)")
    log("stats", sim.stat)
    expect(a, running=peak_run, preempt=sum(pre))
    return sim


SC = {"blocks": sc_blocks, "cap": sc_cap, "gpqa": sc_gpqa, "share": sc_share, "churn": sc_churn, "basic": sc_basic,
      "salt": sc_salt, "full": sc_full, "preempt": sc_preempt, "edge": sc_edge, "max": sc_max, "soak": sc_soak,
      "spec": sc_spec, "tail": sc_tail}

kvtier = None


def kvtier_on():
    return kvtier is not None


def install(a):
    """kvtier's scheduler-side patches on the image's classes (the server installs them through hook.py)."""
    global kvtier
    sys.path.insert(0, a.engine)
    from k31_engine import kvtier as kt
    import vllm.v1.core.sched.scheduler as sched_mod
    import vllm.v1.simple_kv_offload.manager as mgr_mod
    kt.MIN_STORE = kt.MIN_STORE if a.min_store is None else a.min_store
    kt.MIN_HIT = kt.MIN_HIT if a.min_hit is None else a.min_hit
    kt.DEMOTE = not a.no_demote
    kt.AUTO = a.auto
    kt.LOG_EVERY = 1e9
    if a.audit:
        kt._AUDIT[0] = kt.Audit()
    kt.patch_manager(mgr_mod)
    kt.patch_scheduler(sched_mod)
    if a.no_tail_fix:                 # vLLM's own tail lookup back (to show what the fix changes)
        mgr_mod.SimpleCPUOffloadScheduler._find_fa_partial_tail_source = _ORIG_TAIL[0]
    kvtier = kt


_ORIG_TAIL = [None]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=sorted(SC))
    ap.add_argument("--host-gib", type=float, default=48.0)
    ap.add_argument("--prompt", type=int, default=50000)
    ap.add_argument("--fill", type=int, default=4)
    ap.add_argument("--fill-prompt", type=int, default=90000)
    ap.add_argument("--copy-delay", type=int, default=0)
    ap.add_argument("--async-sched", action="store_true")
    ap.add_argument("--inflight", type=int, default=1, choices=(1, 2))
    ap.add_argument("--drafts", type=int, default=0)
    ap.add_argument("--accept", type=float, default=0.7)
    ap.add_argument("--no-connector", action="store_true")
    ap.add_argument("--lazy", action="store_true")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--convs", type=int, default=12)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--gen", type=int, default=20000)
    ap.add_argument("--spec-blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--abort", type=float, default=0.0)
    ap.add_argument("--reset", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=0, help="soak: stop adding work after this many steps")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--stock", action="store_true", help="without kvtier (the image's connector as it is)")
    ap.add_argument("--engine", default="/engine", help="the folder holding k31_engine")
    ap.add_argument("--min-store", type=int, default=None)
    ap.add_argument("--min-hit", type=int, default=None)
    ap.add_argument("--no-tail-fix", action="store_true")
    ap.add_argument("--no-demote", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--auto", action="store_true", help="automatic mode (K31_KV_HOST_AUTO): a 1-block store is off")
    ap.add_argument("--expect-off", action="store_true", help="nothing may be stored or loaded")
    ap.add_argument("--expect-return", action="store_true", help="churn: A must come back from the host store")
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--retention", type=int, default=0, help="prefix_cache_retention_interval (0 = the default)")
    ap.add_argument("--recover", action="store_true", help="RecoverSSM: one state block, the commit after sampling")
    ap.add_argument("--n", type=int, default=4, help="cap: requests decoding together")
    ap.add_argument("--stagger", type=int, default=0, help="cap: steps between request arrivals")
    ap.add_argument("--plist", default="", help="cap: prompt lengths, one per request (instead of --n / --prompt)")
    ap.add_argument("--gpu-blocks", type=int, default=27)
    ap.add_argument("--reqs", type=int, default=198, help="gpqa: requests")
    ap.add_argument("--med", type=float, default=1785.0, help="gpqa: median output tokens")
    ap.add_argument("--p90", type=float, default=12445.0, help="gpqa: 90th percentile of output tokens")
    ap.add_argument("--cap-out", type=int, default=120000, help="gpqa: largest output")
    ap.add_argument("--qprompt", type=int, default=450, help="gpqa: prompt tokens (+- 30%%)")
    ap.add_argument("--expect-running", default="", help='cap / gpqa: peak running requests, e.g. "4" or "<=3"')
    ap.add_argument("--expect-preempt", default="", help='cap / gpqa: preemptions in all, e.g. "0" or ">=1"')
    ap.add_argument("--expect-state", default="", help='blocks: state blocks held while decoding, e.g. "1,2"')
    a = ap.parse_args()
    if a.recover and not a.drafts:
        ap.error("--recover needs --drafts (vLLM refuses --use-replayssm without drafts)")
    import vllm.v1.simple_kv_offload.manager as _m
    _ORIG_TAIL[0] = _m.SimpleCPUOffloadScheduler._find_fa_partial_tail_source
    if not a.stock:
        install(a)
    t0 = time.time()
    try:
        SC[a.scenario](a)
        if kvtier is not None:
            log("kvtier", kvtier.STATS)
            if a.expect_off:
                assert kvtier.STATS["store_blocks"] == 0 and kvtier.STATS["load_blocks"] == 0, "the store was used"
                log("off: nothing stored or loaded")
            if a.audit:
                assert kvtier.STATS["audit_cross"] == 0, "audit: a block written under another variant"
                assert kvtier.STATS["audit_untagged"] == 0, "audit: untagged blocks"
        log(f"RESULT {a.scenario}: PASS ({time.time() - t0:.0f} s)")
    except AssertionError as e:
        log(f"RESULT {a.scenario}: FAIL: {e}")
        sys.exit(1)

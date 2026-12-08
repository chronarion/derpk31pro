"""GPU test of the KV store's copy path, without a model: bytes after a store to host memory and a load back, through
the image's own worker (vllm.v1.simple_kv_offload.worker.SimpleCPUOffloadWorker: a host pool pinned with
cudaHostRegister, cuMemcpyBatchAsync on two low-priority streams) on a buffer shaped like the server's KV cache
(blocks of 613,941,248 bytes; N_GPU of them, N_HOST in host memory).

It runs twice: the KV buffer allocated with PyTorch's expandable segments off (what the server's allocation context
does, k31_engine/kvtier.py) and inside an expandable segment (the setting the profiles use; run the test with
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True so that this arm is one). Each round fills the blocks with random
bytes, stores them in one batch, compares every host block with torch's own copy of the source, zeroes the GPU blocks,
loads the host blocks back into other GPU blocks in one batch, and compares again. Prints the bytes that differ
(must be 0) and the copy rates.
   python3 test_kvtier_roundtrip.py [n_gpu_blocks=4] [n_host_blocks=6] [rounds=3]      (engine/tests/run_unit.sh)
"""
import contextlib
import sys
import time

import torch

from vllm.device_allocator.alloc_conf import expandable_segments_enabled, non_expandable_allocations
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

BPB = 613_941_248
N_GPU = int(sys.argv[1]) if len(sys.argv) > 1 else 4
N_HOST = int(sys.argv[2]) if len(sys.argv) > 2 else 6
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
dev = torch.device("cuda:0")


def wait(events, what):
    """events: the worker's list of (index, torch.Event), appended by its copy thread."""
    t0 = time.time()
    while not events:
        time.sleep(0.001)
        if time.time() - t0 > 120:
            raise RuntimeError(f"{what}: the copy was not issued within 120 s")
    for _, ev in events:
        ev.synchronize()
    events.clear()


def differ(a, b) -> int:
    return int((a != b).sum().item())


def run(expandable: bool) -> int:
    ctx = contextlib.nullcontext() if expandable else non_expandable_allocations()
    with ctx:
        live = expandable_segments_enabled()
        buf = torch.zeros(N_GPU * BPB, dtype=torch.int8, device=dev)        # as vLLM's allocate_kv_cache does
    view = buf.view(N_GPU, BPB)
    cfg = KVCacheConfig(
        num_blocks=N_GPU,
        kv_cache_tensors=[KVCacheTensor(size=N_GPU * BPB, layers=["attn"], layer_stride=BPB, block_stride=BPB)],
        kv_cache_groups=[KVCacheGroupSpec(["attn"], FullAttentionSpec(block_size=16384, num_kv_heads=1, head_size=1,
                                                                      dtype=torch.float16))])
    w = SimpleCPUOffloadWorker(None, cfg, N_HOST * BPB, num_cpu_blocks=N_HOST)
    t0 = time.time()
    w.register_kv_caches({"attn": view})
    t_pin = time.time() - t0
    host = next(iter(w.cpu_kv_caches.values()))
    assert host.shape[0] == N_HOST and host[0].numel() * host.element_size() == BPB, host.shape
    print(f"expandable={expandable}: allocation with expandable segments {live}; host pool {N_HOST} x {BPB:,} bytes "
          f"pinned in {t_pin:.2f} s", flush=True)
    bad = 0
    gen = torch.Generator(device=dev).manual_seed(17)
    for r in range(ROUNDS):
        for b in range(1, N_GPU):                                            # block 0 is vLLM's null block
            view[b].copy_(torch.randint(-128, 128, (BPB,), dtype=torch.int8, device=dev, generator=gen))
        ref = {b: view[b].cpu() for b in range(1, N_GPU)}                    # reference copies, torch's own path
        src = list(range(1, N_GPU))
        dst = [(r + i) % N_HOST for i in range(len(src))]
        done = torch.Event()
        done.record(torch.cuda.current_stream(dev))
        t0 = time.time()
        w._backend.launch_copy(src, dst, is_store=True, event_idx=2 * r, events_list=w._store_events, wait_event=done)
        wait(w._store_events, "store")
        t_store = time.time() - t0
        for g, c in zip(src, dst):
            bad += differ(host[c], ref[g])
        for b in src:
            view[b].zero_()
        torch.cuda.synchronize()
        back = src[::-1]                                                      # load into other GPU blocks
        t0 = time.time()
        w._backend.launch_copy(dst, back, is_store=False, event_idx=2 * r + 1, events_list=w._load_events)
        wait(w._load_events, "load")
        t_load = time.time() - t0
        for g, b in zip(src, back):
            bad += differ(view[b].cpu(), ref[g])
        gib = len(src) * BPB / 2 ** 30
        print(f"expandable={expandable} round {r}: {len(src)} blocks ({gib:.2f} GiB), store {gib / t_store:.0f} GiB/s, "
              f"load {gib / t_load:.0f} GiB/s (wall, with enqueue), bytes differing so far {bad}", flush=True)
    w._backend.shutdown()
    torch.cuda.cudart().cudaHostUnregister(host.data_ptr())
    del w, view, buf, host
    torch.cuda.empty_cache()
    return bad


if __name__ == "__main__":
    total = 0
    for exp in (False, True):
        total += run(exp)
    print(f"RESULT kvtier roundtrip: {total} bytes differ -> {'PASS' if total == 0 else 'FAIL'}", flush=True)
    sys.exit(0 if total == 0 else 1)

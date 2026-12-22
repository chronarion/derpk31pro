"""K31_KDA_ROWS=1 (the default; docs/decode-kernels.md): the KDA core's and the KDA commit's kernel variant chosen by the
step's rows, not by the verify blocks' room. The room (the records' rows, 1 + DRAFTS) stays the records' stride.

With DRAFTS above 4 the records hold more than 5 rows; taking the variant from them would run the longer form in every
step, also where a request verifies 5 rows or fewer. Here each KDA metadata the builder makes carries its step's bound:
CommonAttentionMetadata.max_query_len, the step's longest query (a decode step: the most rows a request verifies), or at
a CUDA graph's capture the length that graph replays (vLLM's own promise: a uniform decode graph is replayed only by
steps of its rows). The core launches the variant of max(bound, 5) rows and the commit folds with the same, both capped
by the room. A kernel handles any rows up to its variant's (it clamps above it), so the bound must never be below a
request's rows; with no bound (a metadata made elsewhere) the room is taken. At DRAFTS=4 (a room of 5) nothing changes.

The commit learns the bound from the metadata whose commit_recoverssm_state calls it (vLLM's postprocess, eager)."""
import os
import sys

ON = os.environ.get("K31_KDA_ROWS", "1") == "1"
FLOOR = 5                    # (steps of this many rows or fewer take the 5-row variants)
_LOG = lambda m: sys.stderr.write(f"K31 {m}\n")      # noqa: E731
_S: dict = {"commit": None, "n": 0}


def q_for(room: int, rows) -> int:
    """The rows of the kernel variant for a step whose requests verify at most `rows` rows each, in verify blocks of `room`
    rows: the room when the bound is off or unknown."""
    if not ON or rows is None or int(rows) < 1:
        return room
    return min(room, max(int(rows), FLOOR))


def rows_of(m):
    """The step's bound that KDA metadata m carries (see patch), or None."""
    return getattr(m, "_k31_rows", None)


def commit_rows():
    """The bound of the metadata whose commit is running now, or None (outside a commit, or no bound)."""
    return _S["commit"]


def patch(module) -> None:
    """module: vllm.models.kimi_k3.nvidia.kda_metadata. Its builder's metadata carries the step's bound (_k31_rows), and
    its commit_recoverssm_state makes that bound the running commit's."""
    if not ON:
        return
    bcls, mcls = module.KimiK3KDAMetadataBuilder, module.KimiK3KDAMetadata
    orig_build = bcls.build
    if getattr(orig_build, "_k31_rows", False):
        return

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        meta = orig_build(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
        mq = getattr(common_attn_metadata, "max_query_len", None)
        try:
            object.__setattr__(meta, "_k31_rows", int(mq) if mq is not None else None)
        except (AttributeError, TypeError, ValueError):
            pass                                     # (no bound: the room, as before)
        return meta

    build._k31_rows = True
    bcls.build = build
    orig_commit = mcls.commit_recoverssm_state

    def commit_recoverssm_state(self, *args, **kwargs):
        _S["commit"] = getattr(self, "_k31_rows", None)
        try:
            return orig_commit(self, *args, **kwargs)
        finally:
            _S["commit"] = None

    commit_recoverssm_state._k31_rows = True
    mcls.commit_recoverssm_state = commit_recoverssm_state
    _LOG(f"K31_KDA_ROWS: the KDA core's and commit's variant by the step's rows (at least {FLOOR}), the room their stride")

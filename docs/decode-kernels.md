# The decode step's own kernels

Status: on in the profiles with the RTX since 2.0 (`fast.env`; `default`, `quality` and `quality8` start from it), off in those
without it, where they are not measured. Each kernel's unit test passes on the GB300 (12-22), and the README's "What 2.0
measured" has the service's numbers with all of them on. [meas] = measured, [est] = an estimate. The kernels come from derpk31duo, the same model on two DGX Stations, where they are served (the sparse-attention layers' in
another form there: each station computes half of the heads).

One conversation's decode step (4 drafted tokens) takes 32.7 ms in `default` and 24.6 ms in `fast` [meas, 1.13]. Five parts of it now
run in fewer, shorter kernels, or beside other work instead of in front of it. None of them changes which experts serve a token.

| Switch | What it does | The numbers it gives | ms a step [est] |
|---|---|---|---|
| `K31_KDA_CORE=1` | a linear-attention layer's work between its two large projections: one kernel instead of four | the same products, added in another order | -0.74 |
| `K31_DSA_CHAIN=1` | a sparse-attention layer finds the positions to read while it prepares the query that reads them; each side in one kernel | almost the same (below) | -0.65 |
| `K31_COMMIT_CUDA=1` | after sampling, the linear-attention states move to the accepted tokens in one kernel instead of two | the last bits of FP32 (1e-7) | -0.12 to -0.2 |
| `K31_RES_STREAM=2` with `K31_MERGE_FAST=1`, `K31_MERGE_BLOCKS=152`, `K31_EXTRACT_BLOCKS=152` | experts that move into or out of GPU memory are unpacked and packed beside the output layer, the sampler and the drafter instead of before them | the same bits | -0.1 to -0.23 |
| `K31_DRAFT_CAND=1` | the drafter's last stage looks at the 5,120 likeliest tokens instead of all 163,840 | another token can be drafted; what the answers are drawn from stays exact | -0.13 to -0.18 |

Two more changes of 2.0 have their own place: MegaMoE's trims ([mm-decode-trim.md](mm-decode-trim.md)) and, in `default` and `quality8`,
the copies from CPU memory by layer (the last section here).

## The linear-attention layers (`K31_KDA_CORE`)

69 of the 93 layers. Between the input and the output projection a decode step ran four kernels: a projection of the forget
gate, a short convolution, the state's update for each drafted token, and the gated norm. `csrc/kdacore.cu` does all four on
one block a head, so a head's values stay in shared memory. 79.2 -> 67.7 us a layer [meas, derpk31duo's unit].

It takes the forwards whose rows are all decode rows. Prompts, steps that mix a prompt with decode rows, and layers whose parts
differ from the served ones run vLLM's kernels, and the log says so once. `K31_KDA_ROWS=0` picks the kernel's variant by
`DRAFTS` instead of by the step's own rows (a difference only above 4 drafts).

## The states' commit (`K31_COMMIT_CUDA`)

vLLM folds the accepted tokens into each head's state in one kernel and moves the convolutions' last inputs in another, 36,432
small programs together. `csrc/kdacommit.cu` does both in one kernel of one block a multiprocessor: 297.6 -> 175.7 us [meas,
derpk31duo's unit]. It runs on the same stream at the same place, so whatever reads the states afterwards, the KV store in CPU
memory among them, sees them when it did before. The control file can turn it off while the service runs (`flags.py`).

## The sparse-attention layers (`K31_DSA_CHAIN`)

24 layers read only 2,048 positions of the conversation: an index scores all of them and picks. The index needs only the first
small projection of the layer, but its steps ran in line with the query's, about 20 kernels one after another. `dsachain.py` runs two
lines that meet at the attention:

- the index: one kernel (`csrc/dsaq.cu`) for its query and the new tokens' index keys, then vLLM's own fused scorer and top-k;
- the query: one kernel (`csrc/dsaq.cu`) up to the FP8 query and the new tokens' keys in the KV cache;
- then FlashInfer's attention as before, and the values' last projection with the output gate in one of vLLM's kernels.

The output gate's own projection holds 96 of the 152 multiprocessors while it runs, so the scorer and the attention are told to use
56 (`K31_DSA_SCORE_SMS`, `K31_DSA_ATTN_SMS`; the attention in steps of up to 6 rows): then all three run at once.

| us a layer, one conversation [meas, the unit] | 1,500 tokens | 20,000 | 100,000 | 262,000 | 1,048,500 |
|---|---|---|---|---|---|
| before | 103.2 | 115.1 | 115.6 | 131.8 | 280.1 |
| with the chain | 74.9 | 83.7 | 93.4 | 111.2 | 254.0 |

What changes in the numbers: the two new kernels give the bits of the kernels they replace. The index's two small projections are
int8 now (they were FP8 and BF16), so past 2,048 tokens the last few of the 2,048 positions picked can differ. FlashInfer's attention
scales its 8-bit weights in parts of a row's positions; on 56 processors a row has fewer parts, so they round in other groups (about
1% of the attention's output between two other counts of parts [meas, derpk31duo's unit]; `K31_DSA_ATTN_SMS=0` keeps 1.13's). The gate
rounds once instead of twice. In the service 394 MiB less GPU memory is free with the chain [meas]: FlashInfer's workspace, which it needs before the graphs are captured.

It takes decode steps in which every conversation brings the same number of rows, up to 20 (`K31_DSA_CHAIN_ROWS`, at most 24). Prompts,
mixed steps and `KV_FORMAT=fp8i4` keep 1.13's path.

## The residency's merges (`K31_RES_STREAM=2`)

While a conversation runs, about 16 experts a step move into GPU memory and as many leave it. Unpacking and packing them took 279 us
between the model's forward and the output layer, with nothing beside it [meas]. On a stream of their own they run beside the output layer, the
sampler and the drafter, which read no expert; only the model's next forward waits for them. With 1,216 blocks a kernel they would
hold every multiprocessor, so they take 152, and `K31_MERGE_FAST` has four loads of each record under way at a time instead of one (10.7
instead of 17.4 us a record [meas, derpk31duo's unit]).

## The drafter's last stage (`K31_DRAFT_CAND`)

For each of the 4 drafted tokens the drafter adds a correction that depends on the token before it, over the whole vocabulary, then
masks and samples. `csrc/draftcand.cu` first keeps the 16 likeliest tokens of every 512 (5,120 of 163,840) for all 4 positions and does the
rest on those: 222.8 -> 40.2 us, with top-p 256.7 -> 58.4 [meas, derpk31duo's unit]. The model checks a drafted token against the
probabilities it was drawn with, so the answers follow the same distribution; a token outside the 5,120 is never drafted, only
answered. It serves `DRAFTS=4` and up to 8 conversations; otherwise vLLM's loop runs, and the log says why. `K31_DRAFT_CAND=2` drafts
the old way and logs how many of its tokens were among the candidates.

## The copies from CPU memory, by layer

In `default` and `quality8`, a pick whose expert is not in GPU memory can be copied from CPU memory for the step. 1.13 did so for ranks
0-7 in every layer, at most 6 a call: about 244 copies of 8.5 MB a step, 18% of it [est], and 42% of them in layers 12-35, where a missing
pick changes the answer least ([sensitivity](sensitivity)). `policy-stage-layers.json` spends them by layer: ranks 0-2 and at most 4 a call
in layers 12-35, ranks 0-3 in layers 1-11 and 61-71, ranks 0-7 elsewhere, up to 16 a call outside 12-35. About 165 copies a step:
-2.1 ms, with the KLD on fixed text about 0.6% higher [est].

## Switching them

Set a switch in `config.env` or in front of `k31.sh up`. Everything off gives 1.13's decode step:

```
K31_KDA_CORE=0 K31_DSA_CHAIN=0 K31_COMMIT_CUDA=0 K31_DRAFT_CAND=0 K31_MM_K2=0
K31_RES_STREAM=0 K31_MERGE_FAST=0 K31_MERGE_BLOCKS=1216 K31_EXTRACT_BLOCKS=1216
K31_POLICY=/engine/profiles/policy-stage8.json          (default and quality8; in front of k31.sh up)
```

Without the RTX, the same switches with 1 (and `K31_RES_STREAM=2`, 152 blocks) in front of `k31.sh up` turn them on.

`./build.sh` builds four new libraries (`libkdacore.so`, `libdsaq.so`, `libkdacommit.so`, `libdraftcand.so`); a tree built before 2.0 says at the
start which one is missing.

## Checks

- Without a GPU, in the vLLM image: `test_kda_core_cpu.py`, `test_kda_commit_cpu.py`, `test_kda_rows_cpu.py`, `test_draftcand_cpu.py`,
  `test_dsa_chain_cpu.py`, `test_res_stream_cpu.py`, and `test_k31sh_decode.sh` for the profiles and every switch.
- On the GB300, a few minutes each (`engine/tests/run_unit.sh`): `test_kda_core.py`, `test_kda_commit.py`, `test_draftcand.py`,
  `test_merge_fast.py`, `test_dsa_chain.py`: each kernel against those it replaces, eager and from CUDA graphs, and its time.

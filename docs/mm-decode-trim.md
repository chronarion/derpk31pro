# The experts' program, trimmed for answer steps

Status: `K31_MM_K2`, `K31_MM_K2D` and `K31_MM_LEAN` are on in the profiles with the RTX since 2.0 (`fast.env`; `default`, `quality` and
`quality8` start from it) and off in those without it, where they are not measured; `K31_MM_GATE_LATE` is off everywhere. The CPU
checks pass, and on the GB300 every output byte is the untrimmed build's (12-22, `tests/fork/run_mm_bytes.sh`). The headers are derpk31duo's, byte for byte, where the first two builds are served
since its 1.9. [meas] = measured, [est] = an estimate.

The experts that stay exact are computed by MegaMoE, a kernel that DeepGEMM compiles for each layer. In an answer step (5 to 40
rows) a call computes 12 to 31 experts, so what it does before its first and after its last expert counts. Four switches
change that; all keep the answers bit for bit, since each expert's arithmetic and the order of the sums stay as they were:

| Switch | What it does |
|---|---|
| `K31_MM_K2=1` | no pair of multiprocessors waits for the others' first task in a call of 10 experts or more; the walk over a layer's experts in a few reductions instead of one loop over all of them; no wait for a flag before the final sum |
| `K31_MM_K2D=1` (with `K31_MM_K2=1`) | a quarter less code on the way of an answer step's call: it runs cold every time, since a layer's other kernels push it out of the instruction caches |
| `K31_MM_LEAN=1` (with `K31_MM_K2D=1`) | the call starts without the trips to GPU memory that it does not need here, and asks for the others together |
| `K31_MM_GATE_LATE=1` (with `K31_MM_K2D=1`) | in a call of under 10 experts, the pairs of multiprocessors do not wait for the one whose SM the RTX's request still holds |

Each is a build of its own (`engine/overlay/megamoe_k31_k2`, `megamoe_k31_k2d`, and copies of the latter with a line in front under
`STATE`), so the first start with one compiles about 550 kernels, one for each layer and size of call: 15 to 20 minutes more. `engine/overlay/make_k2.py` and `make_k2d.py`
write the headers and say what every edit does. A prompt piece of more than a few hundred rows runs the K2 build's code whichever of
the last three is on.

## What they are worth

- **MegaMoE alone**, code and L2 cold, microseconds a call [meas, derpk31duo's units]: at 232 experts a layer 21.6 + 2.37 an expert
  as served here, 15.4 + 2.58 with K2, about 14 + 2.55 with K2D; at 506 experts a layer 57.3 + 1.28 against 17.1 + 2.63.
- **In a service on one station** (derpk31duo's engine without its partner, 12-10): 41.40 answer steps a second with K2 against 40.95,
  +1.1%, 0.27 ms less a step [meas].
- **Here**, from this service's own traces: in `fast` MegaMoE takes 58 us a layer in layers 1-35 and 85 in 36-92, about 12 and 23
  experts, and in four calls of five the shared experts' kernel holds many of its multiprocessors for its first 11-12 us, which is
  what K2 stops the others from waiting for. In `default` it takes 72 and 97 us, about 21 and 31 experts, and starts after the copies
  from Grace memory, when the GPU is mostly free, so K2 gives less there [meas: the times; est: the experts].

| | `fast`, ms a step | `default`, ms a step |
|---|---|---|
| K2 | -0.27 [meas, as above] | -0.05 to -0.1 [est] |
| K2D on top | about -0.1 [est] | -0.15 to -0.2 [est] |
| the lean start on top | -0.04 to -0.14 [est] | -0.07 to -0.23 [est] |
| all three | **-0.4 to -0.5, +1.7 to +2.1% steps a second** [est] | **-0.3 to -0.5, +0.9 to +1.5%** [est] |

**The late gate does not matter here.** A call waits only under 10 experts, which are rare in `fast` (a fifth or so of the calls of
layers 1-35 [est]) and almost absent in `default`, and there the shared experts' kernel lets its multiprocessors go only 1-2 us
before the RTX's request does [meas]: at most 0.01 ms a step [est]. It is meant for derpk31duo, where each station computes half of
the experts and the request alone is late.

## Switching them

Each is built on the one before, so turning one off turns off what the profile puts on top of it: `K31_MM_LEAN=0` leaves K2D,
`K31_MM_K2D=0` leaves K2, and `K31_MM_K2=0` alone gives 1.13's headers. Asking for another build (`K31_MM_ALLT=1`, `K31_MM_FEW_COMBINE=1`,
`MEGAMOE_FORK=`) turns off all three. Set them in `config.env` or in front of `k31.sh up`; without the RTX,
`K31_MM_K2=1 K31_MM_K2D=1 K31_MM_LEAN=1` in front of `k31.sh up` turns them on. `k31.sh` names the build it serves ("MegaMoE: the K2D build
(DRP_K2D 2, DRP_LEAN 15) from ...") and what stepped aside, and refuses what does not go together when the environment itself asks
for it. Before the release that turns them on: the output bytes on a GPU, `engine/tests/fork/run_mm_bytes.sh OUT` on an idle GB300
(about 5 minutes: 174, 223 and 506 experts a layer, every call of 1 to 64 rows as the answer steps' graphs and the prompt path
launch it, and pieces of up to 4,096 rows, against 1.13's headers), then an A/B with the panel's cells.

## Checks

`engine/tests/test_mm_k2_cpu.py`, `test_mm_k2d_cpu.py`, `test_mm_gate_cpu.py` (in the vLLM image, no GPU): without their marked blocks
the headers are the served ones byte for byte; with the switches off, and in every prompt build, the compiled code is unchanged;
models of the task claims find every task run once and no deadlock; `test_k31sh_mm_k2.sh`, `test_k31sh_mm_k2d.sh`: what the launcher
mounts and refuses.

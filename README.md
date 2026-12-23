# derpk31pro

Kimi K3.1 Pro on a single DGX Station GB300, as close to the official model as GPQA Diamond can tell: 186.3 of 198
answered right (average of three runs; Moonshot reports 94.2%, 186.5 of 198), at about 90 tokens per second for one
conversation and 138 for four at once, reading prompts at 3,800 to 4,100 tokens per second. A `fast` profile trades
some of that closeness for about 111 tokens per second.

**New in 2.0.1:** the RTX PRO 6000 rests while nothing is being answered.

- The program on the RTX that computes its experts used to look for work without a pause, so the card of an idle station
  ran at 100% and drew about 114 W. Now it stops after 30 seconds without a request being worked on, and the card goes
  down to about 15 W. The next request starts it again, and its first words come as fast as without the rest. Answers and
  speeds are 2.0's.
- Contributed by [cclee](https://github.com/cclee) (pull request
  [#3](https://github.com/chronarion/derpk31pro/pull/3)). `K31_BAND_IDLE_S=0` turns it off.

**Upgrading from 2.0:** pull and restart. Nothing to build or download.

**New in 2.0:** `default` answers 19% faster, as close to the official model as before; `fast` gains 11%.

- **Copies where they count** (`default`): when a token needs an expert that is not in GPU memory, the GB300 can copy it
  in from CPU memory for that step. Up to 1.13 every layer did this alike, about 240 copies a step, and 42% of them went to
  the 24 layers where a missing expert changes the answer least. 2.0 spends them by layer: fewer there, more where they
  matter, about a third fewer in all ([Policies](#policies)).
- **Shorter answer steps** (`default` and `fast`): five parts of a step now run in fewer and shorter GPU programs, or beside
  other work instead of in front of it ([how](docs/decode-kernels.md)), and the program that computes the experts starts
  with less waiting ([how](docs/mm-decode-trim.md)). None of this changes which experts serve a token.
- **Measured** on one DGX Station, `default`, 1.13 and 2.0 in turn, two starts each: 36.1 / 48.4 / 55.9 engine steps
  a second at 1 / 2 / 4 conversations against 30.4 / 41.2 / 49.9; KLD on fixed text 0.0384 against 0.0387, over long
  prompts 0.0449 against 0.0444; prompts read as fast as before. The profiles without the RTX keep 1.13's settings.

**Upgrading from 1.13:** pull, run `./build.sh` once more (2.0 has new GPU programs; without them the start stops and says so)
and restart. Nothing to download. The first start compiles the experts' program anew, for every layer and length of prompt,
and takes 15 to 20 minutes longer, once. One line of settings brings back 1.13's answer step
([Switching them](docs/decode-kernels.md#switching-them)).

**New in 1.13:** a conversation's next turn starts sooner.

- **Next turns** (`default` and `fast`): the last 1-64 tokens of a prompt are now read with its last chunk, and the
  state the next turn picks up from is saved from inside that chunk, instead of reading those tokens in a step of their
  own ([Conversations that come back](#conversations-that-come-back)). On nine public agent sessions replayed turn by
  turn on `default`, a next turn's first token came 0.51 s sooner on average (1.68 s against 2.20 and 2.16 s for two
  starts without it the same day); follow-ups of 2,048 and 10,000 new tokens on a 13K-token conversation about 1.0 and
  0.8 s sooner; closeness and decoding as before.
- Before 1.13, raising `DRAFTS` (or `MAX_SEQS`) above the profiles' values could quietly send short prompts through a
  less exact path. 1.13 caps vLLM's captured graphs so that cannot happen, and refuses settings that would reach it; the
  profiles' own settings do not change.

`K31_PROMPT_FOLD=0` brings back 1.12's behaviour.

Notes on earlier versions are in the [release notes](https://github.com/chronarion/derpk31pro/releases).

## What is derpk31pro

Kimi K3.1 Pro is a very large mixture-of-experts model: the official checkpoint is 1.56 TB, and every token is
computed by 16 of 896 experts in each of its 92 expert layers. A DGX Station GB300 has 252 GB of GPU memory, so most
of the model cannot sit on the GPU.

derpk31pro serves the model from one DGX Station anyway, by keeping each expert where it is cheapest to use:

- **GPU memory** holds about 9,400 experts in their official form: the ones the conversation uses most. Which ones
  changes as the conversation goes; experts move in from the drive in the background.
- **The RTX PRO 6000** (the Station's second card) holds about 11,000 more experts in a compact 2-bit form and computes
  them at the same time as the GB300 computes its own.
- **The CPU's memory** holds about 42,000 experts in 2-bit form. When a token needs one of them, the GB300 copies it
  in for that step.
- **Everything else is a trade we measure.** Not every pick matters equally: some layers barely notice when an
  expert is approximated, others carry the error forward, and a token's strongest picks carry most of its weight.
  derpk31pro's philosophy is to profile the impact of every shortcut, layer by layer and pick by pick, and to write
  the result down as a policy: which picks are computed on the RTX, which are copied in from CPU memory, and which get
  the expert's average output instead. Policies sit at different points between speed and closeness; several are
  included, and you can write your own (see [Policies](#policies)).

Everything is fed from one 4 TB NVMe drive. The engine runs inside vLLM's `kimi-k31` image and is built around
MegaMoE, the expert kernel from DeepGEMM, which computes a whole expert layer in one launch.

## How fast and how close

| profile | decode, 1 / 2 / 4 conversations at once | reading a prompt (32K / 128K tokens) | GPQA Diamond (198 questions) |
|---|---|---|---|
| `default` (GB300 + RTX PRO 6000) | 89.9 / 117.7 / 137.5 tokens/s (2.0) | 3,823 / 4,054 tokens/s (2.0) | 186.3 (runs: 186, 185, 188; 1.0) |
| `nortx` (GB300 alone) | 72.0 / 86.4 / 108.9 tokens/s (1.3) | 3,822 / 4,100 tokens/s (1.3) | 183 (one run of 1.1; 1.0: 187.0, runs 188, 186); 1.2: 3 of 3 long-reasoning spot checks |
| `fast` (GB300 + RTX PRO 6000) | 111.1 / 158.0 / 191.3 tokens/s (2.0) | 3,806 / 4,047 tokens/s (2.0) | 188 (one run of 1.5) |
| `fast-nortx` (GB300 alone) | 88.3 / not measured / not measured (before 1.4) | 2,246 / 2,215 tokens/s (before 1.4) | not measured |

Every profile serves up to four conversations of up to 262,144 tokens each (a 260,000-token prompt reads at over
3,300 tokens/s with 1.1's prompt path on `nortx`, which `fast` and `fast-nortx` also use since 1.4; at about 2,000
with the settings `fast` had before).

| how close (lower is closer; top-1 agreement and top 3: higher) | writing its own answers: distance from the official model, 1 / 4 conversations at once | near-impossible tokens per 1,000 (4 at once) | confident mistakes per 1,000 (4 at once) | long answers stuck in a loop (4 at once) | KLD on fixed text, 32 / 512 samples (1 at a time) | top-1 agreement on that text, 32 / 512 samples | in the official model's top 3, 32 / 512 samples |
|---|---|---|---|---|---|---|---|
| `default` | 0.082 / 0.094 | 1.24 | 0.66 | 0 of 72 | 0.0384 (2.0; 1.13 the same night: 0.0387) / not measured yet, expected below `fast`'s 0.0619 | 94.6% (2.0; 1.13 the same night: 94.7%) / not measured yet | 99.5% (2.0; 1.13 the same night: 99.5%) / not measured yet |
| `nortx` | 0.109 / 0.122 | 2.06 | 0.99 | 0 of 72 | 0.0598 (1.0: 0.0616) / not measured yet, expected below `fast-nortx`'s 0.0756 | 93.1% (1.0: 92.9%) / not measured yet | 99.1% / not measured yet |
| `fast` | 0.101 / 0.105 (science questions only) | 1.90 (science questions only) | not measured | not measured | 0.0896 / 0.0619 | 91.4% / 90.8% | 98.6% / 98.8% |
| `fast-nortx` | 0.118 / 0.121 (science questions only) | 2.39 (science questions only) | not measured | not measured | 0.1006 / 0.0756 | 90.8% / 89.8% | 98.3% / 98.5% |
| the official model, for scale | 0.003 | under 0.01 on science questions, up to 0.8 on chat | 0 | | 0 / 0 | 100% / 100% | 100% / 100% |

- **What 2.0.1 measured** (12-22, `default`, on one DGX Station, one start as a user makes it). After an answer the RTX drew
  about 114 W for 30 seconds, while its program looked for more work, and 90 W once that had stopped; some 15 seconds later
  the card went to its low-power state: 21 W 55 seconds after the answer, 15 W after two minutes. The first words of a short
  request came after 167 ms when it followed 70 seconds of rest, 176 ms when the same kind of request was sent again at
  once, and 158 ms another 31 seconds later (medians of five); in these requests' 41,000 calls to the RTX, no answer came
  late. Right after a rest, order_check with four conversations at once: 96 of 96 answers consistent. Engine steps a
  second at 1 / 4 conversations: 37.29 / 55.55 (2.0 as released: 36.47 / 55.56).
- **What 2.0 measured** (12-22, on one DGX Station). `default`, in this order: 1.13, 2.0, 2.0, 1.13, the KLD harness
  as in 1.13. Engine steps a second at 1 / 2 / 4 conversations: 36.07 / 48.39 / 55.89 against 30.37 / 41.17 / 49.94
  (per start three 60-second runs at 1, one at 2, two at 4). KLD on fixed text 0.0387 and 0.0381 against 0.0386 and
  0.0388; over the last 4,097 tokens of six long prompts 0.0444 and 0.0454 against 0.0434 and 0.0453. Prompts of 32K
  / 128K tokens 3,820 / 4,042 tokens/s against 3,822 / 4,048 (without 2.0's first 128K prompt, which came before the
  start compiled every length: it waited 29 s for that). Then the release as a user starts it: the table's speeds;
  `fast` 45.15 / 62.89 / 76.32 engine steps a second against 1.13's 40.62 / 59.16 / 72.57 (12-17); order_check 24 of
  24 answers consistent with one conversation at a time and 96 of 96 with four at once; GSM8K, 16 questions four at
  once, 15 right; 6,260 MiB of GPU memory free at a prompt chunk's peak. With `CONTEXT=1M`: codes hidden at 10%, 50%
  and 90% of prompts of 256K and 1M tokens were all found, answers after them at 31.8 and 28.2 engine steps a second
  (1.10: 27.8 and 27.7), at least 1,873 MiB free. With `VISION=1`: all ten image requests right.
- **What 1.13 measured** (12-17, `default`, on one DGX Station, the KLD harness as in 1.12, one start each in this
  order: without the fold, with it, without it again). Next turns of nine public agent sessions (108 turns, one at a
  time): first token 1.68 s on average against 2.20 and 2.16 (median 1.47 against 2.11 and 2.07); those whose prompt
  ended 17 to 64 tokens past a 64-token boundary 1.69 s against 2.29, the others 1.63 against 1.61. Follow-ups on a
  13K-token conversation, 128 / 2,048 / 10,000 new tokens: 3.02 / 1.60 / 2.97 s against 1.59 / 2.63 / 3.82 and 1.55 /
  2.58 / 3.79 (the first 128-token follow-up with the fold included a one-time GPU kernel build of about 3 s for a chunk
  size this machine had not run before, which the starts without the fold paid elsewhere; the second read 1.30 s
  against 1.47 and 1.46). Prompts of 23K to 35K tokens 3,553 tokens/s against 3,512 and 3,506. KLD on fixed text
  0.0379 against 0.0388; over the last 4,097 tokens of six long prompts 0.0440 against 0.0450 and 0.0451 (the rows
  inside the prompts 0.0579 against 0.0587 and 0.0584). Engine steps a second at 1 / 4 conversations 30.34 / 50.64
  against 30.67 / 48.59. The GPU memory left at a prompt chunk's peak 6,920 MiB against 6,804 and 6,804. A 20K-token
  conversation pushed out of GPU memory came back from CPU memory to the same place with the fold as without it
  (24,640 tokens against 24,640).

<details>
<summary>What earlier versions measured</summary>

- **What 1.12 measured** (12-15, on one DGX Station, the KLD harness as in 1.11, one start each in this order: `default`
  as 1.11, with prompt promotions by price, as 1.11 again). Prompt promotions by price, on `default`: over the last
  4,097 tokens of six long prompts 0.0432 against 0.0457 and 0.0456 (0.0024 lower; the two starts without it differed by
  0.0001), on the rows inside the prompts 0.0564 against 0.0597 and 0.0585 (0.0027 lower; 0.0012), on the decoded rows
  0.0325 against 0.0343 and 0.0352. KLD on fixed text, where each prompt is one chunk and nothing changes: 0.0392
  against 0.0387 and 0.0390. Engine steps a second at 1 / 2 / 4 conversations 30.83 / 40.83 / 49.68 against 30.53 /
  41.33 / 49.25 and 30.32 / 40.69 / 48.86 (one 60-second run at 1 and 2, three at 4); prompts of 32K / 128K tokens 3,750
  / 4,036 tokens/s against 3,760 / 4,052 and 3,738 / 4,037. The change holds nothing more in GPU memory.
- **What 1.11 measured** (12-15, `default`, on the same station as 1.9's measurement, the KLD harness as there): two
  starts with the input projections rounded at start-up, as in 1.10.1, and one start with 1.11's folder between them.
  KLD on fixed text 0.0409 and 0.0406 without it, 0.0393 with it (0.0014 lower, 3.6%; the two starts without it
  differed by 0.0003); over the last 4,097 tokens of the six long prompts 0.0494 and 0.0473 against 0.0456 (0.0028
  lower; 0.0035 on the rows inside the prompts, 0.0021 on the decoded rows). Engine steps a second at 1 / 2 / 4
  conversations: 30.87 / 41.07 / 47.94 with it, 30.65 / 40.29 / 49.38 and 30.55 / 40.77 / 51.46 without, one
  60-second run each: within the starts' own spread. The engine read and checked the 13 GB folder while the model
  loaded; the load waited 0.3 s for it.
- **What 1.10 measured** (12-12, `default`, on the same station as 1.9's measurement): the long-conversation options, in
  [Long conversations](#long-conversations-up-to-1m-tokens-off-by-default). With `CONTEXT` unset the engine starts with the same
  commands as in 1.9 (`engine/tests/test_k31sh_context.sh` checks that) and served as the base: one conversation at
  30.3 steps a second, 77 tokens a second.
- **What 1.9 measured** (12-12, `default`, on a DGX Station whose record store sat on its RAID1 root drive, two
  Micron 4600: the engine read 9.8 to 10.3 GB/s from it while decoding, as from the SN8100 the other numbers used):
  KLD on fixed text 0.0418 (32 sequences, generated rows; top-1 agreement 94.43%), and over the last 4,097 tokens of
  six 32,768-token sequences 0.0465 (0.0356 on the decoded rows, 0.0599 on the generated rows inside the prompts),
  with the KLD harness run as [derpk31duo](https://github.com/chronarion/derpk31duo) runs it, so the two projects'
  numbers compare. The same engine without 1.9's fix, in the same session: 0.0408 and 0.0481, no measurable
  difference (paired over the 32 sequences, 1.024 times, 95% interval 0.967 to 1.096). 1.8 read 0.0452 when it was
  released (11-21, on the SN8100); with 1.8's code reading 0.0408 here, the difference comes from the session, not the
  fix. Images: see [Images](#images-off-by-default). Speed was not measured again: 1.9 changes nothing on the text
  path.
- **What 1.7 re-measured** (1.7 alone; its cost against 1.6 is the development measurement in [Room for several long
  conversations](#room-for-several-long-conversations)): `default` decodes 76.4 / 108.8 / 131.4 tokens/s at 1 / 2 / 4
  conversations (32.83 / 43.94 / 52.85 engine steps per second, 2 runs each) and reads prompts at 3,830 / 4,066 tokens/s
  at 32K / 128K; `fast` decodes 102.9 / 147.3 / 202.1 tokens/s (42.52 / 61.20 / 81.05 engine steps per second, 2 runs
  each). Four 60K-token prompts with 2,000 tokens each, sent together: all four answer together, none restarted; one
  short conversation holds 2 of the 26 blocks. order_check: 24 of 24 answers consistent with one conversation at a time,
  96 of 96 with four at once; GSM8K, 16 questions four at once: 15 of 16 right; the KV store's digests: 5 of 5 blocks
  copied back equal to their copies. `nortx` and `fast-nortx` started with RecoverSSM and the store on and answered two
  short questions right.
- **What 1.5 re-measured:** `fast` against 1.4 on lil-bench in the same hour, one run each: decode 102.2 / 158.0
  / 209.8 tokens/s at 1 / 2 / 4 conversations (1.4: 106.8 / 141.2 / 183.0; 42.31 engine steps per
  second with one conversation, 1.4: 42.44), prompts 3,821 / 4,049 tokens/s at 32K / 128K (1.4: 3,906
  / 4,080). `default`, one run on 1.5: decode 82.1 / 110.5 / 136.7 tokens/s at 1 / 2 / 4 conversations (1.3:
  74.6 / 94.0 / 110.6), prompts 3,833 / 4,019 tokens/s at 32K / 128K (1.3: 3,231 / 3,709). `fast` on GPQA Diamond,
  one run of 1.5: 188 of 198 (no answer ran out of room; half the answers took under 1,785 tokens).
- **What 1.4 re-measured:** `fast` against 1.3 on lil-bench in the same hour, one run each: decode 101.9 /
  139.3 / 181.4 tokens/s at 1 / 2 / 4 conversations (1.3: 105.4 / 141.8 / 175.7; 42.00 engine steps per
  second against 41.38 for one conversation), prompts 3,775 / 3,990 tokens/s at 32K / 128K (1.3: 2,246 /
  2,371).
  `default`, `nortx` and `fast-nortx` each started and answered two short questions right.
  Their speed and closeness numbers are 1.3's. The decode changes were checked bit for bit: the int8 launches against
  1.3's eight-row launches on every shape the engine uses, at 1 to 40 rows, inside CUDA graphs
  (`engine/tests/test_i8_rows.py`), and the GB300's new expansion of the 2-bit codes byte for byte against the table it
  replaces (`engine/tests/test_stager2.py`). The prompt change was checked for closeness on the 32 long-context
  sequences (32,768 tokens each), with and without it in one server, each prompt following text of another kind, the
  two settings alternated and paired by sequence: KLD x0.936 on the prompts' own text (the difference's 95% interval
  -0.0026 to -0.0009) and x0.979 on the first 512 tokens after each prompt (-0.0013 to +0.0005), so slightly closer
  on the prompt and the same after it. `fast`'s own closeness with its new maps and averages was not re-measured: in
  earlier measurements the refitted averages lowered KLD by about 12% (`default`, in our reference runner) and the
  packed scale factors by 5-7% (1.2, fixed-text screen); its rows in the closeness table are from before 1.4.

</details>

How these numbers are measured:

- **Speed:** [llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) (lil-bench) 1.7.1.
  Decode is its decode cell (a chat prompt, generated tokens counted over 30 s) with 1, 2 or 4 conversations at once,
  the mean of four runs; reading a prompt is the standard profile's prompt length divided by the time to the first
  token (32,030 and 127,363 tokens). Sampling is the model card's: temperature 1, top-p 0.95, which is also the
  engine's default. The DSpark drafter proposes 4 tokens per step; how many it gets right depends on the text it
  happens to sample, so one run can land 4% either side of the average.
- **GPQA Diamond:** lil-bench's `--test-profile gpqa-diamond`, all 198 questions, at the model card's settings
  (reasoning effort max, temperature 1, top-p 0.95), four questions at a time. One run can land about 3.5 questions
  either side of a configuration's true score, so the table shows the average of three runs (two for `nortx`) and
  the runs themselves.
  No answer in any run ran out of room.
- **Writing its own answers:** the engine answers 120 fixed prompts, alone and with four requests running at once, and
  the official model then judges every token it wrote. This catches rare, confident mistakes and damage that only
  appears under load, which KLD on fixed text does not see. The loop count comes from 72 longer answers (up to 32,768
  tokens). The `fast` rows were measured on 48 science questions only, which read closer than the full set, and with
  the settings `fast` had before 1.4. See
  [Measuring what the engine writes](#measuring-what-the-engine-writes).
- **KLD on fixed text** (lower is closer): how far the next-token probabilities are from the official model's on text
  the official model would write, read one conversation at a time. See [Measuring KLD](#measuring-kld).
- **Top-1 agreement** (higher is closer): how often the engine's most likely next token is the official model's, at the
  same positions of the same runs as the KLD beside it. Both read the same fixed text, so this is not how often whole
  answers match.
- **In the official model's top 3** (higher is closer): how often the engine's most likely next token is one of the
  official model's three most likely, at the same positions.

## What you need

- A DGX Station GB300 (GB300 + Grace, 512 GB of CPU memory). The RTX PRO 6000 Blackwell is optional: the `nortx`
  profile runs on the GB300 alone, slower and less close to the official model (below).
- One fast 4 TB NVMe drive for the model data (1.59 TB: a stripped copy of the model, the record store, which holds
  every expert in two 2-bit halves, and since 1.11 the input projections' 13 GB). Its read speed is part of the engine's speed: while decoding, the engine reads 9.4 to 10.2 GB/s from it
  (about 400 experts a second moving into GPU memory, and nearly as many 2-bit copies refreshed in CPU memory), and we
  have seen it keep the drive fully busy at 13.7 GB/s. Every number here was measured on a **WD_BLACK SN8100 4 TB**
  (PCIe Gen5 x4, 14 GB/s rated read), except 1.9's, whose record store sat on a RAID1 root drive of two Micron 4600
  (the engine read 9.8 to 10.3 GB/s from it while decoding). A Gen4 drive (about 7 GB/s) still works, but the experts
  follow the conversation more slowly, so expect lower speed and higher KLD; we have not measured how much. The drive
  should be a local NVMe drive, not a network share or a RAID of slower disks. No tuning of the drive or of Linux is
  needed: at every start the engine checks how fast the drive reads (a few seconds at most) and says in its log if it
  is slow and what the likely cause is ([below](#if-the-log-warns-about-the-model-drive)).
- Docker with the NVIDIA Container Toolkit (CDI device names), and the `vllm/vllm-openai:kimi-k31` image.
- The model data and the DSpark drafter (`Inferact/Kimi-K3.1-Pro-DSpark`), both on Hugging Face. The official
  checkpoint (`moonshotai/Kimi-K3.1-Pro`) is needed only to build the model data yourself or to measure KLD.

Two DGX Stations joined by a ConnectX-8 cable? [derpk31duo](https://github.com/chronarion/derpk31duo) serves the same
model on both together, from the same model files.

## Getting started

```bash
hf download chronarion/Kimi-K3.1-Pro-derpk31pro --local-dir /models/k31-derpk31pro     # the model data, 1.59 TB
hf download Inferact/Kimi-K3.1-Pro-DSpark --local-dir /models/Inferact/Kimi-K3.1-Pro-DSpark
hf download chronarion/derpk31pro-means k31-fmeans.safetensors --local-dir /models/k31-means
cp config.example.env config.env     # its paths are the ones above; change them if your files are elsewhere
./build.sh                           # builds the engine's and the sidecar's GPU libraries inside the vLLM image
engine/k31.sh up                     # starts the server on 127.0.0.1:8113 (OpenAI-compatible API)
```

The model data ([chronarion/Kimi-K3.1-Pro-derpk31pro](https://huggingface.co/chronarion/Kimi-K3.1-Pro-derpk31pro)) is
what the engine serves from: `stripped/`, every tensor of the model except its routed experts, `store/`, the record
store, and `inproj/`, the linear-attention layers' input projections rounded ahead of time (13 GB, 1.11;
[what it is](docs/inproj-file.md)). The record store is a lossless re-encoding of Moonshot's experts: each expert's
4-bit weights are split into two 2-bit halves. The first half serves on its own as the 2-bit copy that CPU memory and
the RTX hold; for the experts it keeps in GPU memory, the engine puts both halves back together into the official
weights, bit for bit. `sha256sum -c MANIFEST.sha256` in the download's folder checks the files (it reads all 1.59 TB
once). At every start the engine checks in milliseconds that the record store is complete and in the format the
profile needs; if a file is missing or cut short it says which, and after a download that stopped part way the same
`hf download` fetches only what is missing. It checks every file of `inproj/` as it loads them.

**Upgrading from 1.11, 1.12 or 1.13:** pull, run `./build.sh` once more and restart; nothing to download.

**Upgrading from 1.10 or 1.10.1:** the same, and fetch the folder that 1.11 added into the model data's folder (13 GB):

```bash
hf download chronarion/Kimi-K3.1-Pro-derpk31pro --include "inproj/*" --local-dir /models/k31-derpk31pro
```

Without the folder the engine rounds those projections at start-up, as 1.10.1 did, and its log says how to fetch it.

**Upgrading from 1.7:** as from 1.10. If you built the model data yourself, the engine keeps
reading the experts in GPU memory from the official checkpoint while `NATIVE` is set in `config.env`. To get its
1.56 TB back, delete it and take the `NATIVE` line out (see below).

<details>
<summary>Building the model data yourself from the official checkpoint</summary>

The stripped copy and the record store can also be built from Moonshot's checkpoint (`moonshotai/Kimi-K3.1-Pro`,
1.56 TB), with the same result as the download. It takes a few hours, bound by the drive, and about 3.1 TB of the drive
at the peak: the checkpoint beside what is built from it.

```bash
# in config.env: NATIVE=<the official checkpoint>, and MODEL and HI2_DIR where the results should go
docker build -t derpk31pro-runner tools/runner/docker
engine/store/run_kstrip.sh                         # the stripped copy, 115 GB
engine/store/run_build_store.sh --format hi2-k2    # the record store, 1.47 TB
```

Afterwards the checkpoint can be deleted: take the `NATIVE` line out of `config.env`, and the engine rebuilds the
experts in GPU memory from the record store. While `NATIVE` is set, it reads them from the checkpoint instead, the same
bits. Measuring KLD ([below](#measuring-kld)) runs the official model and needs the checkpoint.

| setting | 1.8 | what it does |
|---|---|---|
| `NATIVE` | unset | the official checkpoint. Set: the experts in GPU memory are read from it, as up to 1.7. Unset: they are rebuilt from the record store |
| `K31_EXACT_SRC` | unset | `store`: rebuilt from the record store even with `NATIVE` set (the checkpoint is then neither mounted nor read); `native`: read from the checkpoint (refused without `NATIVE`); unset: `native` when `NATIVE` is set, else `store` |

How the rebuilt experts were checked against the official checkpoint: 2,190 experts over all 92 expert layers (the
ones a profile starts with in GPU memory and the ones it stages), and the 28 whose 2-bit copies carry exact scale
exceptions, through vLLM's own loader on the CPU (`engine/tests/check_exact_src_cpu.py`): equal, byte for byte. With
the record store as the source, the start-up self-check compares the first expert layer's rows with their records and
checks the expert kernel against float32 formulas on weights rebuilt from the records, as it does on the checkpoint's.

</details>

**Upgrading from 1.3:** pull and run `./build.sh` (the int8 library changed). `fast` and `fast-nortx` now read the
packed record store (`hi2-k2`) and the refitted average table, like `default` and `nortx`: if you have only run
`fast`, convert the store as below and download `k31-fmeans.safetensors` (see the average-output tables below).

**Upgrading from 1.1:** 1.2's `default` and `nortx` read a record store with packed scale factors (`hi2-k2`). Convert
yours once; on XFS or Btrfs the new store shares the code bytes with the old one, so it takes minutes and about 22 GB:

```bash
docker run --rm --network none -v "$PWD/engine":/engine:ro -v /models/k31-hi2:/src:ro -v /models/k31-hi2-k2:/dst \
  --user "$(id -u):$(id -g)" --entrypoint python3 derpk31pro-runner /engine/store/convert_store.py /src /dst
# then set HI2_DIR=/models/k31-hi2-k2 in config.env and run ./build.sh again (the RTX's packed-scale libraries)
```

Without reflinks the conversion copies the code bytes and needs about 650 GB more free space (`--require-reflink`
stops instead of copying). Since 1.4 every profile needs the converted store.

Without an RTX PRO 6000, start the `nortx` profile instead: `engine/k31.sh up nortx`. For more speed and less
closeness, start `fast` (or `fast-nortx`): the same tiers with a policy that stages fewer picks. The first start takes
several minutes: it reads the resident experts and up to 418 GB of 2-bit records into memory and compiles kernels.
The experts' program is compiled for each layer and size of prompt, and kept in `STATE`. Since 2.0 a start reads one prompt
of each size before it says ready, so that no user waits for that (up to 3 minutes a size): about 20 minutes on the first
start after an install, about 40 seconds on later ones. `WARM_LENGTHS=0` skips it. Images of new sizes can still
compile a few more at their first use.
`engine/k31.sh down` stops it; `engine/k31.sh logs` shows the log.

<details>
<summary>The average-output tables</summary>

Skipped picks are replaced by each expert's average output, from tables measured on held-out text and published on
Hugging Face ([chronarion/derpk31pro-means](https://huggingface.co/chronarion/derpk31pro-means), 591 MB each).
Every profile uses the refitted table (`k31-fmeans.safetensors`: each expert's average refitted on the picks that
actually get it, weighted by how much each pick contributes to the layer's output; about 12% lower KLD in our
reference runner); `fast` and `fast-nortx` used the first one (`k31-expert-means.safetensors`) until 1.3:

```bash
hf download chronarion/derpk31pro-means k31-fmeans.safetensors k31-expert-means.safetensors --local-dir /models/k31-means
```

and set `MEANS_DIR=/models/k31-means` in `config.env`. Without them, start with `K31_CUT_MEAN=` (empty): skipped
picks then add nothing, which raises KLD. The first table can be rebuilt with the reference runner's means pass
(`tools/runner`, `--save-means`).
</details>

## How it works

Each of the model's 92 expert layers picks 16 of its 896 experts for every token, ranked by weight. Where each pick
is computed depends on where that expert currently is. The `default` and `fast` profiles place the 82,432 experts like
this:

| Where | Experts | Per layer | Form | How a pick of it is computed |
|---|---:|---:|---|---|
| GPU memory | 9,530 (12%) | 46 to 378 | Moonshot's own MXFP4 | exactly as shipped, in one MegaMoE launch with the layer's other picks |
| RTX PRO 6000 | 11,170 (14%) | 48 to 216 | 2-bit copies | on the RTX, while the GB300 runs MegaMoE; the GB300 adds the results in the kernel that finishes the layer |
| CPU memory | 45,382 (55%) | 200 to 640 | 2-bit copies (387 GB) | copied into one of 128 shared staging rows on the GB300 and computed in the same MegaMoE launch |
| Nowhere in memory | 16,350 (20%) | 0 to 602 | | skipped: the expert's average output, scaled by the pick's weight, stands in for it |

Without the RTX (`nortx`, `fast-nortx`), the band's experts move to CPU memory: 9,792 in GPU memory, 49,020 in CPU
memory (418 GB), 23,620 nowhere.

Layers whose output matters more get more GPU memory (`engine/profiles/hbm-map-256k-final-sf6.json`,
`band-map-k2.json`, `bank-map-256k-k2-sf6.json`). The GPU's share is what is left after the KV cache for one
262,144-token conversation (16 GiB) and the measured peak of reading a prompt chunk (which does not grow with the
context), plus 2 GiB.

### How experts are chosen for GPU memory

Which experts get the exact MXFP4 treatment is decided in three steps:

1. **How many per layer** is chosen by KLD. A simulation replays the routing of the KLD screen's text through the
   tiers and fits, for every layer, how much one more expert in GPU memory lowers KLD; the memory goes where that
   gain is largest (56 to 378 experts per layer instead of the same number everywhere).
2. **Which ones** is chosen by usage. Every expert is ranked by how strongly the official model picks it (its summed
   squared routing weight) over 65,536 tokens of varied text, separate from the KLD evaluation text; each layer's
   most-used experts start in GPU memory, the next ones on the RTX, the next ones in CPU memory.
3. **Then the choice follows the conversation.** While serving, the engine keeps a decaying score of each expert's
   recent picks and swaps the strongest experts that are not in GPU memory for the weakest ones that are,
   reassembling the exact MXFP4 weights from the 2-bit copy and its complement on the drive.

This is basic, and it is the part of the design we would change first. Usage is only a stand-in for what matters:
how much KLD it costs when a given expert is served from its 2-bit copy (or its average) instead of exactly. Those
differ a lot between experts. A frequently picked expert whose 2-bit copy is accurate gains little from being exact,
while a less frequently picked one whose 2-bit copy is poor, or whose output the next layers are sensitive to, can
cost more. Choosing the experts by measured KLD (each expert's cost in its fallback tier, per layer) rather than by
usage should buy KLD at no speed cost, or speed at the same KLD.

When decoding, a policy decides which CPU-memory picks are staged and which get the average (see
[Policies](#policies)). When reading a prompt, every CPU-memory pick is staged (each layer's copies stream in once per 4,096-token chunk),
the RTX gets each layer's band picks in one bulk request instead of one per eight tokens, and the tiers keep adapting
while the prompt is read, so the prompt's own rows are computed about as well as decoded ones. Since 1.12 a prompt's
moves into GPU memory go first to the layers where a 2-bit copy costs the most: the sensitivity study's 2-bit error per
layer (`engine/profiles/price-prompt-2bit.json`) times how much more the incoming expert is needed than the one it
replaces orders the moves of all layers at once, several a layer where they are worth it, within the same budget of
moves; a prompt's last chunk and decoding keep one move a layer at a time, so the answer's first tokens find the experts
they need (`K31_RES_PROMPT_PRICE`; the profiles without the RTX keep that rule throughout).

The tiers follow the conversation. Every token, the engine scores which experts the recent tokens needed; the
strongest ones not yet in GPU memory are read from the drive and swap in for the weakest, the CPU-memory copies are
refreshed the same way, and experts leaving GPU memory move down to the 2-bit tiers. All of this runs in the
background, between steps, from the one model drive.

Two more things make decoding fast: the dense parts of the model run in 8-bit forms chosen per layer kind (int8,
FP8, MXFP4), and the DSpark drafter proposes 4 tokens per step that the model checks in one pass, so a step yields
about 2.45 tokens on average at the model card's sampling (temperature 1, top-p 0.95).

### Serving several conversations

An earlier build had a serious problem we did not see at first, and it shaped how this engine is measured.

**What went wrong.** Each decode step checks 5 rows per conversation: the next token and the drafter's 4 guesses.
The engine's budgets (which picks go to the RTX, how many copies are staged from CPU memory, the caps per draft row,
and the scores that decide which experts move into GPU memory) were all set per expert-layer call, and one call
covered every conversation in the step. With four conversations a step carried 20 rows, and past 16 rows the engine
fell back to a simpler path: the RTX was switched off, staging lost its per-row plan, rejected draft rows were scored
as if they had been accepted, and the experts in GPU memory stopped following the conversations. One conversation at
a time, everything was fine.

**What it did.** With four conversations at once, the engine's answers drifted about three times as far from the
official model as with one, it wrote tokens the official model would almost never write four to five times as
often, and 3.4% of its answers fell into a repetition loop that ran until the answer was out of room. On GPQA
Diamond, run four questions at a time, it scored 172 of 198 (the official model: 186.5).

**Why our measurements missed it.** KLD on fixed text reads one conversation at a time, on text the official model
wrote, and it read 0.062 for this build. A loop does not show in it either: once a model is repeating itself, the
official model agrees that the next token is "more of the same". The damage sits in the few tokens where a loop
starts, and an average over hundreds of thousands of tokens hides them.

**How we found it.** GPQA answers that never finished led us to read the engine's own answers back through the
official model. In 9 of 13 loops, the official model gave the token that started the loop under a 0.6% chance where
the engine gave it 50-100%; and the damage appeared only when a step carried 20 rows (four conversations with four
drafts each), not with 8 or 5.

**The fix.** With more than 8 rows in a step, each conversation's rows now run through the one-conversation path as
their own call (`K31_DECODE_SPLIT`), so every budget applies per conversation. Four at once are now as close to the
official model as one (distance 0.105 against 0.101 for the `fast` settings). That made four conversations about 13%
slower in total, so a joint path (`K31_DECODE_JOINT`) then shares what can be shared: the layer's dense parts and one
MegaMoE launch for all conversations, while each keeps its own staging plan and RTX call. Its results are bit for bit
those of the split; it brought four conversations of `default` from 94 to 111 tokens/s in total.

The closer `default` and `nortx` profiles came out of the same work: with four conversations measured properly,
staging more of each token's picks (ranks 0-7 instead of 0-3) and better average outputs paid for themselves in
GPQA, at about 76 tokens/s for one conversation instead of about 103.

### Room for several long conversations

Kimi K3.1's linear-attention (KDA) layers carry a state from token to token instead of keeping every token's keys and
values. With drafts, each decode step checks five tokens at once: the next one and the drafter's four guesses. Up to
1.6 the engine saved the state after each of the five, in five blocks of GPU memory per conversation, so that the next
step could start from whichever guess was the last one accepted. Since 1.7 it saves one: the step checks the guesses
from that one state without saving any, and once the step is sampled one pass rebuilds the state for the accepted
tokens (vLLM's RecoverSSM path). Each conversation in flight gives back four of the 26 blocks of 16,384 tokens that
hold conversations' context in GPU memory.

| Sent together (`default`; each answers 2,000-2,500 tokens) | 1.6 | 1.7 |
|---|---|---|
| 4 conversations with 60K-token prompts | three answer, the fourth waits or one is restarted | all four answer together, none restarted |
| 3 conversations with 48.5K-token prompts | one is restarted (its prompt read again) | all three together, none restarted |
| one 255K-token conversation and one of 60K | one after the other | both at once |
| one short conversation holds | 6 of the 26 blocks | 2 |

In vLLM's own start-up figures, GPU memory now holds 372,520 tokens of context, 1.42 conversations of the full 262,144
at once, against 307,734 and 1.17 in 1.6. In a simulation of the engine's scheduler, the context four conversations
can hold together grows from 98K tokens to 360K, and a GPQA-like load of 198 questions, four at a time, stops
restarting answers (19 to 25 restarts per run with 1.6, none with 1.7).

The cost is a little more work in every decode step: the check and the rebuild are separate launches where 1.6 had
one. Decoding is 1 to 3% slower in engine steps per second, 1.6 and 1.7 in the same hour, two runs each: 0.987 / 0.969
/ 0.993 of 1.6 at 1 / 2 / 4 conversations with `default`, 0.986 / 0.969 / 0.970 with `fast`. Tokens per second move
with the drafter's hits from run to run on top of that. Reading prompts is unchanged (0.999 to 1.009 of 1.6).

The rebuilt state is the same sum as the five saved ones, added in another order, so it differs from 1.6's at float32
rounding (about 1e-7 of its size) and outputs are not bit for bit those of 1.6. On the KLD screen (32 cuts, decode
rows), 1.7 reads 0.0814 against 1.6's 0.0831 (0.979), with 14 of the 32 cuts above 1.6's and 14 below; on the rows of
1,024-token prompts, 0.978. vLLM's kernels were checked against each other and against float64 on the GB300 (the
rebuilt state within 1e-7 of float64), and in a server running the KLD screen and the room cells for 111,330 steps
the rebuilt states matched the five-copy kernel's to within float32 rounding.

<details>
<summary>Settings (<code>engine/k31.sh</code>; the check: <code>engine/k31_engine/ssmcheck.py</code>)</summary>

| setting | 1.7 | what it does |
|---|---|---|
| `KDA_RECOVER` | on | unset: on whenever the profile has drafts (every shipped profile does), off with one line without them; `0` or empty: off, the server starts exactly as 1.6 did; `1`: on, and the start stops if there are no drafts |
| `K31_SSM_CHECK` | 0 | a test switch, for test servers only: for three layers, the engine also runs the five-copy kernel beside the new one and compares the rebuilt states, the boundary states and the outputs; a `K31 SSMCHECK` line every 500 steps (`verdict=OK`, `BAD`, or `NOT-RUNNING` when it could not set itself up). It costs about 0.4 GiB of GPU memory and some speed |
| `K31_SSM_CHECK_LAYERS` | 0,46,90 | the layers it checks |
| `K31_SSM_CHECK_EVERY` | 500 | steps between its lines |

Before reporting ready, a server with RecoverSSM on sends itself two short requests (one answering while a ~600-token
prompt is read beside it), so that its new kernels are compiled before the first real request; on the first start
that takes about 10 seconds, later starts reuse the compiled kernels.

</details>

### Conversations that come back

GPU memory keeps the context of recent conversations (16 GiB: about two idle 128K-token conversations beside a running
one). Since 1.6 the engine also keeps that context in CPU memory: a conversation that has dropped out of GPU memory is
copied back when it returns instead of being read again from its first token. The copies are exact: a conversation
continues as if it had stayed in GPU memory.

Since 1.13 the last few tokens of a prompt cost no step of their own. A next turn picks up the state of the
linear-attention layers at the prompt's last 64-token boundary, so vLLM ends a prompt's last chunk there and reads the 1
to 64 tokens after it in a step of their own, a forward of its own on one station once it has more than 16 rows. The
engine now reads those tokens with the last chunk and saves the state at the boundary from inside it, into a cache block
of its own that the store in CPU memory keeps as it keeps vLLM's (`K31_PROMPT_FOLD`, `k31_engine/fold.py`; on in the
profiles with the RTX, off without it and with `CONTEXT=1M`, where it was not measured). On nine agent sessions replayed
turn by turn, next turns started 0.51 s sooner on average; those whose prompt ended 17 to 64 tokens past a 64-token
boundary 0.60 s sooner.

| A conversation that comes back (DGX Station, `default`) | First token |
|---|---|
| 64K tokens, still in GPU memory | 2.27 s |
| 64K tokens, from CPU memory | 3.73 s |
| 64K tokens, read again | 16.3 s |
| 240K tokens, still in GPU memory | 2.00 s |
| 240K tokens, from CPU memory | 1.96 s |
| 240K tokens, read again | 58.5 s |

Each return adds 300 new tokens to the previous turn's prompt and answer. In a replay of three interleaved agent
sessions (growing to 60-110K tokens each, with short side requests between their turns), the slowest turns (95th
percentile) waited 4.9 s for their first token instead of 12.3 s, and 202K prompt tokens were read again instead of
354K. Decoding is as fast as without the store. The table is one run of each, on a server set up as it ships. The 64K
return from CPU memory came right after the engine had first read that text, while it was still moving the experts
that text used into GPU memory; with that movement paused, a 64K return from CPU memory took as long as one from GPU
memory (1.10 s against 1.09 s).

The store uses CPU memory the engine does not need, and sizes itself: after the model has loaded, the engine takes the
most that leaves 20 GiB of the host's memory available and fits its memory limit, up to 44 GiB. On a DGX Station that is
44 GiB with the `default` and `fast` profiles. The `nortx` profiles keep more experts in CPU memory, so the store gets
what is left beside them (at most 34 GiB on a 494-GiB host; on ours: `nortx` 31.46 GiB, `fast-nortx` 31.46 GiB). On a
host with less memory, or with other work using it, the store is smaller, and under 20 GiB it stays off, because it
would hold little that GPU memory does not; the start-up log says which in one line. `KV_HOST_GB=N` in `config.env` asks
for exactly N GiB (the start stops with a plain message if that does not fit), and `KV_HOST_GB=0` turns the store off.
Context moves in pieces of 16,384 tokens (585.7 MiB each): 44 GiB holds about a dozen idle 64K-token conversations, or
four of 240K. A restart empties the store.

<details>
<summary>Settings</summary>

| Setting | Default | What it does |
|---|---|---|
| `KV_HOST_GB` | automatic | unset: sized at start-up as above; N: exactly N GiB of CPU memory; 0: off. vLLM's own `SimpleCPUOffloadConnector` (`--kv-offloading-size N --kv-offloading-backend native`), in pinned memory |
| `K31_KV_HOST_AUTO_GB` | 44 | the most the automatic size takes; the engine's memory limit grows by at most this much, and never past the host's memory |
| `K31_KV_HOST_MIN_GB` | 20 | under this the automatic size leaves the store off |
| `K31_KV_HOST_RESERVE_GB` | 20 | host memory that must stay available beside the store, checked after the model has loaded |
| `K31_KV_HOST_MIN_STORE` | 4096 | prompts shorter than this many tokens store nothing (copies move whole 16,384-token pieces) |
| `K31_KV_HOST_MIN_HIT` | 1024 | a shorter match in CPU memory is read again instead of copied |
| `K31_KV_HOST_DEMOTE` | 1 | when the store is full, a conversation's own superseded turns go first |
| `K31_KV_HOST_AUDIT` | 0 | checks that no request reuses context written under another cache salt |
| `K31_PROMPT_FOLD` | 1 (`nortx`, `fast-nortx`, `CONTEXT=1M`: 0) | a prompt's last 1-64 tokens read with its last chunk, the state at its last 64-token boundary saved from inside it; 0: a step of their own, as in 1.12 (1.13) |

`k31_engine/kvtier.py` describes what the engine adds to vLLM's connector (among it a fix for prompts whose length
is a multiple of 64, whose last piece vLLM did not copy).

</details>

### Images (off by default)

Kimi K3.1 Pro reads images: its vision tower (0.83 GiB) comes with the stripped checkpoint. The engine starts
without it unless `VISION=1` is set (in `config.env` or the environment): `VISION=1 engine/k31.sh up`. Images stay off
by default because on one station they cost room: the longest conversation goes from 262,144 to 229,376 tokens, memory
that otherwise holds conversations. The vision tower then runs in BF16, as the checkpoint has it: the 8-bit forms of
the other layers leave it out. Requests carry images the OpenAI way, as `image_url` parts holding an `https` link or a
`data:` URL:

```bash
curl -s http://127.0.0.1:8113/v1/chat/completions -H 'Content-Type: application/json' -d '{"model": "kimi-k3.1-pro",
  "messages": [{"role": "user", "content": [{"type": "text", "text": "What does this chart show?"},
    {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}}]}]}'
```

vLLM reads and resizes each image, and the vision encoder runs on the GB300 before the step that reads the image's
tokens. The vision tower, the encoder at its largest image and the encoded images waiting for their step take
`VISION_GB` of GPU memory from the keys and values: 2 GiB by default (measured: 1.30 GiB, the 0.83 GiB tower and what
the encoder keeps from its largest image). With the profiles' 16 GiB that leaves room for one conversation of 229,376
tokens instead of 262,144, and the engine lowers `MAXLEN` to that. Each step then hands the model its inputs as vectors
worked out just before it (vLLM's way for models that read images); text answers come as fast as without (measured
with `fast`: 89 to 94 tokens a second for one conversation, the same as with images off). `tools/vision/vtest.py` sends
ten image requests whose answers it can check: all ten right on a DGX Station GB300.

With images on, the start sends three image requests before it says it is ready: one image, two in one request, and
one of 4000x3000. The first prompts of a new length compile GPU kernels, once per install (see
[Getting started](#getting-started)), and image requests also use kernels that text does not: on a fresh
install, before this warm-up existed, the first image requests took 24 to 169 s. The warm-up moves that time into the
first start. Measured on 12-12 (`default`, the record store on a RAID1 root drive, a start whose kernels earlier starts
had compiled): the warm-up took 13 s; `vtest.py` then answered all ten right in 1.3 to 5.4 s each, and again in 0.2 to
2.1 s; four requests sent at once, each with its own 4000x3000 image, were all answered in 32 s, with 8.5 GiB of GPU
memory still free at the peak.

<details>
<summary>Settings</summary>

| Setting | Default | What it does |
|---|---|---|
| `VISION` | `0` | `1`: images in requests, and three warm-up requests with images before the server is ready. `0` or unset: text only (`--language-model-only`), the server starts exactly as before |
| `VISION_GB` | `2` | GiB of GPU memory taken from `KV_BYTES` for the vision tower and its encoder (measured: 1.30 GiB; 2 GiB are 32,768 tokens). `MAXLEN` shrinks to what the rest holds (16 GiB hold 262,144 tokens) |
| `VISION_IMAGES` | `8` | images a request at most |
| `VISION_PATCHES` | the model's own, 65,536 | at most this many 14-pixel squares an image (four make one token: up to 16,384 tokens an image); larger images are scaled down |

</details>

### Long conversations (up to 1M tokens, off by default)

Kimi K3.1 Pro reads up to 1,048,576 tokens; the profiles serve conversations of up to 262,144. `CONTEXT=1M` (in
`config.env` or the environment: `CONTEXT=1M engine/k31.sh up`) raises that to the model's own limit. The engine then
keeps the drafter's keys and values (those of the small model that guesses words ahead) in host memory, pinned, where
the GPU reads and writes them in place: they are more than half of every block of keys and values, and without them
19 GiB of GPU memory hold one conversation of a million tokens (21 GiB with images). The engine takes that from the
GPU memory that otherwise stays free, and 23 GiB of host memory. Nothing else changes: the model computes
the same values, and the drafter reads its own back unchanged. [docs/long-context.md](docs/long-context.md) has the
arithmetic.

| with `CONTEXT=1M`, one conversation | 256K tokens | 512K tokens | 1M tokens |
|---|---|---|---|
| codes hidden at 10%, 50% and 90% of the prompt, found | 3 of 3 | 3 of 3 | 3 of 3 |
| reading the prompt, tokens per second (time to the first token) | 4,000 (61 s) | 3,730 (138 s) | 2,832 (366 s) |
| answering, against a short conversation | 92% | 95% | 92% |

On ordinary text that is about 71 / 73 / 70 tokens per second (77 short), at the 2.54 tokens a step of short
conversations. The distance from the official model does not change with it: KLD 0.0411 on fixed text and 0.0468 on
the long prompts, against 1.9's 0.0418 and 0.0465. GPU memory: 7.4 GiB stay free at rest (11.8 without), and at least
2.3 GiB while a prompt of a million tokens is read. The KV store in host memory is sized after the drafter's 23 GiB
(32 GiB instead of 43 on this station), and a start takes as long as without it.

`KV_FORMAT=fp8i4` keeps the index keys in 4 bits: a 1M conversation then needs 17 GiB of GPU memory instead of 19,
KLD 0.0427 and 0.0472, the 1M prompt read in 335 s instead of 366, and answers at a million tokens came at 25.8 steps
a second against 27.7, about 7% slower (one run each). `KV_DRAFT=fp8` works without `CONTEXT=1M`: room for 1.73
conversations of 262,144 tokens instead of 1.42, at the same speed. Keeping the attention's own keys and values in 4
bits is not offered.

Measured on 12-12 with 1.10's code (b8126fe; the later commits change only messages and documents) on one DGX Station
whose record store sat on its RAID1 root drive: a needle test through the server (codes at 10%, 50% and 90% of each
prompt, then an answer of 1,024 tokens; the answering row compares steps a second with a short conversation's 30.1 in
the same start), lil-bench at short context, and the KLD with the harness run as derpk31duo runs it. 2.0 ran the needle
test again at 256K and 1M (12-22): every code found; the prompts read at 3,962 and 2,960 tokens per second (62 and 350 s);
the answers at 31.8 and 28.2 steps a second against 1.10's 27.8 and 27.7, a short conversation at 37.1; at least 1.8 GiB
of GPU memory stayed free.

<details>
<summary>Settings</summary>

| Setting | Default | What it does |
|---|---|---|
| `CONTEXT` | unset: 262,144 tokens | `1M`: conversations of up to 1,048,576 tokens; sets `MAXLEN` and `K31_DRAFT_KV_HOST=1` and raises `KV_BYTES` to what one such conversation needs (19 GiB, 21 with images) |
| `K31_DRAFT_KV_HOST` | `0` (`1` with `CONTEXT=1M`) | the keys and values of the small model that guesses words ahead in pinned host memory, read in place by the GPU |
| `KV_FORMAT` | `fp8` | `fp8i4`: the index keys (the keys that choose what the attention reads) in 4-bit MXFP4, 68 B a token and layer instead of 132 |
| `KV_DRAFT` | `bf16` | `fp8`: the keys and values of the small model that guesses words ahead in 8 bits, half their room; the answers' distribution cannot change, how many guesses are taken can. Measured at the same speed (12-12: 30.5 / 41.9 / 50.0 steps a second at 1 / 2 / 4 conversations, against 30.3 / 40.9 / 49.9 without it) |

</details>

### Packed scale factors

Since 1.2, `default` and `nortx` store the experts' scale factors packed (`fast` and `fast-nortx` since 1.4). Every
32 of an expert's weights share a one-byte scale factor, a power of two. In this model the scale factors of one row
of a weight matrix almost always take two or three neighbouring values, so they can be stored in far fewer bits
without changing a single result:

- A 2-bit copy keeps one base byte per row and 2 bits per scale factor; the 46 scale factors of the whole model that
  do not fit are listed exactly. A copy shrinks from 9.29 MB to 8.53 MB, so the same CPU memory holds 45,382 of them
  instead of 41,661 (49,020 instead of 45,000 without the RTX), and the RTX holds 11,170 instead of 10,856.
- An expert in GPU memory keeps 6 bits per scale factor, which the GB300 unpacks by itself while it loads them
  (the method of our sibling project [Derpseek](https://github.com/chronarion/derpseek)): 9,530 experts fit where
  9,390 did (`nortx`: 9,792 where 9,652 did).

Every expert that is computed gives exactly the bits it gave before; about 4,200 experts that used to get their
average output now have a 2-bit copy or a place in GPU memory. The kernels that read the packed forms are checked
byte for byte and bit for bit against the unpacked ones (`engine/tests/test_stager2.py`,
`engine/tests/test_celane_pool_k2.py`, `sidecar/tests/test_band_k2.py`, `engine/tests/fork/sf6_rows_test.py`, the
last also at the 4,096-row calls of the prompt path). MegaMoE takes the same time on the packed rows at decode sizes
and about 2% longer on prompt chunks.

Measured in 1.2 (see [How fast and how close](#how-fast-and-how-close)): on the development tree, KLD on the
fixed-text screen x0.927 for `nortx` and x0.953 for `default`, paired against the same settings on the unpacked store;
`nortx` reads prompts 2% slower and decodes 2-6% fewer steps per second than 1.1, and answered three long-reasoning
GPQA questions right; `default`'s own answers with four conversations at once are as close as 1.0's.

## Policies

derpk31pro does not assume which shortcuts are safe: it measures them. A sensitivity study
([docs/sensitivity](docs/sensitivity/README.md): 31 passes, 748 variants of the model) priced every way of treating a
pick, by rank, by layer and by lateness: left out, served from a 2-bit copy, given the expert's average, or computed
exactly but one or more layers late. Profiles of the decode step record what each treatment costs in time. A policy turns those measurements into a table: for each of the 92 layers and
each of a token's 16 picks (strongest first), how a pick of an expert that is not in GPU memory is served.

| treatment | what happens | what it costs |
|---|---|---|
| RTX | computed on the RTX PRO 6000 from its 2-bit copy, while the GB300 computes the rest | close to exact; no GB300 time while the RTX keeps up |
| staged | its 2-bit copy is copied from CPU memory into a shared row on the GB300 and computed with the others | close to exact; tens of microseconds per copy, on the critical path |
| average | the expert's average output, scaled by the pick's weight, stands in for it | about half the error of leaving it out, for weak picks |
| left out | nothing | the whole pick's error |
| capped (resident) | a weak pick of an expert that *is* in GPU memory gets the average instead of its row | MegaMoE reads fewer experts per step; the pick's error is the average's |
| deferred (experimental) | computed exactly, one layer late | exact but late; not used by the included policies |

Staging more picks brings the engine closer to the official model and costs time; staging fewer is faster. Because
the measurements say where a microsecond buys the most KLD, a policy can aim at a speed or at a KLD, and every layer
gets its own rule: the least sensitive layers stage nothing, the most sensitive stage a token's four strongest picks.
Several policies are included, and we keep trying new ones:

| policy | hardware | what it does | trade |
|---|---|---|---|
| `policy-stage-layers.json` (**`default` profile**, 2.0) | GB300 + RTX | which of a token's picks are staged depends on the layer: its 3 strongest in layers 12-35, where a missing pick costs the least, at most 4 copies per call; its 4 strongest in layers 1-11 and 61-71; its 8 strongest elsewhere; up to 16 copies per call outside 12-35; no resident caps; at most 8, 8, 4, 2, 2 staged ranks for the 5 rows of a verify block | about a third fewer copies a step than `policy-stage8.json`; with 2.0's shorter answer steps 90 tokens/s, KLD on fixed text 0.0384 against 0.0387 |
| `policy-stage8.json` (`default` up to 1.13) | GB300 + RTX | the 8 strongest picks in every layer, at most 6 copies per call | measured: GPQA Diamond 186 of 198 (one run), distance 0.082 / 0.094 at 1 / 4 conversations; 76 tokens/s |
| `policy-stage4.json` (`quality` profile) | GB300 + RTX | the same with the 4 strongest picks | priced in the reference runner, not measured on its own |
| `policy-nortx-stage4.json` (**`nortx` profile**) | GB300 alone | a token's 4 strongest picks staged in every layer; at most 4, 4, 4, 2, 2 staged ranks per row and 6 copies per call | measured: GPQA Diamond 188 of 198 (one run), distance 0.111 / 0.125; 76 tokens/s |
| `policy-joint15.json` (**`fast` profile**) | GB300 + RTX | staged ranks and resident caps chosen together for about 1.5 ms less per step: in the least sensitive layers a token's weaker picks get the average even when their expert is in GPU memory | measured: +6% steps per second, KLD screen 0.0882 against 0.0702 without caps |
| `policy-joint12.json`, `policy-joint20.json` | GB300 + RTX | the same, for about 1.2 / 2.0 ms less | measured: joint20 +2% steps per second over joint15, KLD screen 0.1022 against 0.0882 (too far for the KLD target) |
| `policy-caps06.json`, `policy-caps12.json` | GB300 + RTX | resident caps only, the default's staged ranks | measured: caps12's KLD screen 0.0846 against joint12's 0.0833 |
| `policy-default.json` | GB300 + RTX | no caps; the strongest pick staged in most layers, the 2 strongest in layers 74, 76-80 and 83, the 4 strongest in 52-59 and 92, nothing in the 16 least sensitive layers | the base the others are compared with |
| `policy-quality.json` | GB300 + RTX | more staging | simulated: about 0.5 ms more per forward pass, about 4.9% lower KLD |
| `policy-balanced.json` | GB300 + RTX | as much staging as the default, placed by KLD per staged copy | simulated: same time, about 1.4% lower KLD |
| `policy-fast.json` | GB300 + RTX | less staging | simulated: about 0.6 ms less per forward pass, about 4.6% higher KLD |
| `policy-nortx-t92-allrows.json` (**`fast-nortx` profile**) | GB300 alone | staged ranks placed by KLD per microsecond of staging: the 4 strongest picks in the most sensitive layers, the strongest in most others, none in the cheapest | |
| `policy-nortx-joint03/06/09.json` | GB300 alone | resident caps without the RTX | measured: joint06 +2% steps per second, KLD screen 0.1005 against 0.0892 without caps |
| `policy-nortx.json`, `policy-nortx-fast.json`, `policy-nortx-t92.json` | GB300 alone | earlier GB300-alone tables | |

The RTX policies send every pick of an RTX expert to the RTX (at most 8 experts per call) and give the average to
the picks that are not staged. Choose a policy with `K31_POLICY`, for example
`K31_POLICY=/engine/profiles/policy-fast.json engine/k31.sh up`. The file format is in `engine/POLICY.md`.

Two settings change what every policy stages. A record staged for a token's strong pick also serves that expert's
weaker picks and its picks in the other rows of the verify block (`K31_STAGE_ALL`, on in every profile: the same
copies, more picks served). And `K31_STAGE_ROWS` caps the staged ranks per row of the verify block, because a later
draft row only counts when the drafts before it were accepted (about 69%, 43%, 24% and 14% of the time for rows 1-4):
`K31_STAGE_ROWS=4,4,2,1,1` measured +2.8% steps per second without the RTX, KLD screen 0.1006 against 0.0892; it is
the `fast-nortx` profile's default (512-sample KLD 0.0756). `K31_STAGE_CAP` caps the copies one call stages; the
`nortx` profile stages at most 6, and `default`'s policy sets its own caps by layer.

## What made it fast, and what kept it close

The engine was built one change at a time, each measured on its own run where we could: decode speed on the bench
(median of 10 runs; it moves 3-5% between runs because the drafter's acceptance does), from late on also the time of
one forward pass in milliseconds (steadier), and KLD on the 32-sequence screen ("rot32"). Several changes went in
together; where a number covers a bundle, it says so. The KLD screen was made stricter part of the way (drafts accepted
at the drafter's real rates instead of always): the same engine reads about 10% higher under it, so KLD numbers are
compared only within one protocol. Most of this history built what are now the `fast` profiles; `default` and
`nortx` add the staging policies described above.

### Speed

| change | what it does | what it bought |
|---|---|---|
| **The RTX band** | The second card holds about 11,000 experts in 2-bit form and computes the ones a token picks while the GB300 runs its own experts; the GB300 adds the results in the kernel that finishes the layer. | The single largest change. It came with 8-bit dense layers and replaced deferral (below) in one step: 49.8 to 57.6 tokens/s, and KLD 0.0783 to 0.0723. The RTX's kernel takes 15 / 30 / 53 / 99 us for 1 / 4 / 8 / 16 experts per call. |
| **8-bit dense layers (W8A16)** | The dense layers' weights in FP8 with a scale per 128 values, the activations left in BF16, and a kernel of our own that splits each matrix across all of the GPU's cores. vLLM's FP8 kernels reached only 0.9-4.5 TB/s at the 3-5 rows a decode step has. | Per call, for example: 19.1 to 11.6 us (7168 x 3584), 19.2 to 9.5 us (2112 x 7168). In the engine, part of the step above. |
| **MXFP4 for the KDA projection** | The largest dense matrix (49,376 x 7,168) in 4-bit MXFP4, through DeepGEMM. | 209.5 to 96.3 us per call (111.1 with W8A16); +0.004 KLD in the reference runner. In the engine, part of a 57.9 to 64.7 tokens/s step with six other changes. |
| **CUTLASS FP8 for two layer kinds** | The shared experts' gate/up and the attention's output gate on CUTLASS's FP8 GEMM, which suits those shapes better. | 64.7 to 69.2 tokens/s (+7%) on its own; KLD 0.0765 to 0.0771. |
| **The MegaMoE fork** | Derpseek's changes to MegaMoE's scheduling, carried to this image's DeepGEMM; bit-identical output. | Part of a 69.2 to 76.7 tokens/s step with six other changes. |
| **Band entries by score** | The band's slots follow the conversation: an expert with a stronger recent score takes the slot of a weaker one, copied in from the record store. | The band served 13.6% of picks instead of 9-10%, and the GB300 had to stage 1.1% instead of 4.3-5.7%: 76.7 to about 85-88 tokens/s. |
| **4 draft tokens** | The DSpark drafter proposes 4 tokens per step instead of 3. | 84.7 to 87.4 tokens/s on its own (acceptance 2.47 to 2.54 tokens per step). |
| **Marlin** | Marlin's FP8 kernel for the 112 dense matrices where it measured faster, and for the drafter's copy of the output head. | Forward 28.1 to 27.8 ms; the head copy 298 to 233 us. |
| **A shorter tail after MegaMoE** | The routed output's norm and up-projection no longer fused in a slow kernel; the band's results collected in one round trip; the skipped picks' averages gathered in one pass. | Forward 27.8 to 26.2 ms (-1.6 ms) together. |
| **Better fork and join points** | Side work started where its inputs are ready and joined where its output is needed: the latent down-projection, the sparse attention's output gate, and one kernel that adds the band's rows and the averages in one rounding. | A sparse-attention layer 290.7 to 264.8 us; the forward about 26.0 ms. |
| **The staging table** | No staging in the 16 layers where a missing expert matters least; more ranks staged in the most sensitive layers. | Forward 26.12 to 25.69 ms (with a promotion-margin change in the same run). |
| **int8 on the main chain** | The int8 GEMV from the Hecate overlay for the attention's output and query projections, the routed output's up-projection, and the drafter: a per-row int8 weight, read at 4-6 TB/s. | Forward 26.04 to 25.41 ms and the drafter 1.284 to 1.189 ms, with KLD unchanged (0.1156 / 0.1158). Later also the routed output's up-projection: forward 24.60 to 24.23 ms and KLD slightly lower (paired -0.0011). On every dense layer at once it was slower: its whole-GPU launches starve the work beside them. |
| **Rows, band and bank sized per layer** | (In the KLD table.) More of a token's picks resident means less staging. | Forward 25.4 to 24.6 ms over the KLD screen (23.8 in the bench's part of the run); part of it is the stricter screen's more realistic rejected drafts, which need less staging. |
| **The final DSpark drafter** | Inferact's final drafter instead of the preview. Its sliding-window layers are handed to vLLM's KV manager as full attention (`K31_DRAFT_FULL_KV`); otherwise every chat request re-read its whole prompt and the first token took 1.1 s. | 83.6 to 93.1 tokens/s on lil-bench's decode cell (4 runs each, the same engine otherwise): 2.19 to 2.44 tokens per step; first token 0.12 s. |
| **Draft-side top-p** | The drafter's proposal is truncated by the request's own top-k / top-p before a draft is sampled (`K31_DRAFT_TOPP`); the verifier checks against the same truncated distribution, so the output distribution stays exact. | About +1% accepted tokens at top-p 0.95, for 14 us of masking per draft position. |
| **Fused sparse-attention kernels** | The DSA layers' small decode kernels (index key insert, index query quantization, cache insert, query padding, output gate) in three launches, bit-exact (`K31_DSA_FUSED`). | 18.0 to 5.4 us per DSA layer, 24 layers. |
| **int8 latent down-projection** | The routed experts' shared down-projection on the int8 GEMV. | +1.8% steps per second. |
| **Resident caps** | In the least sensitive layers a token's weaker picks get the expert's average even when the expert is in GPU memory, so MegaMoE reads fewer experts per step (`policy-joint15.json`). | 38.1 to 40.4 steps per second (+6%); the KLD it costs is in [Policies](#policies). |
| **int8 layers take several conversations at once (1.4)** | The int8 GEMV took at most 8 rows per launch, so with two conversations in flight (10 rows) it read every weight twice and with four (20 rows) three times. It now takes up to 32 rows in one launch, as tiles of 8 rows that share one pass over the weights; each tile adds the same products in the same order as an 8-row launch did, so every row gets the same bits (`K31_I8_ROWS`). The routed experts' up-projection also adds the shared experts' output as it writes its result, with the same rounding (`K31_I8_ACC`). | Against 1.3 in the same hour (`fast`, two starts each): engine steps per second +0.8% with one conversation, +2.6% with two and +5.2% with four. |
| **Copying experts in on more of the GPU (1.4)** | The GB300 copies a decode step's 2-bit experts from CPU memory on 48 of its processors instead of 24 (`K31_STAGER_SMS`; prompt chunks keep 24) and expands their codes with shifts and masks instead of a table (`K31_STAGER_SWAR`, the same bytes); the sparse-attention layers start their key projection beside the attention instead of after it (`K31_DSA_WKV_EARLY`, the same call). | Together +1.6% steps per second with one conversation, against the same tree without them in the same hour. |
| **The RTX's requests of several conversations in one go (1.5)** | With several conversations in flight the engine runs one expert kernel per layer for all of them and sent each conversation's request to the RTX one after another; a request that had not reached a processor when that kernel started waited until the kernel ended, because the kernel fills every processor while it runs. The requests now go out in one launch that the expert kernel waits for, and the answers come back in one launch that adds every conversation's rows at once (`K31_BAND_J`). Each answer gets the same time to arrive as before: the next conversation's wait starts when the previous one's answer is in, as when the answers were collected one after another. | Engine steps per second against 1.4 in the same hour: -0.3% / +6.4% / +8.2% with 1 / 2 / 4 conversations (43.29 / 59.44 / 78.75 to 43.16 / 63.22 / 85.21); the RTX's late answers as rare as before (134 in about 632,000 requests). On lil-bench: -4% / +12% / +15% tokens per second. |
| **Copies from CPU memory by layer (2.0)** | `default` staged a token's 8 strongest missing picks in every layer. Now the 24 layers where a missing pick costs the least stage 3, 22 more stage 4, and only the rest 8 (`policy-stage-layers.json`). | About 165 copies a step instead of 244, replayed on recorded text; copies were about a sixth of a step's time. |
| **The answer step's own programs (2.0)** | From derpk31duo. The linear-attention layers' work between their two large projections in one program instead of four (`K31_KDA_CORE`); the sparse-attention layers' search for the positions to read beside the query that reads them, a program each (`K31_DSA_CHAIN`); the states' move to the accepted tokens in one program (`K31_COMMIT_CUDA`); the experts' moves into GPU memory beside the output layer and the drafter instead of in front of them (`K31_RES_STREAM`); the drafter's last stage on the 5,120 likeliest tokens instead of all 163,840 (`K31_DRAFT_CAND`). | Alone on the GB300: 79.5 to 67.4 us a layer (69 layers); 103 to 75 us a layer (24 layers, one conversation; about the same with more); 298 to 175 us a step; 17.4 to 10.7 us an expert; 223 to 40 us a step. |
| **MegaMoE trimmed for answer steps (2.0)** | In a small call no pair of processors waits for the first task of the others; a quarter less code on the way; a start without the trips to GPU memory it does not need (`K31_MM_K2`, `K31_MM_K2D`, `K31_MM_LEAN`); the same bits. | With the two rows above, `default` against 1.13 in turn, two starts each: 30.4 / 41.2 / 49.9 to 36.1 / 48.4 / 55.9 engine steps per second at 1 / 2 / 4 conversations. |

### Reading prompts

| change | what it does | what it bought |
|---|---|---|
| **The prompt path** | Prompts in 4,096-token chunks: every CPU-memory pick of a chunk is staged (each layer's records stream in once per chunk), the RTX gets each layer's band picks in one bulk request, and the tiers keep adapting during the prompt. | From about 230 tokens/s (512-token chunks, the decode path) to 1,400-1,650 on 8K-32K prompts. |
| **Big-row dense kernels** | Prompt chunks through int8 and W8A16 kernels made for thousands of rows (`K31_I8_BIG_M_KERNEL`, `K31_W8A16_BIG_M`). | Together with the next row, below. |
| **A copy-engine lane** | Each chunk's CPU-memory records are copied by the GPU's copy engines into a scratch buffer while MegaMoE runs, instead of by the stager kernel (`K31_PROMPT_CELANE`). | With the big-row kernels, on 16K prompts: 1,600 to 1,808 tokens/s (+13%), and 1,585 to 1,904 (+20%) without the RTX. |
| **Row slices for sparse attention** | A chunk's sparse attention in slices of 2,048 rows (`K31_DSA_ROW_SLICE`), bit-identical. | No speed cost (1,816 tokens/s); a smaller peak. |
| **GPU memory sized by the prompt's peak** | The memory peak of a 4,096-token chunk was measured per step (`K31_MEM_PEAK`); it does not grow with the context, so the resident experts fill what the KV cache, that peak and 2 GiB leave. | A 260,000-token prompt reads at about 2,000 tokens/s; 2.8 GiB stay free at the peak. |
| **A memory allocator that reuses its blocks (1.1)** | PyTorch's expandable segments (`ALLOC_CONF=expandable_segments:True`): freed memory of any size is merged and reused. The default allocator kept blocks cached for one chunk shape that other shapes could not use. A load that returns PyTorch's cache every 32 layers keeps the start-up from running the GPU full. | 3.4 GiB more free memory at a prompt chunk's peak, which pays for everything below. |
| **Copies ahead of the plan (1.1)** | Each layer's expert copies all go over the copy engine, two buffers deep, and the next layer's first copies start before its plan is known (`K31_PROMPT_SPEC`, `K31_PROMPT_CELANE=1.0`); changes in the meantime are caught when a copy's slot is claimed. | Together with the next row, below. Bit-identical output. |
| **8,192-token chunks (1.1; `fast` profiles 1.4)** | Prompts in chunks of 8,192 tokens (`MAX_BATCHED`), with MegaMoE run in two 4,096-row slices so its buffer stays the same size (`K31_MEGAMOE_ROWS`). A new prompt's first chunk stays at 4,096 tokens, and its second too where that costs no extra pass (`K31_PROMPT_FIRST_CHUNK`), because the experts in GPU memory follow a prompt only at chunk boundaries: its first chunk runs on what the previous request left. | `default` 2,117 to 3,237 tokens/s at 32K and 2,163 to 3,587 at 128K (lil-bench, x1.53 / x1.66); `nortx` x1.64 / x1.85 on our prompt bench. Decode speed unchanged; on 32K-token prompts the KLD after the prompt x0.995, on the prompt's own rows x1.027. |
| **No new band entries while the RTX reads a prompt (1.4)** | While the RTX PRO 6000 computes a prompt chunk's band picks, the engine starts no new band entries; moving experts into GPU memory and refreshing the CPU-memory copies go on (`K31_BULK_RES_PAUSE=feed`). The entries had to share the RTX with the chunk's own requests, which then held up to 2.6 s of an 8,192-token chunk's 4.2 s; an expert waiting for its entry serves the chunk from CPU memory meanwhile. | How much depends on how much the band has to change: in one server on the development tree, 32K-token prompts at 1,924-1,974 tokens/s with the entries and 3,723 without; on fresh text of mixed kinds +4-5%. `fast` on lil-bench, with the 1.1 path above: 2,246 to 3,775 tokens/s at 32K and 2,371 to 3,990 at 128K (1.3 to 1.4). Closer, not further: KLD x0.936 on the prompts' own text, x0.979 after them. |

### KLD

| change | what it does | what it bought |
|---|---|---|
| **2-bit experts instead of skipping** | A pick that is not in GPU memory is computed from a 2-bit copy on the RTX or staged from CPU memory, instead of dropped. | In the reference runner, a band of 155 experts per layer instead of 35 took KLD from 0.0544 to 0.0390 (-28%); a 2-bit pick on time costs 7-15% of what skipping it costs. |
| **Staging a token's strongest misses** | The GB300 copies the 2-bit record of a strong pick it does not hold into a staging row for that step. | Staging ranks 0-2 instead of only rank 0: KLD 0.1203 to 0.0982 (early engine, same run otherwise). |
| **The average substitute** | A skipped pick adds its expert's average output times the pick's weight, instead of nothing. | Halved the cost of skipping in the [sensitivity study](docs/sensitivity/README.md) (0.53 on held-out text); in the engine only measured inside a bundle. |
| **Experts that follow the conversation** | Every token, experts that recent tokens needed move into GPU memory from the drive (0.1 per layer per token) and the CPU-memory copies are refreshed (0.08); an expert leaving GPU memory moves down to 2 bits. | The adaptive CPU-memory tier: 0.1317 to 0.1217 (paired -0.0100); copying the leaving expert down instead of re-reading it: 0.1018 to 0.0790 (paired -0.0228). |
| **Rows per layer** | GPU memory split between layers by how much one more resident expert lowers KLD (56 to 378 per layer instead of 105 each). | 0.1158 to 0.0973 (paired -0.0117, the largest single KLD step). |
| **No hand-offs, weighted credit** | A band expert promoted to GPU memory frees its slot for the best expert in CPU memory, instead of handing it to the expert it replaced; each layer's adaptation speed weighted by its sensitivity. | 0.0973 to 0.0854 (paired -0.0045). |
| **Band and CPU-memory sizes per layer** | The RTX band and the CPU-memory copies split between layers the same way, and 5,000 more CPU-memory copies. | 0.0854 to 0.0797 (paired -0.0050); predicted 512-sequence headline 0.061. |
| **262 more experts without the RTX (1.1)** | The memory the allocator frees beyond what 8,192-token chunks need holds 262 more resident experts on `nortx` (9,652), sized so the lowest free memory at a prompt chunk stays near 1.0's 1.5 GiB over a one-hour soak extrapolated to 72 hours. | 0.0616 to 0.0598 on the KLD screen (decode rows, paired -2.8%). |
| **Input projections made ahead of time (1.11)** | The first projection of each of the 69 linear-attention layers is rounded to 4 bits from each layer's input statistics on held-out text, its rounding errors carried forward so that they cancel in what the layer computes ([inproj-file.md](docs/inproj-file.md)), instead of each weight to the nearest value at start-up. | Fixed text 0.0409 and 0.0406 (two starts without it) to 0.0393, long prompts 0.0494 and 0.0473 to 0.0456; the same speed. In the reference runner it removed 69% of what the plain rounding of these projections costs. |
| **A prompt's moves by price (1.12)** | While a prompt is read, the experts it needs move into GPU memory first in the layers where a 2-bit copy costs the most (the sensitivity study's 2-bit error per layer), several a layer, in one order by price times how much more the expert is needed; a prompt's last chunk and decoding keep one move a layer at a time (`K31_RES_PROMPT_PRICE`). | `default`, the last 4,097 tokens of six long prompts: inside the prompts 0.0597 and 0.0585 (two starts without it) to 0.0564, all of them 0.0457 and 0.0456 to 0.0432; speed unchanged (within 1%). |
| **Staged experts serve every row** | A record staged for a token's strong pick also serves that expert's other picks in the verify block (`K31_STAGE_ALL`), and the band's 8 slots per call go to the experts whose rows are most likely to be accepted (`K31_BAND_PRIOR`). | 0.0752 to 0.0702 at the same speed. |

Two choices raise the KLD we report on purpose: the engine learns which experts matter only from tokens the model
accepted (+0.0072 paired against learning from every draft), and the screen accepts drafts at the drafter's real
rates (about +10%). Both make the number what a user would see.

<details>
<summary>What was tried and left out</summary>

- **Deferral** (computing some picks one layer late, beside the next layer, so their cost leaves the critical path):
  before the RTX band it bought KLD (paired -0.0199) but cost speed (no deferral 63.5 tokens/s; 2, 4 and 8 deferred
  picks per layer: 55.8, 52.4, 45.3). The band computes the same misses on time, in parallel, so the first band run
  without deferral beat the best deferral run on both counts (57.6 / 0.0723 against 49.8 / 0.0783). The code stays as
  an option (`K31_DEFER`).
- **Band entries from CPU memory instead of the drive** (`K31_BAND_RING`): works (no drive reads for band entries),
  but spending the freed drive bandwidth on twice as many promotions cost 1.2 ms per forward and raised KLD. Off.
- **int8 on every dense layer**: slower (above). **Our own router kernels**: slower than vLLM's.
- **Copying the staged records ahead** (`K31_PRESTAGE`): the next layer's picks predicted before its attention and
  their records copied while the attention runs. The copies left the critical path, but the attention's kernels
  beside them slowed by as much (an int8 GEMV 18 to 88 us): 1.5% slower; with a narrower copy the attention could
  not hide it (19% slower). Copying from CPU memory is bound by what the copying SMs can move, not by when it runs.
- **vLLM's adaptive verification** (verify blocks sized from the drafter's confidence head) and **a sharper draft
  temperature** (0.85): no measured gain for one conversation.
- **The Grace CPU computing cold experts** (`K31_POOL`, `K31_LATE`): 64 us per record, too slow to finish on time.
- **MegaMoE's inputs without vLLM's prep kernel** (`K31_MEGAMOE_NOPREP`): no measured gain.
- **8,192-token prompt chunks**: they do not fit beside a 262,144-token KV cache.

</details>

<details>
<summary>The runs, in order</summary>

| run | change | tokens/s | forward ms | rot32 KLD |
|---|---|---|---|---|
| x08-d4-be | deferral, FP8 dense (first design) | 49.8 | | 0.0783 |
| bd-nd-w8 | RTX band, no deferral, W8A16 dense | 57.6 | | 0.0723 |
| bd-all | + 4 drafts, averages, MXFP4 projection, drafter in 8 bits, ... (7 changes) | 64.7 | | 0.0765 |
| bd-all-c8 | + CUTLASS FP8 for two layer kinds | 69.2 | | 0.0771 |
| bd-all-c8-s1 | + MegaMoE fork, fewer staged ranks in 12-35, ... (7 changes) | 76.7 | | 0.0806 |
| -fw | + band entries by score, staging table | 84.7 | | 0.1005 |
| -fw-d4 | + 4 drafts | 87.4 | 28.1 | 0.0995 |
| -mar | + Marlin | 92.1 | 27.8 | 0.1017 |
| -fu0 | + shorter tail | 91.3 | 26.0 | 0.1043 |
| C | + fork and join points, one-kernel tail | 97.1 | 26.1 | 0.1054 |
| E | + staging table T1 | 93.9 | 25.7 | 0.1049 |
| E, stricter screen | (same engine) | 95.2 | 26.0 | 0.1156 |
| G | + int8 on the main chain | 102.9 | 25.4 | 0.1158 |
| R1 | + rows per layer | 102.4 | 25.7 | 0.0973 |
| R2 | + no hand-offs, weighted credit | 95.1 | 25.7 | 0.0854 |
| R3 | + band and CPU-memory sizes per layer | 100.3 | 24.6 | 0.0797 |
| R3 + int8 up | + int8 routed up-projection | 99.5 | 24.2 | 0.0768 |

Forward ms is the median time of the main CUDA graph over the run. The bench's tokens/s moves with the drafter's
acceptance on its three prompts (2.4 to 2.7 tokens per step between runs), which is why some speed changes show in
the forward time but not in it.

From here on, speed is lil-bench's decode cell at the model card's sampling (temperature 1, top-p 0.95), the mean of
4 runs, and steps per second beside it (steadier: the drafter's acceptance moves tokens/s by about 4% per run).

| run | change | tokens/s | steps/s | rot32 KLD |
|---|---|---|---|---|
| XB | R3 + fused DSA kernels, staged experts serving every row, band prior (preview drafter) | 83.6 | 38.2 | 0.0702 |
| XBT | + draft-side top-p | 84.7 | 38.1 | |
| FX | final drafter with full-attention KV specs (instead of XBT) | 93.1 | 38.1 | |
| FXJ15T | + resident caps (joint15), draft-side top-p | 99.8 | 40.4 | 0.0882 |
| RF15T | + int8 latent down-projection | 101.7 | 41.0 | 0.0878 |
| RF | release map (9,390 experts, sized by the prompt's peak), prompt kernels: now the `fast` profile | 103.4 | 41.1 | 0.0896 |
| NF0T | without the RTX: the final drafter, staging table t92 for stage-all, fused DSA, int8 latent, top-p | 87.8 | 35.5 | 0.0892 |
| NF | release map: now the `fast-nortx` profile | 86.4 | 35.6 | |
| NRC1 | + row caps 4,4,2,1,1 | 88.3 | 36.6 | 0.1006 |
</details>

### If the log warns about the model drive

At start the engine reads a few dozen expert records from the model drive and logs one `store check` line with how
long one record takes and how many GB/s it gets with all its readers. While serving, every 30-second `residency` line
shows the same for real reads. When the drive is slow enough to matter, the log says so with a `WARNING`, both at
start and while serving (at most once every 10 minutes). The model still answers correctly, but it runs slower and its
answers drift further from the official model, because the experts it needs arrive late. What usually helps, most
likely first:

- **Another program is using the drive.** Copies, downloads or backups on the same drive take its bandwidth.
- **The store is not on a local NVMe drive.** Network shares, USB drives, SATA drives and RAID sets of slower disks
  are much slower. Move the record store (`HI2_DIR`) to a local PCIe NVMe drive.
- **The drive is hot.** The check line shows its temperature; above about 70 C many drives slow themselves down.
- **The data has sat on the drive for a while.** On some drives, data written a while ago can read much slower than
  freshly written data, whether or not it has been read often. In the report behind
  [issue #1](https://github.com/chronarion/derpk31pro/issues/1), model files read about once per start had slowed to
  0.3 GB/s while new data on the same drive read at 12 GB/s. On one of our drives, old files read at 3.6 to 9.3 GB/s
  and at 13 to 14 GB/s once rewritten, and the experts the engine reads at every start were no slower than ones it
  never reads. Rewriting brings the speed back: copy the record store to a new folder and point `HI2_DIR` at the copy
  (or run the store build again).
- **The drive is a Gen4 drive.** It works, at about half the read speed of a Gen5 drive.

A drive that wakes up from power saving can make the first reads after an idle period slow; that does not affect
steady serving.

<details>
<summary>Settings (engine/profiles/default.env)</summary>

Every setting is an environment variable; `engine/profiles/default.env` sets the ones below, and any of them can be
overridden when starting (`K31_X=... engine/k31.sh up`).

| setting | default | what it does |
|---|---|---|
| `DRAFT` (config.env), `DRAFTS` | the final DSpark drafter, 4 | the drafter and its draft tokens per step |
| `KV_BYTES`, `MAXLEN` | 16 GiB, 262,144 | KV cache size and the longest conversation (one request at full length) |
| `K31_REC_FMT`, `K31_SF6` | `hi2-k2`, on | packed scale factors: the record store's format the maps are sized for (the engine refuses another), 6-bit scale codes for the experts in GPU memory |
| `K31_HBM_MAP` | `hbm-map-256k-final-sf6.json` (`nortx`, `fast-nortx`: `hbm-map-256k-final-sf6-nortx-plus262.json`) | experts kept in GPU memory per layer (9,530 in all; `nortx`, `fast-nortx` 9,792) |
| `K31_BAND_N`, `K31_BAND_MAP` | 118, `band-map-k2.json` | experts on the RTX per layer (11,170 in all); 0 turns the RTX off |
| `K31_BANK_MAP` | `bank-map-256k-k2-sf6.json` (`nortx`, `fast-nortx`: `bank-map-nortx-k2-sf6.json`) | 2-bit copies in CPU memory per layer (45,382; `nortx`, `fast-nortx` 49,020; `bank-map.json`: 36,800 for hosts with less free memory, on the store without packed scale factors) |
| `K31_POLICY` | `policy-stage-layers.json` (`nortx`: `policy-nortx-stage4.json`; `fast`: `policy-joint15.json`; `fast-nortx`: `policy-nortx-t92-allrows.json`) | staged ranks and resident caps per layer (see [Policies](#policies)) |
| `K31_STAGE_ALL`, `K31_STAGE_ROWS` | on, 8,8,4,2,2 (`nortx`: 4,4,4,2,2; `fast`: none; `fast-nortx`: 4,4,2,1,1) | a staged expert serves all of its picks; per-row staging caps |
| `K31_STAGE_CAP`, `K31_STAGE_SP`, `K31_STAGE_PRIOR` | 6, 8, 1,0.69,0.43,0.24,0.14 (`nortx`: 6, 4; `fast`: none) | at most this many copies staged per call, where the policy sets no cap of its own (2.0's `default` sets 4 or 16 by layer); the ranks the staging plan considers; slots ordered by each row's chance of being accepted |
| `K31_DECODE_SPLIT`, `K31_DECODE_JOINT` | on, 2 | several conversations: each one's rows keep the one-conversation budgets; shared dense parts and one MegaMoE launch for all of them (bit for bit the split's results) |
| `K31_DECODE_SPLIT_MAX` | 40 | the largest decode batch split by conversation, and since 1.13 the largest CUDA graph: `k31.sh` holds vLLM's graphs at this many rows (below `K31_BAND_BULK_MIN`, 48, with the RTX) when more drafts or conversations would raise them, and the engine refuses a larger one |
| `K31_BAND_PRIOR` | 1,0.69,0.43,0.24,0.14 | the band's slots by each verify row's chance of being accepted |
| `K31_PROMOTE`, `K31_BANK_PROMOTE` | 0.1, 0.08 | how fast GPU memory and the CPU-memory copies follow the conversation (per layer per token) |
| `K31_HAND_FEED`, `K31_CREDIT_WEIGHTS` | 1, `credit-weights.json` | band slots refilled from CPU memory; adaptation speed weighted per layer |
| `K31_RES_PROMPT_PRICE` | `price-prompt-2bit.json` (`nortx`, `fast-nortx`: 0) | while a prompt is read, its moves into GPU memory go first to the layers where a 2-bit copy costs the most, several a layer; 0: one move a layer at a time, as in 1.11 (1.12) |
| `K31_CUT_MEAN` | `/means/k31-fmeans.safetensors` | the average substitute for skipped picks (empty: none) |
| `K31_DENSE_FMT` | int8 / FP8 / MXFP4 / W8A16 per layer kind | the dense layers' 8-bit forms |
| `K31_DSA_FUSED` | on | the sparse-attention layers' small decode kernels fused (bit-exact) |
| `K31_DRAFT_TOPP`, `K31_DRAFT_FULL_KV` | on, on | the request's top-p applied to the drafts; the drafter's KV as full attention |
| `K31_I8_BIG_M_KERNEL`, `K31_W8A16_BIG_M`, `K31_PROMPT_CELANE`, `K31_DSA_ROW_SLICE` | on, on, 1.0, on | the prompt path's big-row kernels, copy-engine lane and row slices (runtime flags: `engine/k31_engine/flags.py`) |
| `MAX_BATCHED`, `K31_MEGAMOE_ROWS` | 8,192, 4,096 | the prompt chunk; MegaMoE's rows per call (larger chunks run in slices) |
| `ALLOC_CONF` | `expandable_segments:True` | PyTorch's GPU memory allocator settings |
| `K31_PROMPT_SPEC`, `K31_PROMPT_EMPTY_CACHE` | on, on | copies ahead of the plan; PyTorch's cached blocks returned after each prompt chunk |
| `K31_PROMPT_FIRST_CHUNK`, `K31_PROMPT_FIRST_ROWS`, `K31_PROMPT_FIRST_FREE` | 4096,4096, 4096,8192, on | a new prompt's first two chunks at 4,096 tokens, the second only where it costs no extra pass |
| `K31_BAND_BULK_ROWS` | 8,192 | the RTX's prompt calls, in rows |
| `K31_BAND_IDLE_S` | 30 | seconds without a request being worked on before the RTX's program stops; the next step starts it again; 0: never (2.0.1; needs `K31_BAND_BULK=1`, which the profiles with the RTX set) |
| `K31_BULK_RES_PAUSE` | `feed` | while the RTX reads a prompt chunk, no new band entries (`bank`, `swaps`: no CPU-memory refreshes, no moves into GPU memory; empty: none paused); a runtime flag (1.4) |
| `K31_I8_ROWS`, `K31_I8_ACC` | 32, on | the most rows one int8 launch takes (8: 1.3's launches; the same bits either way); the routed up-projection adds the shared experts' output in its own kernel (1.4) |
| `K31_STAGER_SMS`, `K31_STAGER_SMS_EAGER`, `K31_STAGER_SWAR`, `K31_DSA_WKV_EARLY` | 48, 24, on, on | processors copying a decode step's CPU-memory experts (prompt chunks: 24); the codes expanded by shifts and masks (the same bytes); the sparse-attention key projection beside the attention (1.4) |
| `K31_BAND_J`, `K31_BAND_FUSED_LIB` | on, `librtxband_fused_j.so` | a decode batch's RTX requests in one launch before the expert kernel and their answers in one launch after it (0 or `librtxband_fused_v4.so`: one request and one answer at a time, as 1.4) (1.5) |
| `K31_KDA_CORE`, `K31_DSA_CHAIN`, `K31_COMMIT_CUDA`, `K31_DRAFT_CAND` | on, on, on, 1 (without the RTX: off) | the answer step's own programs, a switch each ([docs/decode-kernels.md](docs/decode-kernels.md)) (2.0) |
| `K31_RES_STREAM`, `K31_MERGE_FAST`, `K31_MERGE_BLOCKS`, `K31_EXTRACT_BLOCKS` | 2, on, 152, 152 (without the RTX: 0, off, 1216, 1216) | experts move into and out of GPU memory beside the output layer, the sampler and the drafter (2.0) |
| `WARM_LENGTHS` | on | before "ready", one prompt of each size from about 100 to 16,300 tokens, so that the experts' kernels for every length are compiled (2.0); 0: they compile at their first use |
| `K31_MM_K2`, `K31_MM_K2D`, `K31_MM_LEAN` | on, on, on (without the RTX: off) | MegaMoE trimmed for answer steps ([docs/mm-decode-trim.md](docs/mm-decode-trim.md)); the same bits (2.0) |
| `K31_ODIRECT` | on | expert records are read with O_DIRECT (whole records at once, no page cache); off, or where the file system refuses it, buffered reads that ask for every 128 KiB piece at once (`K31_READ_PIECE_KB`), so the host's read-ahead settings do not matter |
| `K31_STORE_CHECK`, `K31_STORE_CHECK_S` | on, 3.5 | the drive check at start and its time limit in seconds; `K31_STORE_NOTE_GBS`, `K31_STORE_WARN_GBS`, `K31_STORE_WARN_MS` (6, 3, 15) set when the log speaks up |
| `K31_READ_LAG_S`, `K31_CAPTURE_DRAIN_S` | 0.25, 120 | reads in flight are limited so a promotion lands within about this long on a slow drive; how long start-up waits for reads still in flight before CUDA graph capture |

Other `K31_*` switches in `engine/k31_engine` (deferral, the CPU-memory ring for band entries, other dense formats,
pre-staging, the Grace pool, timing and checks) are experiments left off by default; each is described where it is
read. The `nortx` profile (`engine/profiles/nortx.env`) changes the band, bank, map and policy settings above. The
1.1 prompt settings live in `engine/profiles/prompt8k.env`, which every profile includes (`fast` and `fast-nortx`
since 1.4); `engine/profiles/fast.env` holds the settings every profile starts from.
</details>

## Measuring KLD

KLD (Kullback-Leibler divergence) measures how far the engine's next-token probabilities are from the official
model's, over the whole vocabulary: 0 means identical. derpk31pro reports it the way the engine is actually used:

- **The text:** brandonmusic's quantization KLD protocol, rebuilt for Kimi K3.1: 128 windows of 8,192 tokens in 11
  kinds of text (agentic and tool use, chat, code, legal, math, multilingual, pretraining text, and more), cut into
  512 sequences of 2,048 tokens. The headline is over all 512; quick screens use 32 of them (one per four windows,
  every kind of text).
- **Read as served:** each sequence starts with a 64-token prompt, then the rest is fed one decode step at a time, so
  the expert tiers adapt at decode speed, as they would in a conversation. The reference text is fed through the
  engine's own speculative decoding: the official tokens are offered as drafts and accepted at the drafter's measured
  per-position rates, and the rejected drafts are the drafter's own guesses, as in serving.
- **Exact:** the server computes the KL divergence against the official model's full-vocabulary log-probabilities at
  every position (`engine/k31_engine/force.py`). The reference comes from the official MXFP4 checkpoint with 8-bit
  activations, run layer by layer by the reference runner (`tools/runner`).
- **Generated rows:** the headline counts the positions where a model produces text (assistant output and plain
  text), not the positions inside system, user or tool messages, which a model reads but never writes.
- **Long context:** 32 sequences of 32,768 tokens of the same kinds of text, read as a prompt up to their last 2,048
  to 4,096 tokens, which are then decoded the same way; KLD over the decoded rows, and separately over the
  generated-text rows inside the long prompt.
- **Prompts:** the same 32 screen sequences with 1,024-token prompts, the KL computed exactly on every prompt row as
  the prompt path reads it; we report the generated-text rows (`kld_generated_prompt_rows_exact`).

**How far to trust it.** We adapted brandonmusic's protocol to this engine, and we have doubts about how accurately it
measures what derpk31pro changes. KLD can only see the experts that the evaluation text routes to. The engine's
shortcuts land hardest on the experts that are picked least often: those are the ones most often served from 2-bit
copies, given their average or left out, and the ones whose placement rests on a usage ranking (see
[How experts are chosen for GPU memory](#how-experts-are-chosen-for-gpu-memory)). Text the protocol does not cover may
depend on exactly those experts: obscure Chinese is the example we worry about most, and the same goes for other rare
languages, scripts and specialised subjects. There the engine may be further from the official model than the
headline says. Moving the experts a conversation needs into GPU memory as it goes should limit the damage in a long
conversation, but we have not measured that. This is one reason the task benchmarks above are reported beside KLD.

<details>
<summary>Running a KLD screen</summary>

The evaluation set and the reference files come from the reference runner (`tools/runner/README.md`). Then:

```bash
SUBSET=rot32 HMODE=decode PROMPT=64 KLREF=/kl/ref-w4a8-rot32.npy KLD_FAST=1 \
  engine/harness/sweep.sh default "screen1 K31_FORCE_DRAFTS=1 K31_FORCE_REJECT=drafter"
```

`KLD_DATA` (default `$STATE/kld-data`) holds the evaluation set, `KLD_DIR` the reference files; results land in
`$STATE/results`. For the full 512-sequence headline use `KLHIDDEN=/kl/hidden-512.npy` instead of `SUBSET` and `KLREF`;
for prompt rows `PROMPT=1024`; for the long-context set `L32=1 L32_HIDDEN=/kl/l32/hidden-l32.npy
L32_REF=/kl/l32/kld.pt` (its reference comes from the reference runner's long-sequence pass).
</details>

## Measuring what the engine writes

KLD checks the engine on text that somebody else wrote, one conversation at a time. Real use is different: the engine
writes its own answer, each token built on the ones before it, usually while other requests are running. A mistake
there is not averaged away, because the rest of the answer continues from it. An early build of this engine scored
well on KLD and still, with four requests running at once, sometimes wrote a token the official model would never
have written, and then kept repeating itself until the answer ran out of room. KLD could not see it: once a model is
inside such a loop, the official model agrees that the next token is "more of the same".

So there is a second measurement that runs the other way round:

1. The engine answers a fixed set of 120 prompts (science questions, math, code, chat, Japanese, a tool-using agent,
   requests it should refuse), with the usual sampling settings, up to 1,024 tokens each. It does this once alone and
   once with four requests running at the same time.
2. The official model then reads every answer and reports, token by token, how likely it would have been to write
   that same token at that point.

Three numbers come out of it, each per in-flight count:

- **Distance from the official model.** On average, how much more likely the engine thought its own tokens were than
  the official model did. 0 means the two agree. This is the number to compare configurations by.
- **Near-impossible tokens per 1,000.** How often the engine wrote a token to which the official model gave less than
  a 1 in 1,000 chance. The official model, sampling the same way, almost never does this: less than once per 100,000
  tokens on science questions and up to about once per 1,200 tokens on open-ended chat, where many continuations are
  possible. The table shows that floor beside the engine's number.
- **Confident mistakes per 1,000.** Tokens the engine was more than 50% sure of while the official model gave them
  less than 1%. The official model cannot make this kind of mistake at all. In the looping answers we collected,
  these were six times as frequent right where a loop began as elsewhere, so this is the number to watch for loops.

The loops themselves are counted separately, on long answers (up to 32,768 tokens) with four requests at once, because
most loops start later than the first 1,024 tokens.

**How far to trust it.** These numbers say how closely the engine follows the official model, not whether an answer
is right; the task benchmarks do that. The two counts are small numbers: a healthy configuration writes about one
near-impossible token per 1,000, so one run of the 120 prompts can tell "twice as many" apart but not "10% more".
Most near-impossible tokens are harmless (an unusual word, a different digit); we saw roughly one loop per 1,300 of
them, and a few loops started with no such token at all. The prompts cover one language besides English and no long
documents. And the measurement depends on how many requests run at once: we report 1 and 4, the most this
configuration serves; more would need its own run.

<details>
<summary>Exact definitions, settings and files</summary>

- Prompt set `tail-v1` (`tools/onpolicy/sets/tail-v1.json`: ids, seeds and hashes; the text is rebuilt locally and
  verified): 48 GPQA Diamond questions as lil-bench sends them, and conversation openings from the Nemotron-SFT
  sets (12 math, 12 code, 12 chat, 12 agentic, 12 multilingual, 6 science, 6 safety) that no KLD window uses.
- Sampling: temperature 1, top-p 0.95, one fixed seed per prompt, `max_tokens` 1,024, 1 and 4 requests in flight
  (`tools/onpolicy/tail_capture.sh`). The server returns the exact token ids and its log-probability of each.
- Scoring (`tools/onpolicy/tail_score.sh`): the reference runner (`tools/runner`, the official MXFP4 checkpoint with
  8-bit activations) reads prompt + answer and gives the official probability `p` of every sampled token and its full
  distribution at every position.
  - distance ("gap") = mean of `log q - log p` over the sampled tokens, `q` = the engine's own probability: a
    one-sample estimate of the reverse KL divergence of the served engine against the official model.
  - near-impossible = `p` < 0.1% (the score file also has < 1% and < 0.01%, tokens outside the official top-p
    nucleus, and "excess surprise", which needs no engine probabilities). The floor is the exact rate at which the
    official model, sampling from its own top-p 0.95 nucleus at the same positions, writes a token under the same
    threshold (`tools/onpolicy/tailfloor.py`).
  - confident mistake = `q` >= 50% and `p` < 1%.
  - "the official model, for scale" = the official model in one arithmetic layout sampled, in another scored.
- Intervals: 95% bootstrap over prompts; two configurations are compared on the same prompts and seeds
  (`tools/onpolicy/tailscore.py compare`).
- Loops: `tools/onpolicy/capture.sh` with a 32,768-token cap at 4 in flight; `capture.py` flags a stretch of at least
  1,024 tokens that repeats with a fixed period.
- Full specification: `docs/onpolicy-tail.md`.
</details>

## Credits

derpk31pro builds on:

- [vLLM](https://github.com/vllm-project/vllm) (its `kimi-k31` image) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)'s
  MegaMoE kernel, with the MegaMoE changes of [Derpseek](https://github.com/chronarion/derpseek) and Garner McCloud's
  [dgx-station-recipes](https://github.com/garnermccloud/dgx-station-recipes).
- Tomas Cupr's [Kimi K3.1 Pro recipe](https://github.com/tomascupr/dgx-station-recipes): its layer-streaming
  `kstream.py` under the reference runner and its `kstrip.py` for the stripped checkpoint.
- brandonmusic's quantization KLD protocol, which the evaluation follows.
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (turboderp), whose graph and utility headers the int8 GEMV uses.
- Moonshot AI's Kimi K3.1 Pro and Inferact's DSpark drafter.
- [ebfio](https://github.com/ebfio), whose bug report and measurements (issue #1) found the start-up race with the drive
  reads and the engine's dependence on the host's read-ahead settings.
- [cclee](https://github.com/cclee), who contributed the RTX's rest while nothing is being answered (pull request #3, 2.0.1).
- vLLM's CPU offload connector (`SimpleCPUOffloadConnector`), which keeps conversations' context in CPU memory (1.6).
- vLLM's RecoverSSM path for Kimi's linear-attention layers (`--use-replayssm`), which keeps one saved state per
  conversation (1.7).
- [derpk31duo](https://github.com/chronarion/derpk31duo), whose answer-step programs 2.0 takes over (`docs/decode-kernels.md`,
  `docs/mm-decode-trim.md`).
- vLLM's support for Kimi K3.1 Pro's vision tower (its image processing and the encoder's attention kernels), which
  images run on (1.9).

Papers behind what ships:

- Speculative decoding: Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative
  Decoding](https://arxiv.org/abs/2211.17192); Chen et al., [Accelerating Large Language Model Decoding with
  Speculative Sampling](https://arxiv.org/abs/2302.01318). Verifying the drafts as a block: Sun et al., [Block
  Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444).
- Keeping the experts in use on the GPU and the rest elsewhere: Eliseev and Mazur, [Fast Inference of
  Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238).
- Computing less critical cache-miss experts at low precision: Tang et al., [HOBBIT: A Mixed Precision Expert
  Offloading System for Fast MoE Inference](https://arxiv.org/abs/2411.01433).
- Skipping a token's weakest picks: Lu et al., [Not All Experts are Equal: Efficient Expert Pruning and Skipping for
  Mixture-of-Experts Large Language Models](https://arxiv.org/abs/2402.14800); Chen et al., [You Only Need 2/3 of the
  Chosen Experts: An Empirical Study of Dynamic Expert Pruning in Fine-Grained MoE LLMs](https://arxiv.org/abs/2609.25809).
- A cheap stand-in for a removed expert's output: Zhang et al., [MoNE: Replacing Redundant Experts with Lightweight
  Novices for Structured Pruning of MoE](https://arxiv.org/abs/2507.00390).
- Judging a compressed model by how far its token probabilities move, not only by accuracy: Dutta et al., [Accuracy
  is Not All You Need](https://arxiv.org/abs/2407.09141).
- Why a short kernel waits behind one that fills every processor (a kernel's blocks start only when a processor has
  room for all of their threads): Qiang et al., [Understanding GPU Megakernels: Why Residency Can
  Mislead](https://arxiv.org/abs/2611.00495).
- Keeping one state per conversation and replaying the accepted guesses into it (1.7): Wu et al., [Snakes and
  Ladders: Accelerating SSM Inference with Speculative Decoding](https://proceedings.mlr.press/v262/wu24a.html) (PMLR
  262); Wang et al., [The Mamba in the Llama: Distilling and Accelerating Hybrid
  Models](https://arxiv.org/abs/2408.15237); Liou et al., [ReplaySSM: Cache SSM Inputs, Not
  State](https://arxiv.org/abs/2610.13778), whose name vLLM's option carries; and the model's report, Kimi Team,
  [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653).
- Rounding a layer's weights with error feedback from its inputs' statistics (1.11's input projections): Frantar et
  al., [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained
  Transformers](https://arxiv.org/abs/2210.17323).
- Images at their own size and shape (1.9): Kimi Team, [Kimi-VL Technical Report](https://arxiv.org/abs/2504.07491),
  which introduced MoonViT, the encoder Kimi K3.1's vision tower builds on; Dehghani et al., [Patch n' Pack: NaViT, a
  Vision Transformer for any Aspect Ratio and Resolution](https://arxiv.org/abs/2307.06304), whose packing of images at
  their own resolution MoonViT adopts.

Related work on keeping a conversation's context between its turns, found after the store was built (not used for
it): Gao et al., [Cost-Efficient Large Language Model Serving for Multi-turn Conversations with
CachedAttention](https://arxiv.org/abs/2403.19708) (USENIX ATC 2024); Yu, Lin and Li, [Stateful Large Language Model
Serving with Pensieve](https://arxiv.org/abs/2312.05516).

Storing the experts' scale factors in fewer bits without loss ([Packed scale factors](#packed-scale-factors), 1.2) is the idea of
MXFP4-CSF in Local Inference Lab's
[b12x](https://github.com/local-inference-lab/b12x/blob/2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88/docs/lossless-scale-compression.md)
(Luke Alonso and Martin Vit; now part of [FlashInfer](https://github.com/flashinfer-ai/flashinfer/pull/5767)): a
base per row of scale factors, a small offset per scale factor and exact exceptions. Our 2-bit copies use that code
with 2-bit offsets instead of CSF's 1 bit, so that exceptions are rare enough (46 in the model) for the kernels to
read the packed form in place; the 6-bit codes of the experts in GPU memory are Derpseek's. Related work on lossless
coding of exponents and block scales: Heilper and Singer,
[Lossless Compression of Neural Network Components](https://arxiv.org/abs/2508.19263) (2025); Fan et al.,
[ZipServ](https://arxiv.org/abs/2603.17435) (2026); Zhang et al., [DFloat11](https://arxiv.org/abs/2504.11651) (2025);
Yang et al., [ECF8](https://arxiv.org/abs/2510.02676) (2025).

## License

MIT (see LICENSE); third-party parts are listed in NOTICE. The model data on Hugging Face (the stripped copy and the
record store) is derived from Moonshot AI's Kimi K3.1 Pro and comes under Moonshot's Kimi K3.1-Pro License, which is
included with it.

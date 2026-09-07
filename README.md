# local-model-fit-profiler

A command-line tool that profiles the machine it runs on and recommends which local LLM
configurations (model x quantization x context size) actually **fit** and how fast they
will **decode**, with agent workloads in mind.

```bash
pip install -r requirements.txt
python -m profiler                       # profile, evaluate the catalog, print three ranked tables
python -m profiler --slider 0.8 --write-config ./agent-config
```

## Why people guess wrong

Picking a local model for an agent harness is not "does the GGUF file fit in VRAM".
Four axes interact, and the usual forum advice only looks at the first one:

1. **Model** - parameters, dense vs mixture-of-experts (MoE), layer/KV-head shape.
   A "35B-A3B" MoE decodes like a 3B model (only ~3B parameters are read per token) but
   must keep **all 35B** resident, so it needs the memory of a 35B model and the
   bandwidth budget of a 3B one.
2. **Quantization** - 4-bit halves the memory of 8-bit and doubles decode speed, but
   agents need *exact structure*: a tool call with a mangled JSON key fails where a chat
   answer would merely read a little worse. Whether a model has a quantization-aware
   trained (QAT) low-bit variant matters more for agents than for chat.
3. **Runtime tuning** - GPU layer offload, KV-cache precision, flash attention, number
   of parallel slots, speculative decoding. Each moves memory or speed by tens of percent.
4. **Context** - the one everyone forgets. A 20-30 turn agent loop with tool results in
   the prompt keeps growing the KV cache, and that cache **competes with the weights for
   the same memory**. For a dense 8B model the KV cache costs 128 KB per token
   (32 layers x 8 KV heads x 128 dims x K and V x 2 bytes), so a 128k-token context needs
   17.2 GB, more than the 4-bit weights themselves (4.85 GB). Reading that cache back on
   every decode step also slows generation down as the conversation gets longer.

### Why measured bandwidth beats forum configs

Decode is **bandwidth-bound, not compute-bound**: to emit one token the runtime streams
every active weight plus the whole KV cache through the memory bus once. So

```
tok/s  ~=  memory bandwidth / (active_params x bytes_per_param + kv_bytes_per_token x context)  x  efficiency
```

with an efficiency band of roughly 0.5-0.8 for good kernels. Two machines with the same
"32 GB of RAM" can differ by 3x in bandwidth (dual-channel DDR4 laptop vs. a unified-memory
desktop chip), which is why a configuration that "runs great" for one forum poster crawls
on your box. The profiler therefore **measures** the copy bandwidth with numpy (several
buffer sizes, best of N) and runs a synthetic decode step (matrix-vector products over a
few hundred MB of float32 weights) to see what fraction of that bandwidth a decode-like
access pattern really achieves on this machine. When the memory in question is discrete
GPU VRAM, which numpy cannot touch, it falls back to a small spec-sheet table and says so.

### Why concurrency trades against per-request context

Runtimes such as `llama-server` split one `--ctx-size` across `--parallel` slots, and
Ollama allocates `num_ctx` for every `OLLAMA_NUM_PARALLEL` slot. Set concurrency too high
on a small machine and either the KV cache no longer fits, or each request silently gets a
quarter of the context you thought you had: the agent's early tool results fall out of
the window and it starts repeating itself without any error message. The profiler
multiplies the KV cache by `--concurrency` and writes `--ctx-size = context x parallel`
into the generated config so the per-request context is what you asked for.

## What the tool does

1. **Profile** (`profiler/hardware.py`): CPU count/model, total and available RAM
   (psutil, else `/proc/meminfo`, `sysctl hw.memsize`, or the Win32 API), NVIDIA VRAM via
   `nvidia-smi` if present, the Apple unified-memory GPU share heuristic on macOS; then the
   copy-bandwidth benchmark and the decode-step proxy, reported next to a theoretical
   value when one is known.
2. **Catalog** (`profiler/catalog.py`): generic size classes (dense 2B/4B/8B/14B/32B/70B,
   MoE 35B-A3B and 120B-A5B, two small drafters) with layers, KV heads, head dims, max
   context, QAT flag and bit widths; `weights_bytes()` and `kv_bytes_per_token()`.
3. **Fit** (`profiler/fit.py`): for each (model, bits, context) the footprint
   `weights + KV(context x concurrency) + overhead`, where it lives (GPU, unified memory,
   partial offload, CPU, or nowhere), predicted tok/s range at full and empty context, a
   qualitative accuracy label, and whether a speculative-decoding drafter from the same
   family fits alongside.
4. **Recommend** (`profiler/recommend.py`): three buckets, *fastest / balanced / smartest*,
   driven by a `--slider` in `[0, 1]` (0 = fastest, 1 = smartest) that blends a speed score
   with a quality score. A default floor of 3 tok/s hides configurations that technically
   fit but would make an agent loop unusable (`--min-tok-s 0` shows everything).
5. **Harness config** (`profiler/harness_config.py`): `--write-config DIR` writes an
   Ollama `Modelfile` (`num_ctx`, `num_gpu`, `num_thread`, ...), a `llama-server.sh` with
   `--ctx-size`, `-ngl`, `--parallel`, KV-cache type and `--model-draft` when a drafter
   fits, and a `recommendation.json` with every candidate.

## Code map

```
local-model-fit-profiler/
├── profiler/
│   ├── __main__.py         CLI: python -m profiler [--slider] [--contexts] [--concurrency] [--kv-bits] [--json] [--write-config DIR] + what-if overrides
│   ├── hardware.py         detection (CPU, RAM, nvidia-smi, Apple unified memory), measure_bandwidth(), decode_proxy(), theoretical table
│   ├── catalog.py          ModelSpec size classes, weights_bytes(), kv_bytes_per_token(), find_drafter()
│   ├── fit.py              MemoryBudget, footprint_bytes(), bytes_per_token(), predicted_tok_s(), place(), evaluate(), evaluate_all()
│   ├── recommend.py        quality_score(), speed_score(), rank(), buckets(), table formatting
│   └── harness_config.py   render_modelfile(), render_llama_server(), write_config()
├── tests/
│   ├── test_fit.py                     fit math: 2B@4-bit ~1-2 GB, 35B MoE@4-bit vs 16 GB, @8-bit vs 64 GB, speed formula, placement, labels
│   └── test_recommend_and_config.py    slider ordering, buckets, Modelfile / llama-server contents, hardware helpers, CLI JSON
├── requirements.txt
└── pytest.ini
```

How the pieces fit: `hardware.py` produces a `HardwareProfile`; `fit.py` turns it into a
`MemoryBudget` (usable RAM/VRAM and the bandwidth that bounds each) and evaluates every
catalog entry into `FitResult`s; `recommend.py` scores and buckets them; `harness_config.py`
renders the top pick; `__main__.py` wires the steps and handles output.

```mermaid
flowchart LR
  HW["hardware.py<br/>detect CPU / RAM / VRAM / unified<br/>measure copy bandwidth + decode proxy"] --> HP["HardwareProfile"]
  HP --> MB["MemoryBudget<br/>usable RAM/VRAM, bandwidths"]
  OV["--ram-gb --vram-gb --bandwidth-gbs<br/>(what-if overrides)"] --> MB
  CAT["catalog.py<br/>ModelSpec size classes"] --> FIT
  MB --> FIT["fit.py evaluate_all()<br/>footprint = weights + KV(ctx x parallel) + overhead<br/>tok/s = bandwidth / bytes per token x 0.5-0.8"]
  FIT --> FR["FitResult per (model, bits, context)"]
  FR --> REC["recommend.py<br/>quality vs speed, --slider"]
  REC --> TAB["fastest / balanced / smartest tables"]
  REC --> TOP["top pick"]
  TOP --> HC["harness_config.py<br/>Modelfile, llama-server.sh, recommendation.json"]
  FR --> JSON["--json"]
```

## Running it

```bash
python -m profiler                                   # measure this machine, default slider 0.5
python -m profiler --slider 1.0 --top 8              # lean towards capability
python -m profiler --contexts 16384 65536 --concurrency 4 --kv-bits 8
python -m profiler --write-config ./agent-config     # Modelfile + llama-server.sh for the top pick
python -m profiler --json > profile.json             # everything, machine-readable
python -m profiler --catalog                         # print the model catalog

# what-if: plan for another machine without benchmarking
python -m profiler --no-benchmark --ram-gb 64 --bandwidth-gbs 60 --vram-gb 24 --gpu-bandwidth-gbs 1008
python -m profiler --no-benchmark --ram-gb 16 --bandwidth-gbs 45 --concurrency 4 --kv-bits 8

python -m pytest                                     # 22 tests, well under a second
```

The generated files reference GGUFs by convention (`dense-8b-Q4_K_M.gguf`); point them at
the file you actually downloaded. `llama-server` flags follow
[llama.cpp](https://github.com/ggml-org/llama.cpp) (`--ctx-size`, `-ngl`, `--parallel`,
`--flash-attn`, `--cache-type-k/v`, `--model-draft`, `--jinja` for tool-call templates);
the `Modelfile` follows [Ollama](https://github.com/ollama/ollama)'s
[Modelfile reference](https://github.com/ollama/ollama/blob/main/docs/modelfile.md).

## Sample output

On the 2-core, 4 GB sandbox this was developed in (only one configuration fits, which is
the point):

```
platform : Linux 6.8.0-136-generic (x86_64)
cpu      : Intel(R) Core(TM) Ultra 9 285K (2 logical cores)
ram      : 4.1 GB total, 3.6 GB available
bandwidth: measured copy 42.9 GB/s (best of sizes; 64 MB: 40.8, 256 MB: 42.9)
decode   : matvec proxy 41.2 GB/s -> efficiency 0.96
theory   : unknown for this memory (pass --theoretical-bandwidth to compare)
budget   : usable RAM 3.2 GB @ 43 GB/s; efficiency band 0.5-0.8
evaluated: 69 configurations (1 fit) over contexts [8192, 32768, 131072], concurrency 1, KV 16-bit

== balanced (slider 0.50) ==
model     quant   context  footprint  tok/s @ctx  accuracy                spec-dec  device  score
-------------------------------------------------------------------------------------------------
dense-2b  Q4_K_M  8k       2.7 GB     13-21       agent-safe (4-bit QAT)  no        cpu     0.37

top pick at slider 0.50: dense-2b Q4_K_M @ 8192 tokens (2.7 GB, 13-21 tok/s, agent-safe (4-bit QAT))
```

What-if for a workstation with 64 GB RAM and a 24 GB / 1008 GB/s GPU, slider 0.7:

```
budget   : usable RAM 57.6 GB @ 60 GB/s; usable VRAM 22.1 GB @ 1008 GB/s; efficiency band 0.5-0.8
evaluated: 69 configurations (52 fit) over contexts [8192, 32768, 131072], concurrency 1, KV 16-bit

== fastest (slider 0.0) ==
model        quant   context  footprint  tok/s @ctx  accuracy                                    spec-dec          device   score
dense-2b     Q4_K_M  8k       2.7 GB     306-489     agent-safe (4-bit QAT)                      no                gpu      1.00
dense-4b     Q4_K_M  8k       4.8 GB     139-222     agent-safe (4-bit QAT)                      no                gpu      0.98
dense-8b     Q4_K_M  8k       7.2 GB     85-136      chat-ok; verify tool calls (4-bit, no QAT)  yes (draft-0.5b)  gpu      0.88
moe-35b-a3b  Q4_K_M  8k       24.1 GB    82-131      risky for tool calls (4-bit, no QAT)        no                gpu+cpu  0.88

== balanced (slider 0.70) ==
model         quant   context  footprint  tok/s @ctx  accuracy                                    spec-dec          device   score
dense-14b     Q8_0    32k      22.3 GB    22-35       near-lossless (8-bit)                       yes (draft-0.5b)  gpu+cpu  0.60
dense-32b     Q4_K_M  8k       23.6 GB    12-18       chat-ok; verify tool calls (4-bit, no QAT)  yes (draft-0.5b)  gpu+cpu  0.57
moe-120b-a5b  Q4_K_M  8k       78.0 GB    11-18       agent-safe (4-bit QAT)                      no                gpu+cpu  0.57
dense-8b      Q8_0    32k      14.4 GB    39-63       near-lossless (8-bit)                       yes (draft-0.5b)  gpu      0.57

== smartest (slider 1.0) ==
model         quant   context  footprint  tok/s @ctx  accuracy                                    spec-dec          device   score
dense-32b     Q4_K_M  32k      30.4 GB    3-5         chat-ok; verify tool calls (4-bit, no QAT)  yes (draft-0.5b)  gpu+cpu  0.65
moe-120b-a5b  Q4_K_M  8k       78.0 GB    11-18       agent-safe (4-bit QAT)                      no                gpu+cpu  0.60
dense-14b     Q8_0    32k      22.3 GB    22-35       near-lossless (8-bit)                       yes (draft-0.5b)  gpu+cpu  0.58
moe-35b-a3b   Q8_0    128k     53.6 GB    3-5         near-lossless (8-bit)                       no                gpu+cpu  0.58

top pick at slider 0.70: dense-14b Q8_0 @ 32768 tokens (22.3 GB, 22-35 tok/s, near-lossless (8-bit))
  note: partial offload: ~39/40 layers on GPU, 1% of each token streams from RAM
  note: speculative decoding possible with draft-0.5b (+0.5 GB)
```

Read across the rows and the four axes show up: the 35B MoE at 4-bit is the second
fastest thing on the box (3B active) yet needs 24 GB and gets a *risky* label for tool
calls; the same model at 8-bit with a 128k context is 53.6 GB and drops to 3-5 tok/s
because every token now reads a ~13 GB KV cache; the 14B at 8-bit with 32k context is the
sweet spot, and a drafter still fits next to it.

`--write-config` for a 16 GB laptop with 4 parallel slots and an 8-bit KV cache produces:

```
# Modelfile (excerpt)
FROM ./dense-2b-Q4_K_M.gguf
PARAMETER num_ctx 8192
PARAMETER num_gpu 0
PARAMETER num_thread 2
# Concurrency is not a Modelfile setting: OLLAMA_NUM_PARALLEL controls the number of slots and
# every slot gets its own num_ctx worth of KV cache (this plan assumes 4).
# KV cache quantisation: set OLLAMA_KV_CACHE_TYPE=q8_0 in the server environment (needs flash attention).
```

```
# llama-server.sh (excerpt)
# --ctx-size is the TOTAL context shared by --parallel slots: 4 x 8192 = 32768.
# Raising --parallel without raising --ctx-size silently shrinks the context each request gets.
exec llama-server \
  --model ./dense-2b-Q4_K_M.gguf \
  --ctx-size 32768 \
  --parallel 4 \
  -ngl 0 \
  --threads 2 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --jinja \
  --host 127.0.0.1 \
  --port 8080
```

## Caveats (read before trusting a number)

* **Everything is an estimate.** Memory and bandwidth are measured; model shapes are
  generic size classes, not specific checkpoints; the 0.5-0.8 efficiency band is a
  heuristic that hides kernel quality, attention compute at long contexts, and batching.
  Use the tables to shortlist, then measure with the real runtime.
* **Discrete GPU bandwidth is not measured.** numpy runs on the CPU, so for VRAM the
  profiler uses a spec-sheet lookup (`--gpu-bandwidth-gbs` to override) and, if the GPU is
  unknown, the measured RAM bandwidth as a stated lower bound.
* **Partial offload is modelled crudely**: the fraction of the footprint that fits in VRAM
  is assumed to be the fraction of bytes served from VRAM; real runtimes place whole
  layers and keep some tensors on the CPU regardless.
* **Accuracy labels are qualitative.** They encode "bits + QAT + size class" rules of
  thumb, not measured tool-calling accuracy; verify structured output on your own tasks.
* **Concurrency does not raise per-request speed.** Parallel slots share weight reads, so
  aggregate throughput improves, but each request still sees roughly the single-stream
  estimate or less.
* **Apple unified memory** uses the common ~67-75 % wired-limit heuristic; the limit is
  tunable (`iogpu.wired_limit_mb`) and varies with macOS versions.

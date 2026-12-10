# Apple M6 (32 GB, Metal 4) — Qwen4-35B-A3B Local Benchmarks

Reproducible local inference benchmarks on an **Apple M6 Mac mini (`Mac18,5`, 12c CPU / 12c GPU, Metal 4, 32 GB Unified Memory)** using `llama.cpp 1.1.1 (build 12977)` with full raw JSON receipts, anti-loop checks (`unique_4gram_ratio`), 28K-token multi-needle retrieval, and self-verifying executable Python tasks.

Maintained by [@coldtrace_](https://x.com/coldtrace_).

## Protocol
- Server: `llama-server` `/v1/chat/completions` with model Jinja template, `temperature=0`, `top_k=1`, `cache_prompt=false`, `--cache-reuse 0`, `--reasoning-budget 0`, `-fa on`, `-ot token_embd.weight=CPU,per_layer_token_embd=CPU`
- Timing: 1 warmup call followed by **median of 3 fresh distinct prompts** per length (`unique_4gram_ratio` recorded on every run to prevent repetition-loop inflation)
- Models:
  - `unsloth/Qwen4-35B-A3B-GGUF` Dynamic 2.0 (`UD-IQ2_XXS`, `UD-IQ2_S`, `UD-IQ3_S`, each paired with its `10.73 GB` `00002-of-00002` PLE shard)
  - `kaitchup/Qwen4-35B-A3B-dondon-GGUF` (`IQ2_XXS`, `Q2_K_S`, `Q3_K_S`) + `Qwen4-35B-A3B-engram-IQ4_NL` (`11.52 GB` CPU mmap) + Qwen `1207` MTP head (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, `K=3`)

---

## Latest: Unsloth Dynamic 2.0 vs Kaitchup `dondon` — 6-Model, 15-Task Showdown (`ctx=24576`)

Size-matched head-to-head across 3 disk-footprint tiers (`~21 GB`, `~25 GB`, `~29 GB` total including PLE/engram shard) on **15 deterministic executable tasks** (`0` subjective LLM-as-judge: `10` algorithmic/systems Python tasks incl. AST-enforced no-`eval` parser & no-`csv` RFC 4180 parser, `3` structured JSON/SQLite/log tasks, `2` long-context `18K` 3-needle & `16K` 95-module bug-hunt tasks). All `90/90` `(model, task)` completions terminated cleanly with `finish_reason="stop"` (`max_tokens=3072` on Python tasks, `0` truncations).

| Model (`ctx=24576`, `temp=0`) | Total Disk | `MTL0` / `CPU` MiB | 1.4K tg | 18.2K tg | Swapouts | Python (`/10`) | Struct (`/3`) | LongCtx (`/2`) | **Total (`/15`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `dondon IQ2_XXS` | `20.52 GB` | `7,607 / 11,957` | **45.1 t/s** | **35.6 t/s** | `138,176` | `3/10` | `1/3` | `2/2` | `6/15` |
| `Unsloth UD-IQ2_XXS` | `23.40 GB` | `10,579 / 11,259` | 27.9 t/s | 26.2 t/s | `168,099` | `5/10` | `1/3` | `2/2` | `8/15` |
| `dondon Q2_K_S` | `24.52 GB` | `11,418 / 11,957` | 35.3 t/s | 34.2 t/s | `264,936` | `5/10` | `1/3` | `2/2` | `8/15` |
| **`Unsloth UD-IQ2_S`** | **`25.54 GB`** | `12,623 / 11,259` | 38.5 t/s | 31.7 t/s | `423,246` | **`7/10`** | **`3/3`** | **`2/2`** | **`12/15`** |
| `dondon Q3_K_S` | `28.53 GB` | `15,238 / 11,957` | 33.9 t/s | 26.0 t/s | `1,211,158` | **`7/10`** | `1/3` | `2/2` | `10/15` |
| `Unsloth UD-IQ3_S` | `29.81 GB` | `16,634 / 11,320` | 30.5 t/s | 35.3 t/s | `813,369` | **`7/10`** | `1/3` | `2/2` | `10/15` |

Key takeaways:
- **`Unsloth UD-IQ2_S` (`25.54 GB`) beat both larger 3-bit quants at `12/15`** — matching their `7/10` Python pass rate (including SemVer ranges and the AST-enforced no-`eval` recursive-descent parser) while being the **only** model of all 6 to pass `3/3` structured tasks (`RFC 6902` JSON Patch `~01 -> t~1` pointer unescaping + exact `total_bytes_2xx = 3892` log sum with `--reasoning-budget 0`).
- **3-bit quants tied `10/15` (`7/10`, `1/3`, `2/2`) while hitting the 32 GB swap cliff**: `dondon Q3_K_S` (`28.53 GB`) matched `Unsloth UD-IQ3_S` (`29.81 GB`) at `1.28 GB` less disk and was the **only** quant of all 6 to pass `t10_diff_patch_apply` (unified diff hunk applicator), while both 3-bit builds drove `813K–1.21M` macOS swapouts (`2–3x` higher than `UD-IQ2_S`).
- **Long-context retrieval stayed `2/2` (`100%`) across all 6 quants**, including `20.52 GB` `dondon IQ2_XXS`, on both `18K` 3-needle retrieval and `16K` 95-module inverted-lease-expiry bug hunting.

Raw data: [`results/m6_unsloth_vs_dondon_v2.json`](results/m6_unsloth_vs_dondon_v2.json) | Harness: [`scripts/bench_m6_unsloth_vs_dondon.py`](scripts/bench_m6_unsloth_vs_dondon.py)

---

## Benchmark 1: 36K Context KV-Cache Quantization (`f16` vs `q8_0` vs `q4_0`)

Because `Qwen4-35B-A3B` is a hybrid architecture (`40` total layers: `30` Gated DeltaNet recurrent layers and only `10` attention layers with KV cache), the **entire `36,864`-token `f16` KV cache + `f32` recurrent state is only `963.1 MiB` (`0.94 GiB`)**. Quantizing KV to `q8_0` saves just **`421.9 MiB` (`1.3%` of 32 GB RAM)** and slowed `Q2_K_S` 20.1K prefill from `530.7` to `430.5 tok/s` (`Q3_K_S`: `495.6` to `471.6 tok/s`).

| Quant (`ctx=36864`) | KV Type | KV + RS Buffer | 20.1K pp | 20.1K tg | 30.8K pp | 30.8K tg | 28.3K 3-Needle | Python Eval | Exact Match vs `f16` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `Q2_K_S` (13.0 GB) | `f16` (warm) | `963.1 MiB` | **530.7** | **38.2** | 446.6 | 33.0 | `3/3` | `4/5` | `6/6` (vs cold `f16`) |
| `Q2_K_S` (13.0 GB) | `q8_0` | `541.2 MiB` | 430.5 | 32.4 | 411.9 | 29.9 | `3/3` | `5/5` | `0/6` |
| `Q2_K_S` (13.0 GB) | `q4_0` | `316.2 MiB` | 467.9 | 34.4 | **481.9** | **35.3** | `3/3` | `4/5` | `0/6` |
| `Q3_K_S` (17.0 GB) | `f16` | `963.1 MiB` | **495.6** | 33.4 | **465.8** | 34.0 | `3/3` | `4/5` | baseline |
| `Q3_K_S` (17.0 GB) | `q8_0` | `541.2 MiB` | 471.6 | **35.7** | 459.3 | **34.3** | `3/3` | `4/5` | `0/6` |
| `Q3_K_S` (17.0 GB) | `q4_0` | `316.2 MiB` | 480.3 | 34.5 | 465.2 | 33.3 | `3/3` | `4/5` | `0/6` |

*Exact `llama-server -lv 4` buffer breakdown at `ctx=36864`: `f16` = `720.0 + 180.0 MiB KV + 63.09 MiB RS`; `q8_0` = `382.5 + 95.62 MiB KV + 63.09 MiB RS`; `q4_0` = `202.5 + 50.62 MiB KV + 63.09 MiB RS`.*
Raw data: [`results/m6_kv_quant_v1.json`](results/m6_kv_quant_v1.json)

---

## Benchmark 2: `dondon` Context Scaling, `1207` MTP Throughput & `temp=0` Parity (`ctx=24576`)

| Quant (Size) | 1.4K Code tg | 20.8K Code tg | Prose 1K (No-MTP → +MTP) | Peak RSS | Swapouts | Python Eval | MTP `t=0` Exact Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `IQ2_XXS` (9.0 GB) | 48.0 t/s | 39.6 t/s | `42.1 → 31.5` (`-25%`) | 10.3 GB | 70,580 | `3/5` | `0/6` |
| **`Q2_K_S` (13.0 GB)** | 40.4 t/s | **37.2 t/s** | `39.2 → 33.3` (`-15%`) | 13.7 GB | 143,592 | **`5/5`** | `0/6` |
| `Q3_K_S` (17.0 GB) | 36.6 t/s | 30.2 t/s | `31.7 → 35.4` (`+12%`) | 17.1 GB | 300,596 | **`5/5`** | `2/6` |

Raw data: [`results/m6_qwen4_bench_v2.json`](results/m6_qwen4_bench_v2.json)

---

## Reproduce Locally

```bash
python3 scripts/bench_m6_unsloth_vs_dondon.py
python3 scripts/bench_m6_kv_quant.py
python3 scripts/bench_m6_qwen4.py
```

Set `BENCH_MODELS_DIR` and `BENCH_OUT_DIR` env vars if your GGUFs live outside `/Volumes/External/bench-m6/`.

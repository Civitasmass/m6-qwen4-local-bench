#!/usr/bin/env python3
"""First-hand Apple M6 (32 GB, Metal 4) Qwen4-35B-A3B benchmark runner (v2 — chat-templated, anti-loop verified).

Measures strictly reproducible, zero-prefix-cache-cheating numbers on local llama-server:
  1) Warmup + median of 3 runs (reporting min/med/max) using real /v1/chat/completions
     (Qwen4 Jinja chat template, temperature=0, cache_prompt=false, NO ignore_eos loops,
     fresh distinct prompts per run, saving unique 4-gram ratio & output preview to prove
     zero repetition inflation!).
  2) Context scaling (code ~1K, ~4K, ~16K prompt tokens) + 512-tok decode across dondon quants:
     IQ2_XXS (9.00 GB), Q2_K_S (13.00 GB), Q3_K_S (17.01 GB) + shared Engram IQ4_NL (11.52 GB).
  3) No-MTP vs Qwen 1207 MTP drafter (--spec-type draft-mtp --spec-draft-n-max 3) on CODE vs PROSE,
     capturing exact tok/s, draft acceptance %, and SHA256 output parity.
  4) Peak RSS (GB) and macOS vm_stat pageout/swap delta to quantify the 32 GB Unified Memory cliff.
  5) 5 self-verifying Python coding/debugging tasks (temp=0) executed in isolated subprocesses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

MODELS_DIR = Path(os.environ.get("BENCH_MODELS_DIR", "/Volumes/External/bench-m6/models"))
OUT_DIR = Path(os.environ.get("BENCH_OUT_DIR", "/Volumes/External/bench-m6/results"))
ENGRAM_PATH = MODELS_DIR / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
MTP_PATH = MODELS_DIR / "mtp-Qwen4-35B-A3B-Q8_0.gguf"

QUANTS = {
    "dondon_IQ2_XXS": MODELS_DIR / "Qwen4-35B-A3B-dondon-IQ2_XXS.gguf",
    "dondon_Q2_K_S": MODELS_DIR / "Qwen4-35B-A3B-dondon-Q2_K_S.gguf",
    "dondon_Q3_K_S": MODELS_DIR / "Qwen4-35B-A3B-dondon-Q3_K_S.gguf",
}

PORT = 18081
BASE_URL = f"http://127.0.0.1:{PORT}"


def vm_stat_snapshot() -> dict[str, int]:
    out = subprocess.check_output(["vm_stat"], text=True)
    res: dict[str, int] = {}
    m_ps = re.search(r"page size of (\d+) bytes", out)
    res["page_size"] = int(m_ps.group(1)) if m_ps else 16384
    for key in ["Pageouts", "Swapins", "Swapouts", "Pages wired down", "Pages active", "Pages occupied by compressor"]:
        m = re.search(rf"{re.escape(key)}:\s+(\d+)", out)
        if m:
            res[key] = int(m.group(1))
    return res


def proc_rss_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / 1024.0, 1)
    except Exception:
        return 0.0


def wait_server_ready(proc: subprocess.Popen[str], timeout_s: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=3) as r:
                d = json.loads(r.read().decode())
                if d.get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(0.8)
    raise TimeoutError("llama-server did not become healthy in time")


def start_server(model_path: Path, use_mtp: bool, ctx_size: int = 24576, log_path: Path | None = None) -> subprocess.Popen[str]:
    cmd = [
        "/opt/homebrew/bin/llama-server",
        "--model", str(model_path),
        "--ple", str(ENGRAM_PATH),
        "-ot", "token_embd.weight=CPU,per_layer_token_embd=CPU",
        "-fa", "on",
        "--n-gpu-layers", "99",
        "--ctx-size", str(ctx_size),
        "--no-context-shift",
        "--cache-reuse", "0",
        "--reasoning-budget", "0",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--parallel", "1",
    ]
    if use_mtp:
        cmd += [
            "--model-draft", str(MTP_PATH),
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "3",
        ]
    log_f = open(log_path, "w") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    wait_server_ready(proc)
    return proc


def stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    time.sleep(1.5)


def unique_4gram_ratio(text: str) -> float:
    toks = text.split()
    if len(toks) < 8:
        return 1.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return round(len(set(grams)) / len(grams), 3)


def run_chat_timed(system_msg: str, user_msg: str, max_tokens: int = 512, seed: int = 42, timeout_s: int = 360) -> dict[str, Any]:
    payload = {
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": seed,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read().decode("utf-8"))


def make_code_chat_prompt(run_idx: int, target_tokens: int) -> tuple[str, str]:
    tasks = [
        "Implement a complete, production-ready Python 3.12 async LRU+TTL cache with singleflight request coalescing, monotonic expiry, background sweeper, and unit tests.",
        "Implement a complete Python 3.12 write-ahead log (WAL) + segmented key-value store with CRC32 framing, crash recovery replay, compaction, and unit tests.",
        "Implement a complete Python 3.12 cooperative task scheduler with priority queues, dependency DAG resolution, cancellation propagation, retry backoff, and unit tests.",
        "Implement a complete Python 3.12 streaming SQL-like query engine over JSONL files supporting projection, filter predicates, hash joins, group-by aggregations, and unit tests.",
    ]
    sys_msg = "You are a senior systems engineer. Write thorough, clean Python code with docstrings and edge-case handling. Write at least 600 tokens of working code."
    salt = hashlib.md5(f"code-v2-{run_idx}-{target_tokens}".encode()).hexdigest()[:8]
    parts = [f"Context codebase snapshot (run={run_idx}, id={salt}):\n\n```python\n"]
    block_tpl = (
        "class NodeShard_{i}:\n"
        "    def __init__(self, slots: int = 64, seed: int = {s}):\n"
        "        self.slots = slots\n"
        "        self.seed = seed\n"
        "        self.weights = [((j * 29 + seed) % 89) + 1 for j in range(slots)]\n"
        "    def route(self, key: str) -> int:\n"
        "        h = self.seed\n"
        "        for ch in key:\n"
        "            h = (h * 131 + ord(ch)) & 0xFFFFFFFF\n"
        "        return h % self.slots\n\n"
    )
    approx_chars = int(target_tokens * 3.5)
    i = 0
    while sum(len(p) for p in parts) < approx_chars:
        parts.append(block_tpl.format(i=i, s=run_idx * 1009 + i))
        i += 1
    parts.append(f"```\n\nTask: {tasks[run_idx % len(tasks)]}\n")
    return sys_msg, "".join(parts)


def make_prose_chat_prompt(run_idx: int, target_tokens: int) -> tuple[str, str]:
    topics = [
        ("distributed consensus in geo-replicated storage clusters", "Explain how leader leases, clock skew bounds, and read-after-write consistency interact during cross-region network partitions. Give concrete failure scenarios and operational mitigations."),
        ("GPU memory hierarchies and warp scheduling under irregular MoE routing", "Explain why sparse Mixture-of-Experts decode shifts from compute-bound to memory-bandwidth-bound, how L2 cache thrashing and bank conflicts arise, and what kernel fusion fixes vs leaves behind."),
        ("Linux page cache eviction vs O_DIRECT when streaming model weights from NVMe", "Explain when OS readahead and page-cache residency beat O_DIRECT under memory pressure, and when double-buffering causes silent latency cliffs."),
        ("compiler register allocation and instruction scheduling on wide out-of-order cores", "Explain how spill code interacts with store-to-load forwarding, why graph-coloring heuristics diverge from linear scan in JITs, and how hardware renaming hides vs exposes register pressure."),
    ]
    topic, ask = topics[run_idx % len(topics)]
    sys_msg = "You are a technical author writing a deep-dive engineering essay in clear prose paragraphs (no bullet lists, no code blocks). Write at least 600 words."
    salt = hashlib.md5(f"prose-v2-{run_idx}-{target_tokens}".encode()).hexdigest()[:8]
    parts = [f"Background dossier #{run_idx} (ref={salt}) on {topic}:\n\n"]
    para_tpl = (
        "Note {i}: Field telemetry from cluster #{s} studying {topic} showed median response latency remaining stable "
        "until concurrent burst depth crossed seventy percent of available bandwidth, at which point queueing jitter, "
        "metadata lock contention, and background reclaim loops amplified tail latency by an order of magnitude.\n\n"
    )
    approx_chars = int(target_tokens * 4.2)
    i = 0
    while sum(len(p) for p in parts) < approx_chars:
        parts.append(para_tpl.format(i=i, topic=topic, s=run_idx * 997 + i))
        i += 1
    parts.append(f"\nPrompt: {ask}\n")
    return sys_msg, "".join(parts)


CODING_TASKS = [
    {
        "id": "t1_interval_merge_gaps",
        "prompt": (
            "Write a Python function `uncovered_gaps(intervals: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]` "
            "that takes half-open intervals `[a, b)` (possibly unsorted, overlapping, empty `a >= b`, or extending outside `[start, end)`) "
            "and returns the sorted minimal list of uncovered half-open gaps inside `[start, end)`. "
            "If `start >= end`, return `[]`."
        ),
        "tests": (
            "assert uncovered_gaps([(1, 3), (2, 5), (7, 9)], 0, 10) == [(0, 1), (5, 7), (9, 10)]\n"
            "assert uncovered_gaps([(-5, 2), (10, 20), (4, 4), (6, 3)], 0, 10) == [(2, 10)]\n"
            "assert uncovered_gaps([(0, 10)], 0, 10) == []\n"
            "assert uncovered_gaps([], 3, 7) == [(3, 7)]\n"
            "assert uncovered_gaps([(1, 5)], 5, 5) == []\n"
            "assert uncovered_gaps([(2, 4), (4, 6), (6, 8)], 2, 8) == []\n"
        ),
    },
    {
        "id": "t2_lru_ttl_evict",
        "prompt": (
            "Write a Python class `TTLLRUCache` with `__init__(self, capacity: int)`, "
            "`put(self, key: str, value: int, ttl: float, now: float) -> None`, and "
            "`get(self, key: str, now: float) -> int | None`. "
            "An entry expires when `now >= expire_at` (where `expire_at = put_now + ttl`). "
            "If `ttl <= 0`, `put` deletes any existing entry for `key` and stores nothing. "
            "Before evicting the least-recently-used live key on capacity overflow, purge all expired keys at `now`. "
            "Updating an existing key refreshes its recency and expiry. `get` on an expired key deletes it and returns `None`."
        ),
        "tests": (
            "c = TTLLRUCache(2)\n"
            "c.put('a', 1, 5.0, now=0.0)\n"
            "c.put('b', 2, 10.0, now=1.0)\n"
            "assert c.get('a', now=2.0) == 1\n"
            "c.put('c', 3, 10.0, now=5.0)\n"
            "assert c.get('a', now=5.0) is None\n"
            "assert c.get('b', now=5.0) == 2\n"
            "assert c.get('c', now=5.0) == 3\n"
            "c.put('d', 4, 10.0, now=6.0)\n"
            "assert c.get('b', now=6.0) is None\n"
            "assert c.get('c', now=6.0) == 3 and c.get('d', now=6.0) == 4\n"
            "c.put('c', 99, 0.0, now=7.0)\n"
            "assert c.get('c', now=7.0) is None\n"
        ),
    },
    {
        "id": "t3_cron_expr_parser",
        "prompt": (
            "Write a Python function `expand_cron_field(expr: str, min_val: int, max_val: int) -> list[int]` "
            "supporting comma-separated terms of `*`, `*/step`, `a`, `a-b`, and `a-b/step`. "
            "Return sorted unique ints within `[min_val, max_val]`. Raise `ValueError` on invalid syntax, "
            "step <= 0, out-of-range numbers, or inverted range `a > b`."
        ),
        "tests": (
            "assert expand_cron_field('*/15', 0, 59) == [0, 15, 30, 45]\n"
            "assert expand_cron_field('1-5/2,4,10-12', 0, 23) == [1, 3, 4, 5, 10, 11, 12]\n"
            "assert expand_cron_field('*', 1, 4) == [1, 2, 3, 4]\n"
            "for bad in ['*/0', '5-2', '60', '1-10/0', 'a', '1,,2', '']:\n"
            "    try:\n"
            "        expand_cron_field(bad, 0, 59)\n"
            "        raise AssertionError(f'should fail: {bad}')\n"
            "    except ValueError:\n"
            "        pass\n"
        ),
    },
    {
        "id": "t4_topo_lex_cycle",
        "prompt": (
            "Write a Python function `lex_topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
            "where `(u, v)` means `u` must come before `v`. Return the lexicographically smallest valid topological ordering "
            "of all nodes in `nodes` (ignoring duplicate edges). Raise `ValueError` if a cycle exists or an edge references "
            "an unknown node."
        ),
        "tests": (
            "assert lex_topo_sort(['c', 'a', 'b', 'd'], [('c', 'b'), ('a', 'b'), ('a', 'b')]) == ['a', 'c', 'b', 'd']\n"
            "assert lex_topo_sort(['x', 'y'], []) == ['x', 'y']\n"
            "for bad_n, bad_e in [(['a', 'b'], [('a', 'b'), ('b', 'a')]), (['a'], [('a', 'z')]), (['a'], [('a', 'a')])]:\n"
            "    try:\n"
            "        lex_topo_sort(bad_n, bad_e)\n"
            "        raise AssertionError('should raise ValueError')\n"
            "    except ValueError:\n"
            "        pass\n"
        ),
    },
    {
        "id": "t5_token_bucket_rate",
        "prompt": (
            "Write a Python class `TokenBucket` with `__init__(self, rate: float, capacity: float, start_time: float = 0.0)` "
            "(starts full at `capacity`) and `consume(self, tokens: float, now: float) -> tuple[bool, float]`. "
            "Refills linearly at `rate` tokens/sec up to `capacity` (if `now < last_time`, treat elapsed as 0). "
            "If `tokens <= current_tokens`, deducts `tokens` and returns `(True, 0.0)`. "
            "Otherwise does NOT deduct tokens and returns `(False, wait_seconds)` where `wait_seconds` is exact seconds "
            "until `tokens` would be available (`float('inf')` if `tokens > capacity` or `rate <= 0`)."
        ),
        "tests": (
            "tb = TokenBucket(rate=2.0, capacity=5.0, start_time=10.0)\n"
            "ok, w = tb.consume(3.0, now=10.0)\n"
            "assert ok and w == 0.0\n"
            "ok, w = tb.consume(4.0, now=10.5)\n"
            "assert (not ok) and abs(w - 0.5) < 1e-9\n"
            "ok, w = tb.consume(4.0, now=11.0)\n"
            "assert ok and w == 0.0\n"
            "ok, w = tb.consume(6.0, now=20.0)\n"
            "assert (not ok) and w == float('inf')\n"
        ),
    },
]


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def eval_python_code(code: str, tests: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n\n# --- TESTS ---\n" + tests + "\nprint('PASS')\n")
        path = tf.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and "PASS" in proc.stdout:
            return True, "PASS"
        return False, (proc.stderr or proc.stdout).strip()[:400]
    except Exception as e:
        return False, str(e)[:400]
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    pps = [r["prompt_per_second"] for r in runs]
    tgs = [r["predicted_per_second"] for r in runs]
    out: dict[str, Any] = {
        "n_runs": len(runs),
        "prompt_tokens_med": int(statistics.median([r["prompt_n"] for r in runs])),
        "pred_tokens_med": int(statistics.median([r["predicted_n"] for r in runs])),
        "pp_med": round(statistics.median(pps), 2),
        "pp_min": round(min(pps), 2),
        "pp_max": round(max(pps), 2),
        "tg_med": round(statistics.median(tgs), 2),
        "tg_min": round(min(tgs), 2),
        "tg_max": round(max(tgs), 2),
        "uniq_4gram_min": min(r["unique_4gram_ratio"] for r in runs),
        "output_hashes": [r["output_sha256"][:12] for r in runs],
    }
    draft_rates = [r["draft_accept_pct"] for r in runs if r.get("draft_accept_pct") is not None]
    if draft_rates:
        out["draft_accept_pct_med"] = round(statistics.median(draft_rates), 2)
    return out


def bench_one_config(name: str, model_path: Path, use_mtp: bool, run_ctx_sweep: bool, run_coding: bool) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / f"server_v2_{name}_{'mtp' if use_mtp else 'nomtp'}.log"
    vm0 = vm_stat_snapshot()
    print(f"\n=== STARTING {name} (use_mtp={use_mtp}) ===", flush=True)
    proc = start_server(model_path, use_mtp=use_mtp, ctx_size=24576, log_path=log_path)
    result: dict[str, Any] = {
        "quant": name,
        "model_file": model_path.name,
        "model_gb": round(model_path.stat().st_size / 1e9, 2),
        "engram_gb": round(ENGRAM_PATH.stat().st_size / 1e9, 2),
        "use_mtp": use_mtp,
        "rss_after_load_mb": proc_rss_mb(proc.pid),
    }
    peak_rss = result["rss_after_load_mb"]
    try:
        # Warmup (128 tok, discarded)
        w_sys, w_usr = make_code_chat_prompt(99, 512)
        _ = run_chat_timed(w_sys, w_usr, max_tokens=128, seed=42)
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))

        for kind, fn in [("code_1k", make_code_chat_prompt), ("prose_1k", make_prose_chat_prompt)]:
            runs = []
            for r_i in range(3):
                s_msg, u_msg = fn(r_i + 1, 1024)
                resp = run_chat_timed(s_msg, u_msg, max_tokens=512, seed=42)
                peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
                content = resp["choices"][0]["message"].get("content") or ""
                tim = resp.get("timings") or {}
                draft_n = tim.get("draft_n", 0) or 0
                draft_acc = tim.get("draft_n_accepted", 0) or 0
                u4 = unique_4gram_ratio(content)
                runs.append({
                    "run": r_i + 1,
                    "prompt_n": tim.get("prompt_n", 0),
                    "predicted_n": tim.get("predicted_n", 0),
                    "prompt_per_second": round(float(tim.get("prompt_per_second", 0.0)), 2),
                    "predicted_per_second": round(float(tim.get("predicted_per_second", 0.0)), 2),
                    "draft_n": draft_n,
                    "draft_n_accepted": draft_acc,
                    "draft_accept_pct": round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else None,
                    "unique_4gram_ratio": u4,
                    "output_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    "preview": content[:140].replace("\n", " "),
                })
                print(f"  [{name} mtp={use_mtp}] {kind} r{r_i+1}: pp={runs[-1]['prompt_per_second']} tg={runs[-1]['predicted_per_second']} acc={runs[-1]['draft_accept_pct']} u4={u4} n={runs[-1]['predicted_n']}", flush=True)
            result[kind] = summarize_runs(runs)
            result[f"{kind}_raw"] = runs

        if run_ctx_sweep:
            for ctx_tok, label in [(4096, "code_4k"), (16384, "code_16k")]:
                runs = []
                for r_i in range(3):
                    s_msg, u_msg = make_code_chat_prompt(r_i + 10, ctx_tok)
                    resp = run_chat_timed(s_msg, u_msg, max_tokens=512, seed=42)
                    peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
                    content = resp["choices"][0]["message"].get("content") or ""
                    tim = resp.get("timings") or {}
                    draft_n = tim.get("draft_n", 0) or 0
                    draft_acc = tim.get("draft_n_accepted", 0) or 0
                    u4 = unique_4gram_ratio(content)
                    runs.append({
                        "run": r_i + 1,
                        "prompt_n": tim.get("prompt_n", 0),
                        "predicted_n": tim.get("predicted_n", 0),
                        "prompt_per_second": round(float(tim.get("prompt_per_second", 0.0)), 2),
                        "predicted_per_second": round(float(tim.get("predicted_per_second", 0.0)), 2),
                        "draft_n": draft_n,
                        "draft_n_accepted": draft_acc,
                        "draft_accept_pct": round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else None,
                        "unique_4gram_ratio": u4,
                        "output_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    })
                    print(f"  [{name} mtp={use_mtp}] {label} r{r_i+1}: pp={runs[-1]['prompt_per_second']} tg={runs[-1]['predicted_per_second']} u4={u4}", flush=True)
                result[label] = summarize_runs(runs)

        if run_coding:
            eval_rows = []
            passed = 0
            for task in CODING_TASKS:
                resp = run_chat_timed(
                    "You are a concise Python engineer. Return only a single fenced ```python code block implementing the requested function(s) with no external packages.",
                    task["prompt"],
                    max_tokens=1200,
                    seed=42,
                )
                content = resp["choices"][0]["message"].get("content") or ""
                code = extract_python_code(content)
                ok, msg = eval_python_code(code, task["tests"])
                if ok:
                    passed += 1
                eval_rows.append({"id": task["id"], "pass": ok, "msg": msg, "code_len": len(code)})
                print(f"  [{name}] EVAL {task['id']}: {'PASS' if ok else 'FAIL'} ({msg[:80]})", flush=True)
            result["coding_eval"] = {"passed": passed, "total": len(CODING_TASKS), "tasks": eval_rows}
    finally:
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
        stop_server(proc)
    vm1 = vm_stat_snapshot()
    result["peak_rss_gb"] = round(peak_rss / 1024.0, 2)
    result["pageouts_delta"] = vm1.get("Pageouts", 0) - vm0.get("Pageouts", 0)
    result["swapouts_delta"] = vm1.get("Swapouts", 0) - vm0.get("Swapouts", 0)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quants", nargs="+", default=["dondon_IQ2_XXS", "dondon_Q2_K_S", "dondon_Q3_K_S"])
    ap.add_argument("--out", default=str(OUT_DIR / "m6_qwen4_bench_v2.json"))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    llama_ver = subprocess.check_output(["/opt/homebrew/bin/llama-cli", "--version"], stderr=subprocess.STDOUT, text=True)
    summary: dict[str, Any] = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": "Apple M6 (Mac18,5, 12c CPU / 12c GPU, Metal 4, 32 GB Unified Memory)",
        "protocol": "llama-server /v1/chat/completions, Jinja template, temp=0, cache_prompt=false, warmup+median of 3 fresh prompts, -fa on, -ot token_embd.weight=CPU,per_layer_token_embd=CPU",
        "llama_version_tail": llama_ver.strip().splitlines()[-3:],
        "runs": [],
    }
    for q in args.quants:
        mpath = QUANTS[q]
        if not mpath.exists():
            print(f"SKIP {q}: missing {mpath}", flush=True)
            continue
        r_nomtp = bench_one_config(q, mpath, use_mtp=False, run_ctx_sweep=True, run_coding=True)
        summary["runs"].append(r_nomtp)
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if MTP_PATH.exists():
            r_mtp = bench_one_config(q, mpath, use_mtp=True, run_ctx_sweep=(q == "dondon_Q2_K_S"), run_coding=False)
            code_match = r_nomtp["code_1k"]["output_hashes"] == r_mtp["code_1k"]["output_hashes"]
            prose_match = r_nomtp["prose_1k"]["output_hashes"] == r_mtp["prose_1k"]["output_hashes"]
            r_mtp["parity_vs_nomtp"] = {"code_1k_exact": code_match, "prose_1k_exact": prose_match}
            summary["runs"].append(r_mtp)
            Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK COMPLETE ->", args.out, "===", flush=True)


if __name__ == "__main__":
    main()

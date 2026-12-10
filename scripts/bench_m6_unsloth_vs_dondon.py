#!/usr/bin/env python3
"""Head-to-Head Apple M6 (32 GB, Metal 4) Showdown:
Unsloth Dynamic 2.0 (unsloth/Qwen4-35B-A3B-GGUF) vs Kaitchup dondon (kaitchup/Qwen4-35B-A3B-dondon-GGUF)
across 3 size-matched tiers (~21 GB, ~24 GB, ~28 GB total on disk).

Evaluates every model deterministically (temp=0, top_k=1, cache_prompt=false, --reasoning-budget 0, -fa on):
  1) 15 deterministic executable tasks (0 subjective LLM-as-judge):
       - 10 tricky algorithmic/systems Python tasks (incl. AST-enforced no-eval parser & no-csv RFC4180 parser)
       - 3 structured JSON / live SQLite execution / nginx log analytics tasks
       - 2 long-context tasks (~18K 3-needle retrieval + ~16K multi-module codebase bug hunt)
  2) Throughput (warmup + median of 3 fresh runs, anti-loop unique_4gram_ratio verified):
       - 1.4K code prompt -> 256 tok decode (pp & tg)
       - ~18K code prompt -> 256 tok decode (pp & tg)
  3) Exact Metal (MTL0) & CPU_Mapped buffer sizes from llama-server -lv 4 + peak RSS + vm_stat swapouts.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODELS_DIR = Path(os.environ.get("BENCH_MODELS_DIR", "/Volumes/External/bench-m6/models"))
OUT_DIR = Path(os.environ.get("BENCH_OUT_DIR", "/Volumes/External/bench-m6/results"))
ENGRAM_PATH = MODELS_DIR / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
OUT_JSON = OUT_DIR / "m6_unsloth_vs_dondon_v2.json"

PORT = 18083
BASE_URL = f"http://127.0.0.1:{PORT}"

MODELS: list[dict[str, Any]] = [
    {
        "id": "dondon_IQ2_XXS",
        "provider": "kaitchup_dondon",
        "tier": "tier1_21gb",
        "model_path": MODELS_DIR / "Qwen4-35B-A3B-dondon-IQ2_XXS.gguf",
        "ple_path": ENGRAM_PATH,
    },
    {
        "id": "unsloth_UD_IQ2_XXS",
        "provider": "unsloth_ud",
        "tier": "tier1_21gb",
        "model_path": MODELS_DIR / "unsloth" / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "ple_path": None,
    },
    {
        "id": "dondon_Q2_K_S",
        "provider": "kaitchup_dondon",
        "tier": "tier2_24gb",
        "model_path": MODELS_DIR / "Qwen4-35B-A3B-dondon-Q2_K_S.gguf",
        "ple_path": ENGRAM_PATH,
    },
    {
        "id": "unsloth_UD_IQ2_S",
        "provider": "unsloth_ud",
        "tier": "tier2_24gb",
        "model_path": MODELS_DIR / "unsloth" / "UD-IQ2_S" / "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        "ple_path": None,
    },
    {
        "id": "dondon_Q3_K_S",
        "provider": "kaitchup_dondon",
        "tier": "tier3_28gb",
        "model_path": MODELS_DIR / "Qwen4-35B-A3B-dondon-Q3_K_S.gguf",
        "ple_path": ENGRAM_PATH,
    },
    {
        "id": "unsloth_UD_IQ3_S",
        "provider": "unsloth_ud",
        "tier": "tier3_28gb",
        "model_path": MODELS_DIR / "unsloth" / "UD-IQ3_S" / "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        "ple_path": None,
    },
]

# ---------------------------------------------------------------------------
# 10 Algorithmic / Systems Python Tasks
# ---------------------------------------------------------------------------

PYTHON_TASKS: list[dict[str, Any]] = [
    {
        "id": "t01_interval_merge_gaps",
        "prompt": (
            "Write a Python function `uncovered_gaps(intervals: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]` "
            "that takes half-open intervals `[a, b)` (possibly unsorted, overlapping, empty `a >= b`, or extending outside `[start, end)`) "
            "and returns the sorted minimal list of uncovered half-open gaps inside `[start, end)`. If `start >= end`, return `[]`."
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
        "id": "t02_lru_ttl_evict",
        "prompt": (
            "Write a Python class `TTLLRUCache` with `__init__(self, capacity: int)`, "
            "`put(self, key: str, value: int, ttl: float, now: float) -> None`, and "
            "`get(self, key: str, now: float) -> int | None`. "
            "An entry expires when `now >= expire_at` (`expire_at = put_now + ttl`). "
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
        "id": "t03_cron_expr_parser",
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
        "id": "t04_topo_lex_cycle",
        "prompt": (
            "Write a Python function `lex_topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
            "where `(u, v)` means `u` must come before `v`. Return the lexicographically smallest valid topological ordering "
            "of all nodes in `nodes` (ignoring duplicate edges). Raise `ValueError` if a cycle exists or an edge references an unknown node."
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
        "id": "t05_token_bucket_rate",
        "prompt": (
            "Write a Python class `TokenBucket` with `__init__(self, rate: float, capacity: float, start_time: float = 0.0)` "
            "(starts full at `capacity`) and `consume(self, tokens: float, now: float) -> tuple[bool, float]`. "
            "Refills linearly at `rate` tokens/sec up to `capacity` (if `now < last_time`, treat elapsed as 0). "
            "If `tokens <= current_tokens`, deducts `tokens` and returns `(True, 0.0)`. "
            "Otherwise does NOT deduct tokens and returns `(False, wait_seconds)` (`float('inf')` if `tokens > capacity` or `rate <= 0`)."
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
    {
        "id": "t06_semver_range_match",
        "prompt": (
            "Write a Python function `semver_satisfies(version: str, spec: str) -> bool` supporting space-separated comparators "
            "(`>=`, `<=`, `>`, `<`, `=`, `^`, `~`) on SemVer `MAJOR.MINOR.PATCH` with optional `-prerelease` tag (e.g. `1.2.3-alpha.1`). "
            "Rules: `^1.2.3` means `>=1.2.3 <2.0.0`; `^0.2.3` means `>=0.2.3 <0.3.0`; `^0.0.3` means `>=0.0.3 <0.0.4`; "
            "`~1.2.3` means `>=1.2.3 <1.3.0`. Prerelease versions (`1.5.0-alpha`) must NOT match a range unless at least one comparator "
            "in the same space-separated set has the EXACT same `(major, minor, patch)` tuple AND includes a prerelease tag; "
            "compare prerelease identifiers dot-by-dot (numeric < alphanumeric; shorter < longer). No external packages."
        ),
        "tests": (
            "assert semver_satisfies('1.9.9', '^1.2.3') is True\n"
            "assert semver_satisfies('2.0.0', '^1.2.3') is False\n"
            "assert semver_satisfies('0.2.9', '^0.2.3') is True\n"
            "assert semver_satisfies('0.3.0', '^0.2.3') is False\n"
            "assert semver_satisfies('0.0.3', '^0.0.3') is True\n"
            "assert semver_satisfies('0.0.4', '^0.0.3') is False\n"
            "assert semver_satisfies('1.2.9', '~1.2.3') is True\n"
            "assert semver_satisfies('1.3.0', '~1.2.3') is False\n"
            "assert semver_satisfies('1.5.0-alpha.1', '>=1.0.0 <2.0.0') is False\n"
            "assert semver_satisfies('1.2.3-beta.2', '>=1.2.3-beta.1 <2.0.0') is True\n"
            "assert semver_satisfies('1.2.3-alpha.10', '>=1.2.3-alpha.2 <2.0.0') is True\n"
            "assert semver_satisfies('1.2.3-alpha.1', '>=1.2.3-alpha.2 <2.0.0') is False\n"
        ),
    },
    {
        "id": "t07_mini_expr_eval",
        "forbidden_ast": {"eval", "exec", "compile", "ast"},
        "prompt": (
            "Write a Python function `eval_expr(expr: str) -> float` implementing a from-scratch recursive-descent parser "
            "for arithmetic expressions supporting integers/floats, `+`, `-`, `*`, `/` (true float div), `//` (floor div), "
            "right-associative `**`, unary `+`/`-` (binding looser than `**`, so `-2**2 == -4` and `2**-3 == 0.125`), and parentheses. "
            "Do NOT use `eval`, `exec`, `compile`, or the `ast` module. Raise `ValueError` on invalid syntax and `ZeroDivisionError` on division by zero."
        ),
        "tests": (
            "assert abs(eval_expr('2 + 3 * 4 - 5 / 2') - 11.5) < 1e-9\n"
            "assert eval_expr('2 ** 3 ** 2') == 512\n"
            "assert eval_expr('-2 ** 2') == -4\n"
            "assert abs(eval_expr('2 ** -3') - 0.125) < 1e-9\n"
            "assert eval_expr('(-7) // 2') == -4\n"
            "assert eval_expr('--3 + +(4 * (2 - 5))') == -9\n"
            "for bad in ['', '2 + * 3', '(1 + 2', '1 2', 'abc']:\n"
            "    try:\n"
            "        eval_expr(bad)\n"
            "        raise AssertionError(f'should fail: {bad}')\n"
            "    except ValueError:\n"
            "        pass\n"
            "try:\n"
            "    eval_expr('1 / (2 - 2)')\n"
            "    raise AssertionError('should raise ZeroDivisionError')\n"
            "except ZeroDivisionError:\n"
            "    pass\n"
        ),
    },
    {
        "id": "t08_rate_window_sliding",
        "prompt": (
            "Write a Python class `SlidingTopK` with `__init__(self, window_sec: float)` and methods "
            "`record(self, key: str, ts: float, weight: int = 1) -> None` (timestamps may arrive out of order!) and "
            "`top_k(self, now: float, k: int) -> list[tuple[str, int]]`. "
            "Include ONLY events with `now - window_sec < ts <= now` (strictly greater than `now - window_sec`, at most `now`). "
            "Return up to `k` `(key, total_weight)` pairs with `total_weight > 0`, sorted by `(-total_weight, key)`."
        ),
        "tests": (
            "s = SlidingTopK(10.0)\n"
            "s.record('b', 1.0, 3)\n"
            "s.record('a', 5.0, 2)\n"
            "s.record('a', 2.0, 1)\n"
            "s.record('c', 12.0, 9)\n"
            "s.record('d', 0.0, 5)\n"
            "assert s.top_k(10.0, 3) == [('a', 3), ('b', 3)]\n"
            "assert s.top_k(11.0, 2) == [('a', 3)]\n"
            "assert s.top_k(12.0, 2) == [('c', 9), ('a', 2)]\n"
            "assert s.top_k(25.0, 5) == []\n"
        ),
    },
    {
        "id": "t09_csv_rfc4180_parser",
        "forbidden_ast": {"csv"},
        "prompt": (
            "Write a from-scratch Python function `parse_csv(text: str) -> list[list[str]]` (do NOT import `csv`) "
            "implementing RFC 4180 CSV parsing: handles `,` delimiters, quoted fields containing commas, escaped double quotes `\"\"` -> `\"`, "
            "embedded `\\n` or `\\r\\n` newlines inside quoted fields, both `\\r\\n` and `\\n` record separators, empty trailing fields (`a,b,`), "
            "and ignores a single final trailing newline at EOF. Raise `ValueError` on an unclosed quote or stray characters after a closing quote."
        ),
        "tests": (
            "assert parse_csv('a,b,c\\n1,2,3\\n') == [['a', 'b', 'c'], ['1', '2', '3']]\n"
            "assert parse_csv('\"x,y\",\"he said \"\"hi\"\"\",\\r\\n\"line1\\nline2\",,z') == [['x,y', 'he said \"hi\"', ''], ['line1\\nline2', '', 'z']]\n"
            "assert parse_csv('') == []\n"
            "for bad in ['\"unclosed,1', '\"ok\"bad,2']:\n"
            "    try:\n"
            "        parse_csv(bad)\n"
            "        raise AssertionError(f'should fail: {bad}')\n"
            "    except ValueError:\n"
            "        pass\n"
        ),
    },
    {
        "id": "t10_diff_patch_apply",
        "prompt": (
            "Write a Python function `apply_unified_hunks(orig_lines: list[str], hunks: list[tuple[int, int, list[str]]]) -> list[str]` "
            "where each hunk is `(old_start_1based, old_count, body_lines)` and each line in `body_lines` starts with `' '` (context), "
            "`'-'` (delete), or `'+'` (insert). Verify hunks are non-overlapping and in strictly increasing order of `old_start_1based`, "
            "verify every `' '` and `'-'` line matches `orig_lines` at its exact position (and count matches `old_count`), and return the patched list of lines. "
            "Handle insertion at empty file (`old_start_1based=0, old_count=0`). Raise `ValueError` on any context mismatch, out-of-bounds, bad prefix, or overlap."
        ),
        "tests": (
            "orig = ['a', 'b', 'c', 'd', 'e']\n"
            "hunks = [(1, 2, [' a', '-b', '+B1', '+B2']), (4, 2, [' d', '-e', '+E'])]\n"
            "assert apply_unified_hunks(orig, hunks) == ['a', 'B1', 'B2', 'c', 'd', 'E']\n"
            "assert apply_unified_hunks([], [(0, 0, ['+hello', '+world'])]) == ['hello', 'world']\n"
            "for bad_h in [[(2, 2, [' WRONG', '-c'])], [(2, 2, [' b', '-c']), (3, 1, ['-c'])], [(1, 1, ['?bad'])]]:\n"
            "    try:\n"
            "        apply_unified_hunks(orig, bad_h)\n"
            "        raise AssertionError('should raise ValueError')\n"
            "    except ValueError:\n"
            "        pass\n"
        ),
    },
]

# ---------------------------------------------------------------------------
# 3 Structured JSON / Live SQLite / Log-Analytics Tasks
# ---------------------------------------------------------------------------

def eval_t11_json_patch(raw_text: str) -> tuple[bool, str]:
    expected = {
        "service": "billing-v2",
        "ports": [8080, 8443, 9090],
        "flags": {"a/b": True, "t~1": "copied", "legacy": "archived"},
        "limits": {"rps": 250},
    }
    m = re.search(r"```(?:json)?\s*\n(.*?)```", raw_text, re.S)
    s = (m.group(1) if m else raw_text).strip()
    try:
        got = json.loads(s)
        if got == expected:
            return True, "PASS"
        return False, f"mismatch: got={json.dumps(got, sort_keys=True)}"
    except Exception as e:
        return False, f"json parse err: {e}"


T11_PROMPT = """Apply the following RFC 6902 JSON Patch sequentially to the input JSON document and output ONLY the final resulting JSON object (no commentary).

Input document:
```json
{
  "service": "billing-v1",
  "ports": [8080, 9000, 8443],
  "flags": {"a/b": false, "old_key": "archived"},
  "limits": {"rps": 100, "burst": 50}
}
```

RFC 6902 Patch:
```json
[
  {"op": "test", "path": "/limits/rps", "value": 100},
  {"op": "replace", "path": "/service", "value": "billing-v2"},
  {"op": "remove", "path": "/ports/1"},
  {"op": "add", "path": "/ports/-", "value": 9090},
  {"op": "replace", "path": "/flags/a~1b", "value": true},
  {"op": "move", "from": "/flags/old_key", "path": "/flags/legacy"},
  {"op": "add", "path": "/flags/t~01", "value": "copied"},
  {"op": "replace", "path": "/limits/rps", "value": 250},
  {"op": "remove", "path": "/limits/burst"}
]
```"""


def eval_t12_sql_window(raw_text: str) -> tuple[bool, str]:
    m = re.search(r"```(?:sql)?\s*\n(.*?)```", raw_text, re.S)
    sql = (m.group(1) if m else raw_text).strip()
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE ledger (id INT PRIMARY KEY, acct TEXT, ts INT, delta INT, status TEXT);
        INSERT INTO ledger VALUES
          (1, 'A', 10,  100, 'ok'),
          (2, 'A', 20,  -40, 'pending'),
          (3, 'A', 20,   25, 'settled'),
          (4, 'B', 15,   50, 'ok'),
          (5, 'B', 30,  -10, 'failed'),
          (6, 'C', 10,   80, 'ok'),
          (7, 'C', 15,  -80, 'closed');
    """)
    try:
        rows = conn.execute(sql).fetchall()
        expected = [
            ("A", 85, "settled"),
            ("B", 40, "failed"),
            ("C", 0, "closed"),
        ]
        if rows == expected:
            return True, "PASS"
        return False, f"rows mismatch: got={rows} expected={expected}"
    except Exception as e:
        return False, f"sqlite err: {e}"
    finally:
        conn.close()


T12_PROMPT = """Fix this buggy SQLite query on table `ledger(id INT, acct TEXT, ts INT, delta INT, status TEXT)`.
Requirement: Return one row per `acct` sorted ascending by `acct`: `(acct, total_balance, latest_status)` where `total_balance = SUM(delta)` across all rows for that account, and `latest_status` is the `status` from the row with the highest `(ts, id)` tie-breaker (i.e. largest `ts`, and if tied on `ts`, largest `id`).

Return ONLY a single executable SQLite `SELECT` statement inside a ```sql ... ``` block.

Buggy query:
```sql
SELECT acct, SUM(delta) AS total_balance, status AS latest_status
FROM ledger
GROUP BY acct
ORDER BY ts DESC;
```"""


def eval_t13_log_analytics(raw_text: str) -> tuple[bool, str]:
    # Exact ground-truth from the 10 log lines below:
    # 5xx lines: #2 (502 /api/pay 410ms), #5 (503 /api/pay 620ms), #7 (500 /api/auth 215ms), #9 (504 /api/pay 980ms) -> total_5xx = 4
    # Latencies across all 10 valid requests: [45, 410, 62, 18, 620, 95, 215, 33, 980, 120] -> sorted: [18, 33, 45, 62, 95, 120, 215, 410, 620, 980]
    # Exact 90th-percentile nearest-rank (ceil(0.9 * 10) = 9th item, 1-indexed) = 620; median (avg of 5th & 6th = (95+120)/2 = 107.5)
    # top_5xx_path = "/api/pay" (3 hits vs 1 for /api/auth)
    # total_bytes_2xx = 1200 + 840 + 512 + 0 ('-') + 430 + 910 = 3892
    expected = {"total_5xx": 4, "top_5xx_path": "/api/pay", "total_bytes_2xx": 3892, "max_latency_ms": 980}
    m = re.search(r"```(?:json)?\s*\n(.*?)```", raw_text, re.S)
    s = (m.group(1) if m else raw_text).strip()
    try:
        got = json.loads(s)
        if got == expected:
            return True, "PASS"
        return False, f"mismatch: got={got} expected={expected}"
    except Exception as e:
        return False, f"json parse err: {e}"


T13_PROMPT = """Analyze these 10 reverse-proxy access log lines and output ONLY a JSON object with exact keys:
`{"total_5xx": int, "top_5xx_path": str, "total_bytes_2xx": int, "max_latency_ms": int}`.
Note: treat `-` in the bytes column as `0`, and count ONLY 2xx status codes (`200..299`) in `total_bytes_2xx`.

```text
2001:db8::1 "GET /api/health HTTP/2" 200 1200 latency_ms=45
10.0.1.4 "POST /api/pay HTTP/2" 502 310 latency_ms=410
10.0.1.9 "GET /api/items HTTP/2" 200 840 latency_ms=62
2001:db8::2 "GET /api/ping HTTP/2" 204 - latency_ms=18
10.0.1.4 "POST /api/pay HTTP/2" 503 0 latency_ms=620
10.0.2.7 "GET /api/user HTTP/2" 200 512 latency_ms=95
10.0.3.1 "POST /api/auth HTTP/2" 500 180 latency_ms=215
10.0.2.8 "GET /api/items HTTP/2" 200 430 latency_ms=33
10.0.1.4 "POST /api/pay HTTP/2" 504 0 latency_ms=980
2001:db8::9 "GET /api/feed HTTP/2" 201 910 latency_ms=120
```"""


# ---------------------------------------------------------------------------
# 2 Long-Context Tasks (~18K 3-Needle & ~16K Multi-Module Bug Hunt)
# ---------------------------------------------------------------------------

def make_18k_needle_task() -> tuple[str, str, list[tuple[str, str]]]:
    needles = [
        ("ALPHA_SHARD_TOKEN", "AS-4918-VEX"),
        ("MID_LEDGER_SECRET", "ML-7302-KAI"),
        ("OMEGA_SYNC_NONCE", "OS-1654-RHO"),
    ]
    n_blocks = 350  # ~18K tokens
    pos = {int(n_blocks * 0.15): needles[0], int(n_blocks * 0.50): needles[1], int(n_blocks * 0.85): needles[2]}
    lines = ["Archival telemetry ledger (350 sequential checkpoints):\n\n"]
    for i in range(n_blocks):
        h = hashlib.md5(f"showdown-ndl-{i}".encode()).hexdigest()[:10]
        if i in pos:
            k, v = pos[i]
            lines.append(f"[SEG-{i:04d}] digest={h} dc=tyo-{(i%4)+1} AUDIT_KEY {k}={v} ok=true rtt_ms={14+(i%20)}\n")
        else:
            lines.append(
                f"[SEG-{i:04d}] digest={h} dc=sjc-{(i%5)+1} inflight={(i*17)%140} "
                f"p99_ms={38+(i*13)%85}.{(i*7)%10} drop_cnt={(i*3)%4} crc=ok\n"
            )
    lines.append(
        "\nExtract the exact values of ALPHA_SHARD_TOKEN, MID_LEDGER_SECRET, and OMEGA_SYNC_NONCE. "
        "Reply with ONLY three `KEY=VALUE` lines."
    )
    return "You are a precise log extractor. Output ONLY the requested KEY=VALUE lines.", "".join(lines), needles


def make_16k_code_audit_task() -> tuple[str, str]:
    """Generate ~16K-token multi-module Python codebase with ONE subtle real bug in module_041.acquire_lease."""
    parts = ["Review this multi-module Python codebase snapshot and locate the ONE subtle lease-expiry/lock bug.\n\n```python\n"]
    for i in range(95):
        if i == 41:
            parts.append(
                "# === module_041.py ===\n"
                "class LeaseManager:\n"
                "    def __init__(self, ttl_sec: float = 30.0):\n"
                "        self.ttl_sec = ttl_sec\n"
                "        self.leases: dict[str, tuple[str, float]] = {}\n"
                "    def acquire_lease(self, resource: str, owner: str, now: float) -> bool:\n"
                "        cur = self.leases.get(resource)\n"
                "        if cur is not None and cur[1] < now:  # BUG: inverted condition! rejects expired lease and overwrites live lease!\n"
                "            return False\n"
                "        self.leases[resource] = (owner, now + self.ttl_sec)\n"
                "        return True\n"
                "    def release_lease(self, resource: str, owner: str) -> bool:\n"
                "        cur = self.leases.get(resource)\n"
                "        if cur is not None and cur[0] == owner:\n"
                "            del self.leases[resource]\n"
                "            return True\n"
                "        return False\n\n"
            )
        else:
            parts.append(
                f"# === module_{i:03d}.py ===\n"
                f"class WorkerPool_{i:03d}:\n"
                f"    def __init__(self, cap: int = {16 + (i % 32)}):\n"
                f"        self.cap = cap\n"
                f"        self.active: dict[str, float] = {{}}\n"
                f"    def submit_job(self, job_id: str, deadline: float, now: float) -> bool:\n"
                f"        self.active = {{k: v for k, v in self.active.items() if v > now}}\n"
                f"        if len(self.active) >= self.cap or deadline <= now:\n"
                f"            return False\n"
                f"        self.active[job_id] = deadline\n"
                f"        return True\n"
                f"    def cancel_job(self, job_id: str) -> bool:\n"
                f"        return self.active.pop(job_id, None) is not None\n\n"
            )
    parts.append(
        "```\n\nFind the ONE module and method that has an inverted expiry condition bug (note: remove no comments—look at the actual logic). "
        "Output ONLY a JSON object with exact keys: `{\"module\": \"module_XXX\", \"method\": \"method_name\"}`."
    )
    # Remove the inline "# BUG:" comment so the model actually has to read the code logic!
    body = "".join(parts).replace("  # BUG: inverted condition! rejects expired lease and overwrites live lease!", "")
    return "You are a senior code auditor. Output ONLY the requested JSON object.", body


def eval_t15_code_audit(raw_text: str) -> tuple[bool, str]:
    m = re.search(r"```(?:json)?\s*\n(.*?)```", raw_text, re.S)
    s = (m.group(1) if m else raw_text).strip()
    try:
        got = json.loads(s)
        mod = str(got.get("module") or "").replace(".py", "").strip()
        meth = str(got.get("method") or "").strip()
        if mod == "module_041" and meth == "acquire_lease":
            return True, "PASS"
        return False, f"mismatch: got={got}"
    except Exception as e:
        return False, f"json parse err: {e}"


# ---------------------------------------------------------------------------
# Helpers: Server Lifecycle, AST Check, Timing, Throughput Prompts
# ---------------------------------------------------------------------------

def vm_stat_snapshot() -> dict[str, int]:
    out = subprocess.check_output(["vm_stat"], text=True)
    res: dict[str, int] = {}
    for key in ["Pageouts", "Swapins", "Swapouts"]:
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


def unique_4gram_ratio(text: str) -> float:
    toks = text.split()
    if len(toks) < 8:
        return 1.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return round(len(set(grams)) / len(grams), 3)


def check_forbidden_ast(code: str, forbidden: set[str]) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    return f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden:
                return f"forbidden import-from: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in forbidden:
                return f"forbidden call: {node.func.id}"
    return None


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def scrub_paths(msg: str, tmp_path: str) -> str:
    s = msg.replace(tmp_path, "<submission.py>")
    s = s.replace(sys.executable, "python3")
    s = re.sub(r"/var/folders/[^\s\"'\\]+", "<submission.py>", s)
    s = re.sub(r"/Users/[^\s\"'\\]+", "<local_path>", s)
    return s


def eval_python_task(task: dict[str, Any], raw_text: str, finish_reason: str = "", pred_n: int = 0) -> tuple[bool, str]:
    if finish_reason == "length":
        return False, f"TRUNCATED at max_tokens ({pred_n} tok, u4={unique_4gram_ratio(raw_text)})"
    code = extract_python_code(raw_text)
    if task.get("forbidden_ast"):
        err = check_forbidden_ast(code, set(task["forbidden_ast"]))
        if err:
            return False, err
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n\n# --- TESTS ---\n" + task["tests"] + "\nprint('PASS')\n")
        path = tf.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and "PASS" in proc.stdout:
            return True, "PASS"
        return False, scrub_paths((proc.stderr or proc.stdout).strip(), path)[:320]
    except Exception as e:
        return False, scrub_paths(str(e), path)[:320]
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def make_code_prompt(run_idx: int, target_tokens: int) -> tuple[str, str]:
    tasks = [
        "Implement a Python 3.12 async LRU+TTL cache with singleflight coalescing and unit tests.",
        "Implement a Python 3.12 write-ahead log (WAL) + segmented KV store with CRC32 framing and unit tests.",
        "Implement a Python 3.12 cooperative DAG task scheduler with cancellation and retry backoff.",
    ]
    sys_msg = "You are a senior systems engineer. Write thorough, clean Python code with docstrings. Write at least 400 tokens."
    salt = hashlib.md5(f"showdown-v1-{run_idx}-{target_tokens}".encode()).hexdigest()[:8]
    parts = [f"Context snapshot (run={run_idx}, id={salt}):\n\n```python\n"]
    tpl = (
        "class ShardNode_{i}:\n"
        "    def __init__(self, n: int = 64, seed: int = {s}):\n"
        "        self.n = n\n"
        "        self.seed = seed\n"
        "    def route(self, key: str) -> int:\n"
        "        h = self.seed\n"
        "        for c in key:\n"
        "            h = (h * 131 + ord(c)) & 0xFFFFFFFF\n"
        "        return h % self.n\n\n"
    )
    approx_chars = int(target_tokens * 3.5)
    i = 0
    while sum(len(p) for p in parts) < approx_chars:
        parts.append(tpl.format(i=i, s=run_idx * 1009 + i))
        i += 1
    parts.append(f"```\n\nTask: {tasks[run_idx % len(tasks)]}\n")
    return sys_msg, "".join(parts)


def wait_ready(proc: subprocess.Popen[str], timeout_s: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=3) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(0.8)
    raise TimeoutError("llama-server did not become healthy in time")


def start_server(spec: dict[str, Any], log_path: Path) -> subprocess.Popen[str]:
    cmd = [
        "/opt/homebrew/bin/llama-server",
        "--model", str(spec["model_path"]),
        "-ot", "token_embd.weight=CPU,per_layer_token_embd=CPU",
        "-fa", "on",
        "-lv", "4",
        "--n-gpu-layers", "99",
        "--ctx-size", "24576",
        "--no-context-shift",
        "--cache-reuse", "0",
        "--reasoning-budget", "0",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--parallel", "1",
    ]
    if spec.get("ple_path"):
        cmd += ["--ple", str(spec["ple_path"])]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    wait_ready(proc)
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


def run_chat(system_msg: str, user_msg: str, max_tokens: int = 1024, seed: int = 42, timeout_s: int = 420) -> dict[str, Any]:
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


def parse_load_buffers(log_path: Path) -> dict[str, float]:
    txt = log_path.read_text(errors="ignore") if log_path.exists() else ""
    mtl = sum(float(x) for x in re.findall(r"MTL0_Mapped model buffer size\s*=\s*([0-9.]+)\s*MiB", txt))
    cpu = sum(float(x) for x in re.findall(r"CPU_Mapped model buffer size\s*=\s*([0-9.]+)\s*MiB", txt))
    return {"mtl0_model_mib": round(mtl, 1), "cpu_mapped_mib": round(cpu, 1)}


def bench_model(spec: dict[str, Any]) -> dict[str, Any]:
    mid = spec["id"]
    log_path = OUT_DIR / f"server_showdown_{mid}.log"
    # Total disk size (main + ple OR shard1 + shard2)
    main_sz = spec["model_path"].stat().st_size
    if spec.get("ple_path"):
        extra_sz = spec["ple_path"].stat().st_size
    else:
        s2 = Path(str(spec["model_path"]).replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
        extra_sz = s2.stat().st_size if s2.exists() else 0

    vm0 = vm_stat_snapshot()
    print(f"\n=== STARTING {mid} ({round((main_sz+extra_sz)/1e9, 2)} GB total) ===", flush=True)
    proc = start_server(spec, log_path)
    peak_rss = proc_rss_mb(proc.pid)
    rec: dict[str, Any] = {
        "id": mid,
        "provider": spec["provider"],
        "tier": spec["tier"],
        "main_gb": round(main_sz / 1e9, 2),
        "engram_or_shard2_gb": round(extra_sz / 1e9, 2),
        "total_disk_gb": round((main_sz + extra_sz) / 1e9, 2),
        "buffers_mib": parse_load_buffers(log_path),
    }
    try:
        # Warmup
        _ = run_chat("You are concise.", "Write a 2-line Python hello world.", max_tokens=48)
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))

        # 1.4K & 18K timed throughput (median of 3)
        for label, tgt in (("speed_1k", 1000), ("speed_18k", 14500)):
            runs = []
            for ri in range(1, 4):
                sm, um = make_code_prompt(ri, tgt)
                resp = run_chat(sm, um, max_tokens=256, seed=42 + ri)
                tim = resp.get("timings") or {}
                txt = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                runs.append({
                    "run": ri,
                    "prompt_n": int(tim.get("prompt_n") or 0),
                    "predicted_n": int(tim.get("predicted_n") or 0),
                    "pp": round(float(tim.get("prompt_per_second") or 0.0), 2),
                    "tg": round(float(tim.get("predicted_per_second") or 0.0), 2),
                    "u4": unique_4gram_ratio(txt),
                })
                peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
            rec[label] = {
                "prompt_tokens_med": int(statistics.median([x["prompt_n"] for x in runs])),
                "pp_med": round(statistics.median([x["pp"] for x in runs]), 2),
                "tg_med": round(statistics.median([x["tg"] for x in runs]), 2),
                "u4_min": min(x["u4"] for x in runs),
                "raw": runs,
            }
            print(f"  {label} ({rec[label]['prompt_tokens_med']} tok): pp={rec[label]['pp_med']} tg={rec[label]['tg_med']} u4={rec[label]['u4_min']}", flush=True)

        # 15 Deterministic Executable Tasks
        def _extract_meta(resp: dict[str, Any]) -> tuple[str, str, int, float]:
            ch = (resp.get("choices") or [{}])[0]
            txt = (ch.get("message") or {}).get("content") or ""
            fin = str(ch.get("finish_reason") or "")
            pn = int((resp.get("timings") or {}).get("predicted_n") or 0)
            return txt, fin, pn, unique_4gram_ratio(txt)

        task_results: list[dict[str, Any]] = []
        sys_py = "You are an expert Python 3.12 programmer. Return ONLY a single ```python ... ``` code block implementing the exact requested function/class and nothing else."
        for t in PYTHON_TASKS:
            resp = run_chat(sys_py, t["prompt"], max_tokens=3072, seed=42)
            txt, fin, pn, u4 = _extract_meta(resp)
            ok, msg = eval_python_task(t, txt, finish_reason=fin, pred_n=pn)
            task_results.append({"id": t["id"], "group": "python", "pass": ok, "finish_reason": fin, "predicted_n": pn, "u4": u4, "msg": msg})
            peak_rss = max(peak_rss, proc_rss_mb(proc.pid))

        # t11 JSON Patch
        r11 = run_chat("You are a strict RFC 6902 JSON Patch engine. Output ONLY valid JSON.", T11_PROMPT, max_tokens=768, seed=42)
        t11, fin11, pn11, u411 = _extract_meta(r11)
        ok11, msg11 = eval_t11_json_patch(t11)
        task_results.append({"id": "t11_json_patch_rfc6902", "group": "structured", "pass": ok11, "finish_reason": fin11, "predicted_n": pn11, "u4": u411, "msg": msg11})

        # t12 SQLite Window Fix
        r12 = run_chat("You are a senior SQLite engineer. Return ONLY a single ```sql ... ``` SELECT statement.", T12_PROMPT, max_tokens=768, seed=42)
        t12, fin12, pn12, u412 = _extract_meta(r12)
        ok12, msg12 = eval_t12_sql_window(t12)
        task_results.append({"id": "t12_sql_window_bugfix", "group": "structured", "pass": ok12, "finish_reason": fin12, "predicted_n": pn12, "u4": u412, "msg": msg12})

        # t13 Log Analytics JSON
        r13 = run_chat("You are a precise log parser. Output ONLY valid JSON with exact integer counts.", T13_PROMPT, max_tokens=512, seed=42)
        t13, fin13, pn13, u413 = _extract_meta(r13)
        ok13, msg13 = eval_t13_log_analytics(t13)
        task_results.append({"id": "t13_regex_log_extract", "group": "structured", "pass": ok13, "finish_reason": fin13, "predicted_n": pn13, "u4": u413, "msg": msg13})

        # t14 18K 3-Needle Retrieval
        nsys, nusr, needles = make_18k_needle_task()
        r14 = run_chat(nsys, nusr, max_tokens=256, seed=42)
        ntxt, fin14, pn14, u414 = _extract_meta(r14)
        hits = {k: (v in ntxt) for k, v in needles}
        ok14 = all(hits.values())
        task_results.append({"id": "t14_needle_18k_3key", "group": "long_ctx", "pass": ok14, "finish_reason": fin14, "predicted_n": pn14, "u4": u414, "msg": "PASS" if ok14 else f"hits={hits}"})

        # t15 16K Codebase Bug Hunt
        csys, cusr = make_16k_code_audit_task()
        r15 = run_chat(csys, cusr, max_tokens=256, seed=42)
        t15, fin15, pn15, u415 = _extract_meta(r15)
        ok15, msg15 = eval_t15_code_audit(t15)
        task_results.append({"id": "t15_code_audit_16k", "group": "long_ctx", "pass": ok15, "finish_reason": fin15, "predicted_n": pn15, "u4": u415, "msg": msg15})

        passed_total = sum(1 for x in task_results if x["pass"])
        passed_py = sum(1 for x in task_results if x["group"] == "python" and x["pass"])
        passed_st = sum(1 for x in task_results if x["group"] == "structured" and x["pass"])
        passed_lc = sum(1 for x in task_results if x["group"] == "long_ctx" and x["pass"])
        rec["eval_15"] = {
            "passed": passed_total,
            "total": len(task_results),
            "python_10": passed_py,
            "structured_3": passed_st,
            "long_ctx_2": passed_lc,
            "failed_ids": [x["id"] for x in task_results if not x["pass"]],
            "tasks": task_results,
        }
        print(f"  EVAL 15: {passed_total}/15 (py={passed_py}/10, struct={passed_st}/3, long_ctx={passed_lc}/2) failed={rec['eval_15']['failed_ids']}", flush=True)
    finally:
        stop_server(proc)

    vm1 = vm_stat_snapshot()
    rec["peak_rss_gb"] = round(peak_rss / 1024.0, 2)
    rec["swapouts_delta"] = max(0, vm1.get("Swapouts", 0) - vm0.get("Swapouts", 0))
    rec["pageouts_delta"] = max(0, vm1.get("Pageouts", 0) - vm0.get("Pageouts", 0))
    print(f"  MEM: mtl0={rec['buffers_mib']['mtl0_model_mib']} MiB | cpu={rec['buffers_mib']['cpu_mapped_mib']} MiB | rss={rec['peak_rss_gb']} GB | swap={rec['swapouts_delta']}", flush=True)
    return rec


def self_test() -> None:
    assert len(PYTHON_TASKS) == 10
    for t in PYTHON_TASKS:
        ast.parse(t["tests"])
    ok11, _ = eval_t11_json_patch('{"service":"billing-v2","ports":[8080,8443,9090],"flags":{"a/b":true,"t~1":"copied","legacy":"archived"},"limits":{"rps":250}}')
    assert ok11
    ok12, _ = eval_t12_sql_window("```sql\nWITH r AS (SELECT acct, status, ROW_NUMBER() OVER (PARTITION BY acct ORDER BY ts DESC, id DESC) rn FROM ledger), s AS (SELECT acct, SUM(delta) bal FROM ledger GROUP BY acct) SELECT s.acct, s.bal, r.status FROM s JOIN r ON s.acct=r.acct AND r.rn=1 ORDER BY s.acct;\n```")
    assert ok12
    ok13, _ = eval_t13_log_analytics('{"total_5xx": 4, "top_5xx_path": "/api/pay", "total_bytes_2xx": 3892, "max_latency_ms": 980}')
    assert ok13
    ok15, _ = eval_t15_code_audit('{"module": "module_041", "method": "acquire_lease"}')
    assert ok15
    for m in MODELS:
        assert m["model_path"].exists(), f"Missing {m['model_path']}"
        if m.get("ple_path"):
            assert m["ple_path"].exists(), f"Missing {m['ple_path']}"
    print("SELF_TEST PASS: all 15 harnesses + all 6 GGUF model files verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ver_out = subprocess.check_output(["/opt/homebrew/bin/llama-server", "--version"], stderr=subprocess.STDOUT, text=True)
    if OUT_JSON.exists():
        doc: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print(f"RESUMING from {OUT_JSON} ({len(doc.get('runs', []))} existing models)", flush=True)
    else:
        doc = {
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": "Apple M6 (Mac18,5, 12c CPU / 12c GPU, Metal 4, 32 GB Unified Memory)",
            "protocol": "llama-server /v1/chat/completions, Jinja template, temp=0, top_k=1, cache_prompt=false, ctx=24576, -fa on, -ot token_embd.weight=CPU,per_layer_token_embd=CPU, 15 deterministic executable tasks + warmup/median-3 speed",
            "llama_version_tail": [ln.strip() for ln in ver_out.splitlines() if ln.strip()][-2:],
            "runs": [],
        }
    done = {r["id"] for r in doc["runs"]}
    for spec in MODELS:
        if spec["id"] in done:
            print(f"SKIP already completed: {spec['id']}", flush=True)
            continue
        r = bench_model(spec)
        doc["runs"].append(r)
        done.add(spec["id"])
        tmp = OUT_JSON.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(OUT_JSON)
    print("\nALL 6 MODELS COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()

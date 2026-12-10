#!/usr/bin/env python3
"""First-hand Apple M6 (32 GB, Metal 4) KV-Cache Quantization Benchmark (f16 vs q8_0 vs q4_0)
on Qwen4-35B-A3B dondon (Q2_K_S 13 GB & Q3_K_S 17 GB) at 20.8K & ~31K context.

Measures:
  - Exact llama-server reported KV buffer size (MiB) & process Peak RSS (GB)
  - macOS vm_stat pageouts/swapouts delta across 20.8K & 31K runs
  - Prompt eval (pp) & decode (tg) tok/s (warmup + median of 3 fresh prompts, temp=0, cache_prompt=false, u4 anti-loop check)
  - ~30K-token 3-Needle-in-a-Haystack exact retrieval (15% / 50% / 85% depth, 0/3..3/3)
  - 5 self-verifying executable Python tasks (0/5..5/5)
  - SHA256 exact greedy parity vs f16 KV baseline
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_m6_qwen4 import (  # noqa: E402
    CODING_TASKS,
    ENGRAM_PATH,
    OUT_DIR,
    QUANTS,
    eval_python_code,
    extract_python_code,
    make_code_chat_prompt,
    proc_rss_mb,
    stop_server,
    summarize_runs,
    unique_4gram_ratio,
    vm_stat_snapshot,
)

PORT = 18082
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_JSON = OUT_DIR / "m6_kv_quant_v1.json"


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


def start_kv_server(model_path: Path, kv_type: str, ctx_size: int, log_path: Path) -> subprocess.Popen[str]:
    actual_kv = kv_type.split("_")[0] if kv_type.startswith("f16_") else kv_type
    cmd = [
        "/opt/homebrew/bin/llama-server",
        "--model", str(model_path),
        "--ple", str(ENGRAM_PATH),
        "-ot", "token_embd.weight=CPU,per_layer_token_embd=CPU",
        "-fa", "on",
        "-ctk", actual_kv,
        "-ctv", actual_kv,
        "-lv", "4",
        "--n-gpu-layers", "99",
        "--ctx-size", str(ctx_size),
        "--no-context-shift",
        "--cache-reuse", "0",
        "--reasoning-budget", "0",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--parallel", "1",
    ]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    wait_ready(proc)
    return proc


def run_chat(system_msg: str, user_msg: str, max_tokens: int = 256, seed: int = 42, timeout_s: int = 420) -> dict[str, Any]:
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


def parse_kv_mib_from_log(log_path: Path) -> dict[str, Any]:
    txt = log_path.read_text(errors="ignore") if log_path.exists() else ""
    kv_m = re.findall(r"llama_kv_cache:.*?size\s*=\s*([0-9.]+)\s*MiB.*", txt)
    rec_m = re.findall(r"llama_memory_recurrent:.*?size\s*=\s*([0-9.]+)\s*MiB.*", txt)
    return {
        "kv_cache_mib": float(kv_m[-1]) if kv_m else None,
        "recurrent_state_mib": float(rec_m[-1]) if rec_m else None,
    }


def make_30k_needle_prompt() -> tuple[str, str, list[tuple[str, str]]]:
    """Build a ~30K-token distinct-entry telemetry haystack with 3 exact alphanumeric needles at 15%, 50%, 85%."""
    needles = [
        ("NORTH_VAULT_TOKEN", "NV-8472-KILO"),
        ("CORE_ROUTER_KEY", "CR-3195-MIRA"),
        ("SOUTH_BEACON_CODE", "SB-6048-ZETA"),
    ]
    n_blocks = 560  # ~54 tok/block -> ~30.2K tokens
    pos = {int(n_blocks * 0.15): needles[0], int(n_blocks * 0.50): needles[1], int(n_blocks * 0.85): needles[2]}
    lines = ["Below is an archival operations log from 560 sequential cluster checkpoints.\n\n"]
    for i in range(n_blocks):
        h = hashlib.md5(f"haystack-blk-{i}".encode()).hexdigest()[:10]
        if i in pos:
            k, v = pos[i]
            lines.append(
                f"[CHK-{i:04d}] hash={h} region=ap-east-{(i%7)+1} status=AUDIT_OVERRIDE "
                f"SECRET_ENTRY {k}={v} verified=true latency_ms={11 + (i % 29)}.{(i * 7) % 10}\n"
            )
        else:
            lines.append(
                f"[CHK-{i:04d}] hash={h} region=us-west-{(i%5)+1} queue_depth={20 + (i*13)%180} "
                f"p99_ms={42 + (i*17)%90}.{(i*3)%10} replica_lag_ms={(i*11)%45} crc=ok\n"
            )
    lines.append(
        "\nExtract the exact values of NORTH_VAULT_TOKEN, CORE_ROUTER_KEY, and SOUTH_BEACON_CODE "
        "from the log above. Reply with ONLY three lines in `KEY=VALUE` format."
    )
    sys_msg = "You are a precise log extraction tool. Output only the requested KEY=VALUE lines with zero extra commentary."
    return sys_msg, "".join(lines), needles


def run_timed_suite(target_tokens: int, n_runs: int = 3, max_tokens: int = 256) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raws: list[dict[str, Any]] = []
    for r_idx in range(1, n_runs + 1):
        sys_m, usr_m = make_code_chat_prompt(r_idx, target_tokens)
        resp = run_chat(sys_m, usr_m, max_tokens=max_tokens, seed=42 + r_idx)
        tim = resp.get("timings") or {}
        content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        raws.append({
            "run": r_idx,
            "prompt_n": int(tim.get("prompt_n") or 0),
            "predicted_n": int(tim.get("predicted_n") or 0),
            "prompt_per_second": round(float(tim.get("prompt_per_second") or 0.0), 2),
            "predicted_per_second": round(float(tim.get("predicted_per_second") or 0.0), 2),
            "unique_4gram_ratio": unique_4gram_ratio(content),
            "output_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })
    return summarize_runs(raws), raws


def bench_kv_config(quant_name: str, kv_type: str) -> dict[str, Any]:
    model_path = QUANTS[quant_name]
    log_path = OUT_DIR / f"server_kv_{quant_name}_{kv_type}.log"
    vm0 = vm_stat_snapshot()
    print(f"\n=== STARTING {quant_name} | KV={kv_type} (ctx=36864) ===", flush=True)
    proc = start_kv_server(model_path, kv_type=kv_type, ctx_size=36864, log_path=log_path)
    rss0 = proc_rss_mb(proc.pid)
    peak_rss = rss0
    rec: dict[str, Any] = {
        "quant": quant_name,
        "kv_type": kv_type,
        "model_file": model_path.name,
        "model_gb": round(model_path.stat().st_size / 1e9, 2),
        "ctx_size": 36864,
        "rss_after_load_mb": rss0,
        "mem_info": parse_kv_mib_from_log(log_path),
    }
    try:
        # Warmup
        _ = run_chat("You are concise.", "Write a 3-line Python hello world.", max_tokens=48)
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))

        # 20K prompt suite (median of 3)
        s20, raw20 = run_timed_suite(target_tokens=16000, n_runs=3, max_tokens=256)
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
        rec["code_20k"] = s20
        rec["code_20k_raw"] = raw20
        print(f"  20K ({s20['prompt_tokens_med']} tok): pp={s20['pp_med']} tg={s20['tg_med']} u4={s20['uniq_4gram_min']}", flush=True)

        # ~31K prompt suite (median of 3)
        s31, raw31 = run_timed_suite(target_tokens=24500, n_runs=3, max_tokens=256)
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
        rec["code_31k"] = s31
        rec["code_31k_raw"] = raw31
        print(f"  31K ({s31['prompt_tokens_med']} tok): pp={s31['pp_med']} tg={s31['tg_med']} u4={s31['uniq_4gram_min']}", flush=True)

        # ~30K 3-needle retrieval
        nsys, nusr, needles = make_30k_needle_prompt()
        nresp = run_chat(nsys, nusr, max_tokens=96, seed=42)
        ntim = nresp.get("timings") or {}
        ntxt = ((nresp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        hits = {k: (v in ntxt) for k, v in needles}
        rec["needle_30k"] = {
            "prompt_tokens": int(ntim.get("prompt_n") or 0),
            "found": sum(1 for ok in hits.values() if ok),
            "total": len(needles),
            "hits": hits,
            "response": ntxt.strip()[:240],
        }
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
        print(f"  NEEDLE ({rec['needle_30k']['prompt_tokens']} tok): {rec['needle_30k']['found']}/3 {hits}", flush=True)

        # 5 executable Python tasks
        ev_tasks = []
        passed = 0
        for t in CODING_TASKS:
            r_ev = run_chat(
                "You are an expert Python 3.12 programmer. Return ONLY a single ```python ... ``` code block with the exact requested function/class and nothing else.",
                t["prompt"],
                max_tokens=1024,
                seed=42,
            )
            txt = ((r_ev.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            code = extract_python_code(txt)
            ok, msg = eval_python_code(code, t["tests"])
            if ok:
                passed += 1
            ev_tasks.append({"id": t["id"], "pass": ok, "msg": msg, "code_sha256": hashlib.sha256(code.encode()).hexdigest()[:12]})
        rec["coding_eval"] = {"passed": passed, "total": len(CODING_TASKS), "tasks": ev_tasks}
        peak_rss = max(peak_rss, proc_rss_mb(proc.pid))
        print(f"  PYTHON: {passed}/{len(CODING_TASKS)}", flush=True)
    finally:
        stop_server(proc)

    vm1 = vm_stat_snapshot()
    rec["peak_rss_gb"] = round(peak_rss / 1024.0, 2)
    rec["pageouts_delta"] = max(0, vm1.get("Pageouts", 0) - vm0.get("Pageouts", 0))
    rec["swapouts_delta"] = max(0, vm1.get("Swapouts", 0) - vm0.get("Swapouts", 0))
    print(f"  RSS peak={rec['peak_rss_gb']} GB | swapouts={rec['swapouts_delta']} | pageouts={rec['pageouts_delta']} | kv_mib={rec['mem_info']}", flush=True)
    return rec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ver_out = subprocess.check_output(["/opt/homebrew/bin/llama-server", "--version"], stderr=subprocess.STDOUT, text=True)
    if OUT_JSON.exists():
        doc: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print(f"RESUMING from {OUT_JSON} ({len(doc.get('runs', []))} existing runs)", flush=True)
    else:
        doc = {
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": "Apple M6 (Mac18,5, 12c CPU / 12c GPU, Metal 4, 32 GB Unified Memory)",
            "protocol": "llama-server /v1/chat/completions, Jinja template, temp=0, cache_prompt=false, ctx=36864, -fa on, -ot token_embd.weight=CPU,per_layer_token_embd=CPU, warmup+median of 3 fresh runs",
            "llama_version_tail": [ln.strip() for ln in ver_out.splitlines() if ln.strip()][-2:],
            "runs": [],
        }
    done_keys = {(r["quant"], r["kv_type"]) for r in doc["runs"]}
    plan = [
        ("dondon_Q2_K_S", "f16"),
        ("dondon_Q2_K_S", "q8_0"),
        ("dondon_Q2_K_S", "q4_0"),
        ("dondon_Q2_K_S", "f16_warm"),
        ("dondon_Q3_K_S", "f16"),
        ("dondon_Q3_K_S", "q8_0"),
        ("dondon_Q3_K_S", "q4_0"),
    ]
    for qname, kvt in plan:
        if (qname, kvt) in done_keys:
            print(f"SKIP already completed: {qname} | KV={kvt}", flush=True)
            continue
        r = bench_kv_config(qname, kvt)
        doc["runs"].append(r)
        done_keys.add((qname, kvt))
        # Incremental atomic save + fsync
        tmp = OUT_JSON.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(OUT_JSON)

    # Compute greedy parity vs f16 baseline per quant
    by = {(r["quant"], r["kv_type"]): r for r in doc["runs"]}
    for qname in ("dondon_Q2_K_S", "dondon_Q3_K_S"):
        base = by.get((qname, "f16_warm")) or by.get((qname, "f16"))
        if not base:
            continue
        for kvt in ("q8_0", "q4_0", "f16"):
            cur = by.get((qname, kvt))
            if not cur or cur is base:
                continue
            eq20 = sum(a == b for a, b in zip(base["code_20k"]["output_hashes"], cur["code_20k"]["output_hashes"]))
            eq31 = sum(a == b for a, b in zip(base["code_31k"]["output_hashes"], cur["code_31k"]["output_hashes"]))
            cur["parity_vs_f16"] = {"code_20k_exact": f"{eq20}/3", "code_31k_exact": f"{eq31}/3"}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    print("\nALL DONE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()

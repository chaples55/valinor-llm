#!/usr/bin/env python3
"""Live 2-slot concurrent overlap recovery verification harness (S1.5 / G.3).

Verifies two scenarios against a live valinor-server (--parallel >= 2):
  1. Post-overlap recovery: a long answer starts solo with speculative drafting,
     a brief side request overlaps mid-generation, finishes, and the long answer
     immediately resumes speculative drafting instead of remaining stuck on plain
     1-token decode.
  2. Chat started during overlap: a second long chat starts while a first chat is
     mid-generation (so it did not own the drafter at prefill); once the first
     chat finishes, the second chat acquires drafter ownership and drafts.

Supports `--selftest` for offline CPU self-verification.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


def post_chat(
    base_url: str,
    prompt: str,
    max_tokens: int,
    model: str = "default",
    seed: int = 42,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stream": False,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return data


def get_monitor_metrics(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/monitor/metrics",
        headers={"Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_overlap_check(
    base_url: str,
    model: str,
    long_tokens: int,
    side_tokens: int,
    overlap_delay_s: float,
    timeout_s: float,
) -> dict[str, Any]:
    long_prompt_a = (
        "Write a detailed, step-by-step technical guide to building a clean-room GPU "
        "inference scheduler with paged KV cache management, continuous batching, "
        "speculative tree verification, and zero-overhead telemetry."
    )
    short_prompt_b = "List 5 prime numbers greater than 100 in one short sentence."
    long_prompt_c = (
        "Write a thorough design document for a multi-tier prefix cache spanning VRAM, "
        "pinned host memory, and asynchronous disk persistence with checksum verification."
    )

    # 1. Measure solo baseline speed for reference
    solo = post_chat(base_url, long_prompt_a, long_tokens, model=model, timeout_s=timeout_s)
    solo_tm = solo.get("timings") or {}

    # 2. Scenario A: Long request A -> overlapping short side request B -> B finishes -> A resumes drafting
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(post_chat, base_url, long_prompt_a, long_tokens, model, 42, timeout_s)
        time.sleep(overlap_delay_s)
        m_before_b = get_monitor_metrics(base_url)
        res_b = post_chat(base_url, short_prompt_b, side_tokens, model=model, seed=43, timeout_s=timeout_s)
        m_after_b = get_monitor_metrics(base_url)
        res_a = fut_a.result(timeout=timeout_s)
        m_after_a = get_monitor_metrics(base_url)

    def spec_steps_of(metrics: dict[str, Any]) -> int:
        k = metrics.get("step_kind_counts") or {}
        return int(k.get("drafted", 0)) + int(k.get("copied", 0))

    post_b_spec_delta = spec_steps_of(m_after_a) - spec_steps_of(m_after_b)
    a_tm = res_a.get("timings") or {}
    a_kinds = a_tm.get("step_kind_counts") or {}
    b_tm = res_b.get("timings") or {}

    # 3. Scenario B: Long chat C starts DURING an active short chat -> acquires drafting once sole active
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_short = pool.submit(post_chat, base_url, long_prompt_a, max(64, side_tokens * 2), model, 44, timeout_s)
        time.sleep(min(overlap_delay_s, 0.3))
        fut_c = pool.submit(post_chat, base_url, long_prompt_c, long_tokens, model, 45, timeout_s)
        _ = fut_short.result(timeout=timeout_s)
        m_after_short = get_monitor_metrics(base_url)
        res_c = fut_c.result(timeout=timeout_s)
        m_after_c = get_monitor_metrics(base_url)

    post_short_spec_delta = spec_steps_of(m_after_c) - spec_steps_of(m_after_short)
    c_tm = res_c.get("timings") or {}
    c_kinds = c_tm.get("step_kind_counts") or {}

    scenario_a_ok = post_b_spec_delta > 0 and (int(a_kinds.get("drafted", 0)) + int(a_kinds.get("copied", 0))) > 0
    scenario_b_ok = post_short_spec_delta > 0 and (int(c_kinds.get("drafted", 0)) + int(c_kinds.get("copied", 0))) > 0

    return {
        "solo_tps": round(float(solo_tm.get("predicted_per_second", 0.0) or 0.0), 2),
        "solo_step_kinds": solo_tm.get("step_kind_counts") or {},
        "scenario_a_resume_after_overlap": {
            "passed": scenario_a_ok,
            "long_tps": round(float(a_tm.get("predicted_per_second", 0.0) or 0.0), 2),
            "long_step_kinds": a_kinds,
            "side_step_kinds": b_tm.get("step_kind_counts") or {},
            "spec_steps_before_side": spec_steps_of(m_before_b),
            "spec_steps_after_side": spec_steps_of(m_after_b),
            "spec_steps_after_long": spec_steps_of(m_after_a),
            "post_overlap_spec_steps_delta": post_b_spec_delta,
        },
        "scenario_b_started_during_overlap": {
            "passed": scenario_b_ok,
            "long_tps": round(float(c_tm.get("predicted_per_second", 0.0) or 0.0), 2),
            "long_step_kinds": c_kinds,
            "post_overlap_spec_steps_delta": post_short_spec_delta,
        },
        "all_passed": scenario_a_ok and scenario_b_ok,
    }


def run_selftest() -> int:
    lock = threading.Lock()
    state = {"drafted": 0, "plain": 0}

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            with lock:
                payload = {
                    "step_kind_counts": {"plain": state["plain"], "drafted": state["drafted"], "copied": 0},
                    "step_len_hist": [0] * 16,
                }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            max_toks = int(body.get("max_tokens", 64))
            is_long = max_toks >= 100
            time.sleep(0.18 if is_long else 0.04)
            with lock:
                if is_long:
                    state["drafted"] += 20
                    state["plain"] += 4
                else:
                    state["plain"] += 4
            resp = {
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 32, "completion_tokens": max_toks},
                "timings": {
                    "predicted_per_second": 150.0 if is_long else 75.0,
                    "step_kind_counts": {"plain": 4, "drafted": 20 if is_long else 0, "copied": 0},
                },
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rep = run_overlap_check(f"http://127.0.0.1:{port}", "mock", 256, 32, 0.05, 10.0)
        assert rep["all_passed"] is True, f"Overlap selftest failed: {rep}"
    finally:
        srv.shutdown()
        srv.server_close()

    print("check_overlap_recovery.py --selftest: PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live 2-slot overlap recovery verification harness (S1.5)")
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="default")
    ap.add_argument("--long-tokens", type=int, default=384)
    ap.add_argument("--side-tokens", type=int, default=32)
    ap.add_argument("--overlap-delay-s", type=float, default=0.5)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    rep = run_overlap_check(
        args.url, args.model, args.long_tokens, args.side_tokens, args.overlap_delay_s, args.timeout
    )
    print(json.dumps(rep, indent=2))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

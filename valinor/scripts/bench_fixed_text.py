#!/usr/bin/env python3
"""Fixed-text deterministic decode speed & parity harness (S0.1).

Sends a fixed 20-prompt deterministic suite (prose, reasoning, code, JSON,
file_edit, summarization) at temperature=0, seed=42, cache_prompt=false, and
records:
  - exact generated text & SHA-256 per prompt (for byte-exact parity diffs)
  - tokens/step, time/step (p50 & mean), decode tok/s (overall & per category)
  - 1..16 step-length histogram
  - step-kind breakdown (copied / drafted / plain)
  - rows_used, guesses_offered, guesses_accepted, draft/verify/host ms

Supports `--compare <baseline.json>` for byte-exact text diff and speedup
comparison, and `--selftest` for offline CPU self-verification.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.server
import json
import math
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class FixedPrompt:
    id: str
    category: str
    max_tokens: int
    user_prompt: str


# 20 deterministic prompts spanning 6 realistic workloads, including 4 file_edit
# prompts with verbatim source context to exercise copy drafting on edits.
FIXED_PROMPTS: list[FixedPrompt] = [
    # --- Prose (3) ---
    FixedPrompt(
        id="prose_01_memory_hierarchy",
        category="prose",
        max_tokens=256,
        user_prompt=(
            "Explain how GPU memory bandwidth, L2 cache residency, and arithmetic intensity "
            "determine whether a matrix-vector multiplication is compute-bound or bandwidth-bound. "
            "Use clear prose in three concise paragraphs."
        ),
    ),
    FixedPrompt(
        id="prose_02_distributed_consensus",
        category="prose",
        max_tokens=256,
        user_prompt=(
            "Compare leader-based log replication with quorum-based state machines for a "
            "three-node storage cluster. Discuss failover latency, split-brain prevention, "
            "and write amplification."
        ),
    ),
    FixedPrompt(
        id="prose_03_compiler_registers",
        category="prose",
        max_tokens=256,
        user_prompt=(
            "Describe why register spilling degrades GPU shader occupancy and throughput, "
            "and explain three compiler or kernel-design techniques used to eliminate spills."
        ),
    ),
    # --- Reasoning (3) ---
    FixedPrompt(
        id="reasoning_01_scheduling",
        category="reasoning",
        max_tokens=256,
        user_prompt=(
            "A server has 2 identical GPUs. Job A takes 18 ms on 1 GPU, Job B takes 11 ms, "
            "Job C takes 9 ms, Job D takes 7 ms, and Job E takes 5 ms. Jobs cannot be split "
            "across GPUs. Find the minimum possible makespan and prove no shorter schedule exists."
        ),
    ),
    FixedPrompt(
        id="reasoning_02_speculative_math",
        category="reasoning",
        max_tokens=256,
        user_prompt=(
            "Suppose a speculative decoder proposes 15 draft tokens per step. Each draft token "
            "is accepted independently with probability 0.80 until the first rejection, and one "
            "bonus token is always emitted. Compute the exact expected accepted tokens per step "
            "and explain how step latency determines net speedup over plain 1-token decoding."
        ),
    ),
    FixedPrompt(
        id="reasoning_03_cache_eviction",
        category="reasoning",
        max_tokens=256,
        user_prompt=(
            "A cache holds 3 pages and uses LRU eviction. Trace the exact hit/miss sequence "
            "for accesses [A, B, C, A, D, B, E, A, B, C, D, E], count total misses, and show "
            "whether Belady's optimal offline policy achieves fewer misses on the same sequence."
        ),
    ),
    # --- Code (4) ---
    FixedPrompt(
        id="code_01_ring_buffer_cpp",
        category="code",
        max_tokens=256,
        user_prompt=(
            "Write a clean, header-only C++20 single-producer single-consumer bounded ring buffer "
            "template using std::atomic with acquire/release memory ordering and power-of-two "
            "capacity masking. Include try_push, try_pop, and size_approx."
        ),
    ),
    FixedPrompt(
        id="code_02_token_bucket_py",
        category="code",
        max_tokens=256,
        user_prompt=(
            "Write a thread-safe Python 3.12 token-bucket rate limiter class supporting burst "
            "capacity, refill rate per second, non-blocking try_acquire(tokens), and exact "
            "wait_time_seconds(tokens) using time.monotonic()."
        ),
    ),
    FixedPrompt(
        id="code_03_lru_cache_cpp",
        category="code",
        max_tokens=256,
        user_prompt=(
            "Implement an O(1) fixed-capacity LRU cache in C++20 backed by std::list and "
            "std::unordered_map with get(), put(), erase(), and evict_oldest() methods."
        ),
    ),
    FixedPrompt(
        id="code_04_csv_parser_py",
        category="code",
        max_tokens=256,
        user_prompt=(
            "Write a zero-dependency Python function parse_csv_line(line: str) -> list[str] "
            "that handles RFC 4180 quoted fields, escaped double quotes inside quotes, and "
            "embedded commas without using the csv module. Include 5 unit assertions."
        ),
    ),
    # --- JSON (3) ---
    FixedPrompt(
        id="json_01_service_catalog",
        category="json",
        max_tokens=256,
        user_prompt=(
            "Output a single valid JSON object describing 4 microservices (auth, billing, "
            "scheduler, telemetry) with keys: name, port, health_path, timeout_ms, retries, "
            "and dependencies (array of strings). Output JSON only."
        ),
    ),
    FixedPrompt(
        id="json_02_gpu_profiles",
        category="json",
        max_tokens=256,
        user_prompt=(
            "Output a valid JSON array of 4 GPU hardware profiles with fields: sku, arch, "
            "vram_gib, bandwidth_gbps, recommended_ctx, and supports_fp8 (boolean). Output JSON only."
        ),
    ),
    FixedPrompt(
        id="json_03_metrics_schema",
        category="json",
        max_tokens=256,
        user_prompt=(
            "Output a valid JSON object defining an HTTP telemetry summary with fields: "
            "service, window_seconds, requests_total, error_rate, latency_ms (p50, p95, p99), "
            "and top_endpoints (array of 3 objects with path, count, avg_ms). Output JSON only."
        ),
    ),
    # --- File Edit (4) ---
    FixedPrompt(
        id="file_edit_01_python_config",
        category="file_edit",
        max_tokens=320,
        user_prompt=(
            "Edit the following Python file to add a `timeout_seconds: float = 30.0` field to "
            "`ServerConfig`, validate that `timeout_seconds > 0` in `validate_config`, and pass "
            "it through `build_default_config`. Return the COMPLETE updated file verbatim with "
            "only those targeted edits:\n\n"
            "```python\n"
            "from dataclasses import dataclass\n"
            "from pathlib import Path\n\n"
            "@dataclass\n"
            "class ServerConfig:\n"
            "    host: str = '127.0.0.1'\n"
            "    port: int = 8091\n"
            "    max_slots: int = 4\n"
            "    max_ctx: int = 32768\n"
            "    enable_cache: bool = True\n"
            "    cache_dir: Path = Path('./cache')\n\n"
            "def validate_config(cfg: ServerConfig) -> None:\n"
            "    if not cfg.host:\n"
            "        raise ValueError('host must be non-empty')\n"
            "    if cfg.port <= 0 or cfg.port > 65535:\n"
            "        raise ValueError('port out of range')\n"
            "    if cfg.max_slots < 1 or cfg.max_slots > 32:\n"
            "        raise ValueError('max_slots must be in 1..32')\n"
            "    if cfg.max_ctx < 512:\n"
            "        raise ValueError('max_ctx must be >= 512')\n\n"
            "def build_default_config(port: int = 8091) -> ServerConfig:\n"
            "    cfg = ServerConfig(\n"
            "        host='127.0.0.1',\n"
            "        port=port,\n"
            "        max_slots=4,\n"
            "        max_ctx=32768,\n"
            "        enable_cache=True,\n"
            "        cache_dir=Path('./cache'),\n"
            "    )\n"
            "    validate_config(cfg)\n"
            "    return cfg\n"
            "```"
        ),
    ),
    FixedPrompt(
        id="file_edit_02_cpp_struct",
        category="file_edit",
        max_tokens=320,
        user_prompt=(
            "Update the following C++20 header to add a `uint64_t rejected_tokens = 0;` counter "
            "to `StepCounters`, update `record_step` to accept `uint32_t rejected` and accumulate "
            "it, and reset it in `reset()`. Return the COMPLETE updated header verbatim:\n\n"
            "```cpp\n"
            "#pragma once\n"
            "#include <cstdint>\n\n"
            "namespace telemetry {\n\n"
            "struct StepCounters {\n"
            "    uint64_t steps_total = 0;\n"
            "    uint64_t accepted_tokens = 0;\n"
            "    uint64_t drafted_tokens = 0;\n"
            "    double total_ms = 0.0;\n\n"
            "    void record_step(uint32_t accepted, uint32_t drafted, double elapsed_ms) noexcept {\n"
            "        ++steps_total;\n"
            "        accepted_tokens += accepted;\n"
            "        drafted_tokens += drafted;\n"
            "        if (elapsed_ms > 0.0) {\n"
            "            total_ms += elapsed_ms;\n"
            "        }\n"
            "    }\n\n"
            "    double mean_tokens_per_step() const noexcept {\n"
            "        return steps_total > 0 ? static_cast<double>(accepted_tokens) / static_cast<double>(steps_total) : 0.0;\n"
            "    }\n\n"
            "    void reset() noexcept {\n"
            "        steps_total = 0;\n"
            "        accepted_tokens = 0;\n"
            "        drafted_tokens = 0;\n"
            "        total_ms = 0.0;\n"
            "    }\n"
            "};\n\n"
            "} // namespace telemetry\n"
            "```"
        ),
    ),
    FixedPrompt(
        id="file_edit_03_json_manifest",
        category="file_edit",
        max_tokens=320,
        user_prompt=(
            "Edit this JSON configuration by changing `version` from `1.2.0` to `1.3.0`, setting "
            "`scheduler.max_batch_slots` to `8`, and adding `\"metrics_path\": \"/v1/monitor/metrics\"` "
            "under `http`. Keep every other key and value identical and return the COMPLETE JSON:\n\n"
            "```json\n"
            "{\n"
            "  \"name\": \"inference-gateway\",\n"
            "  \"version\": \"1.2.0\",\n"
            "  \"http\": {\n"
            "    \"host\": \"127.0.0.1\",\n"
            "    \"port\": 8091,\n"
            "    \"health_path\": \"/health\",\n"
            "    \"cors_enabled\": true,\n"
            "    \"request_timeout_ms\": 60000\n"
            "  },\n"
            "  \"scheduler\": {\n"
            "    \"max_batch_slots\": 4,\n"
            "    \"interleave_prefill_chunk\": 256,\n"
            "    \"decode_deadline_ms\": 50,\n"
            "    \"enable_prompt_cache\": true\n"
            "  },\n"
            "  \"logging\": {\n"
            "    \"level\": \"info\",\n"
            "    \"structured\": true,\n"
            "    \"flush_every_line\": true\n"
            "  }\n"
            "}\n"
            "```"
        ),
    ),
    FixedPrompt(
        id="file_edit_04_python_retry",
        category="file_edit",
        max_tokens=320,
        user_prompt=(
            "Modify the following Python module so `RetryPolicy` includes `max_delay_s: float = 10.0` "
            "and `backoff_delay` caps the returned delay at `policy.max_delay_s`. Return the COMPLETE "
            "updated module verbatim:\n\n"
            "```python\n"
            "from dataclasses import dataclass\n"
            "from typing import Callable, TypeVar\n"
            "import time\n\n"
            "T = TypeVar('T')\n\n"
            "@dataclass(frozen=True)\n"
            "class RetryPolicy:\n"
            "    max_attempts: int = 3\n"
            "    base_delay_s: float = 0.25\n"
            "    backoff_factor: float = 2.0\n\n"
            "def backoff_delay(policy: RetryPolicy, attempt: int) -> float:\n"
            "    if attempt <= 0:\n"
            "        return 0.0\n"
            "    return policy.base_delay_s * (policy.backoff_factor ** (attempt - 1))\n\n"
            "def run_with_retry(fn: Callable[[], T], policy: RetryPolicy) -> T:\n"
            "    last_err: Exception | None = None\n"
            "    for attempt in range(1, policy.max_attempts + 1):\n"
            "        try:\n"
            "            return fn()\n"
            "        except Exception as exc:\n"
            "            last_err = exc\n"
            "            if attempt < policy.max_attempts:\n"
            "                time.sleep(backoff_delay(policy, attempt))\n"
            "    assert last_err is not None\n"
            "    raise last_err\n"
            "```"
        ),
    ),
    # --- Summarization (3) ---
    FixedPrompt(
        id="summ_01_postmortem",
        category="summarization",
        max_tokens=200,
        user_prompt=(
            "Summarize the following incident report in 4 bullet points covering root cause, "
            "user impact, immediate mitigation, and permanent fix:\n\n"
            "On Tuesday at 14:12 UTC, p99 latency on the inference gateway jumped from 42 ms to "
            "310 ms after a background health monitor began polling every 2 seconds with a small "
            "16-token probe prompt. Each probe temporarily overlapped long streaming requests on "
            "slot 1, causing the scheduler to enter batched 2-slot decode and clear single-slot "
            "speculative drafter ownership. Because ownership was never restored once the probe "
            "finished, long answers remained on plain 1-token decoding for the remainder of their "
            "generation, cutting throughput from 160 tok/s to 40 tok/s. Operators paused the "
            "background probe at 14:27 UTC to restore throughput. The permanent fix re-acquires "
            "drafter ownership whenever active slots drop back to 1."
        ),
    ),
    FixedPrompt(
        id="summ_02_release_notes",
        category="summarization",
        max_tokens=200,
        user_prompt=(
            "Summarize the key engineering improvements below into a concise 3-sentence executive "
            "summary:\n\n"
            "This release introduces four shared speculative-decoding improvements: (1) per-step "
            "telemetry exposing copied, drafted, and plain step counts plus a 16-bucket step-length "
            "histogram; (2) an adaptive copy drafter that tracks hit rates per match-length bucket "
            "and only overrides neural drafting when expected copy gain exceeds neural draft gain, "
            "allowing up to 15 copied tokens on file edits; (3) removal of an off-by-one 15-node "
            "clamp so verification fills all 16 rows (1 anchor plus 15 guesses); and (4) softened "
            "whole-path probability scoring in the draft tree builder without artificial depth decay."
        ),
    ),
    FixedPrompt(
        id="summ_03_architecture_note",
        category="summarization",
        max_tokens=200,
        user_prompt=(
            "Condense this technical note into 5 short bullet points:\n\n"
            "Our clean-room inference engine separates core GGUF parsing and hardware planning "
            "from the GPU execution layer and the HTTP/SSE server. Every quantized matrix-vector "
            "kernel is instantiated from a shared template trait so all 33 active quantization "
            "formats receive identical fused epilogues, non-temporal decode loads, and Wave32 "
            "reductions. During decode, static HIP graphs eliminate host launch overhead while "
            "maintaining bit-identical greedy parity against eager execution. Prompt prefixes "
            "are cached across VRAM, pinned host RAM, and optional disk snapshots without writing "
            "to SSD during active turns."
        ),
    ),
]


def http_json_request(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 300.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
        method = "POST"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def run_single_prompt(
    base_url: str,
    prompt: FixedPrompt,
    model: str,
    seed: int,
    max_tokens_override: int | None,
    endpoint: str,
    api_key: str | None,
    timeout_s: float,
) -> dict[str, Any]:
    max_toks = max_tokens_override if max_tokens_override is not None else prompt.max_tokens
    if endpoint == "completions":
        url = f"{base_url.rstrip('/')}/v1/completions"
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt.user_prompt,
            "max_tokens": max_toks,
            "temperature": 0.0,
            "seed": seed,
            "stream": False,
            "cache_prompt": False,
        }
    else:
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt.user_prompt}],
            "max_tokens": max_toks,
            "temperature": 0.0,
            "seed": seed,
            "stream": False,
            "cache_prompt": False,
        }

    t0 = time.perf_counter()
    resp = http_json_request(url, payload=payload, timeout_s=timeout_s, api_key=api_key)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    choice = (resp.get("choices") or [{}])[0]
    if endpoint == "completions":
        text = choice.get("text") or ""
        reasoning = ""
    else:
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
    full_text = f"{reasoning}\n---\n{text}" if reasoning else text

    usage = resp.get("usage") or {}
    timings = resp.get("timings") or {}

    comp_tokens = int(usage.get("completion_tokens", timings.get("predicted_n", 0)) or 0)
    prompt_tokens = int(usage.get("prompt_tokens", timings.get("prompt_n", 0)) or 0)
    pred_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
    prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    decode_steps = int(timings.get("decode_steps", 0) or 0)
    step_kinds = timings.get("step_kind_counts") or {"plain": 0, "drafted": 0, "copied": 0}
    hist_raw = timings.get("step_len_hist") or [0] * 16
    hist = [int(x) for x in (list(hist_raw) + [0] * 16)[:16]]

    rows_used = int(timings.get("rows_used", 0) or 0)
    guesses_offered = int(timings.get("guesses_offered", 0) or 0)
    guesses_accepted = int(timings.get("guesses_accepted", 0) or 0)
    draft_ms = float(timings.get("draft_ms", 0.0) or 0.0)
    verify_ms = float(timings.get("verify_ms", 0.0) or 0.0)
    host_ms = float(timings.get("host_ms", 0.0) or 0.0)

    # Tokens emitted across decode steps (weighted sum of step_len_hist if available)
    step_tokens = sum((i + 1) * c for i, c in enumerate(hist))
    if step_tokens == 0 and decode_steps > 0:
        step_tokens = max(0, comp_tokens - 1)

    tokens_per_step = (step_tokens / decode_steps) if decode_steps > 0 else 0.0
    ms_per_step = (pred_ms / decode_steps) if decode_steps > 0 and pred_ms > 0.0 else 0.0
    decode_tps = (comp_tokens * 1000.0 / pred_ms) if pred_ms > 0.0 and comp_tokens > 0 else 0.0

    return {
        "id": prompt.id,
        "category": prompt.category,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "finish_reason": choice.get("finish_reason", ""),
        "wall_ms": round(wall_ms, 3),
        "prompt_ms": round(prompt_ms, 3),
        "predicted_ms": round(pred_ms, 3),
        "decode_tps": round(decode_tps, 3),
        "decode_steps": decode_steps,
        "step_tokens": step_tokens,
        "tokens_per_step": round(tokens_per_step, 4),
        "ms_per_step": round(ms_per_step, 4),
        "step_kind_counts": {
            "plain": int(step_kinds.get("plain", 0) or 0),
            "drafted": int(step_kinds.get("drafted", 0) or 0),
            "copied": int(step_kinds.get("copied", 0) or 0),
        },
        "last_step_kind": str(timings.get("last_step_kind", "none")),
        "rows_used": rows_used,
        "guesses_offered": guesses_offered,
        "guesses_accepted": guesses_accepted,
        "step_len_hist": hist,
        "draft_ms": round(draft_ms, 3),
        "verify_ms": round(verify_ms, 3),
        "host_ms": round(host_ms, 3),
        "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "output_text": full_text,
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_comp = sum(r["completion_tokens"] for r in records)
    total_pred_ms = sum(r["predicted_ms"] for r in records)
    total_steps = sum(r["decode_steps"] for r in records)
    total_step_toks = sum(r["step_tokens"] for r in records)
    total_rows = sum(r["rows_used"] for r in records)
    total_offered = sum(r["guesses_offered"] for r in records)
    total_accepted = sum(r["guesses_accepted"] for r in records)
    total_draft_ms = sum(r["draft_ms"] for r in records)
    total_verify_ms = sum(r["verify_ms"] for r in records)
    total_host_ms = sum(r["host_ms"] for r in records)

    hist = [0] * 16
    kinds = {"plain": 0, "drafted": 0, "copied": 0}
    step_ms_samples: list[float] = []
    for r in records:
        for i in range(16):
            hist[i] += r["step_len_hist"][i]
        for k in kinds:
            kinds[k] += r["step_kind_counts"].get(k, 0)
        if r["ms_per_step"] > 0.0:
            step_ms_samples.append(r["ms_per_step"])

    decode_tps = (total_comp * 1000.0 / total_pred_ms) if total_pred_ms > 0.0 else 0.0
    toks_per_step = (total_step_toks / total_steps) if total_steps > 0 else 0.0
    mean_ms_per_step = (total_pred_ms / total_steps) if total_steps > 0 and total_pred_ms > 0.0 else 0.0
    p50_ms_per_step = statistics.median(step_ms_samples) if step_ms_samples else 0.0
    mean_rows = (total_rows / total_steps) if total_steps > 0 else 0.0
    accept_rate = (total_accepted / total_offered) if total_offered > 0 else 0.0

    kind_shares = {
        k: round((v / total_steps) if total_steps > 0 else 0.0, 4) for k, v in kinds.items()
    }

    return {
        "prompts": len(records),
        "completion_tokens": total_comp,
        "predicted_ms": round(total_pred_ms, 3),
        "decode_tps": round(decode_tps, 3),
        "decode_steps": total_steps,
        "tokens_per_step": round(toks_per_step, 4),
        "ms_per_step_mean": round(mean_ms_per_step, 4),
        "ms_per_step_p50": round(p50_ms_per_step, 4),
        "step_kind_counts": kinds,
        "step_kind_shares": kind_shares,
        "rows_used": total_rows,
        "mean_rows_per_step": round(mean_rows, 4),
        "guesses_offered": total_offered,
        "guesses_accepted": total_accepted,
        "guess_acceptance_rate": round(accept_rate, 4),
        "step_len_hist": hist,
        "draft_ms": round(total_draft_ms, 3),
        "verify_ms": round(total_verify_ms, 3),
        "host_ms": round(total_host_ms, 3),
    }


def build_report(records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r)
    cat_summary = {cat: summarize_results(recs) for cat, recs in sorted(by_cat.items())}
    return {
        "meta": meta,
        "overall": summarize_results(records),
        "by_category": cat_summary,
        "records": records,
    }


def compare_reports(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    base_by_id = {r["id"]: r for r in base.get("records", [])}
    cand_by_id = {r["id"]: r for r in cand.get("records", [])}
    shared_ids = [pid for pid in base_by_id if pid in cand_by_id]

    exact_matches = 0
    mismatches: list[dict[str, Any]] = []
    for pid in shared_ids:
        b_txt = base_by_id[pid].get("output_text", "")
        c_txt = cand_by_id[pid].get("output_text", "")
        if b_txt == c_txt:
            exact_matches += 1
        else:
            diff_pos = 0
            lim = min(len(b_txt), len(c_txt))
            while diff_pos < lim and b_txt[diff_pos] == c_txt[diff_pos]:
                diff_pos += 1
            mismatches.append(
                {
                    "id": pid,
                    "first_diff_char": diff_pos,
                    "base_snippet": b_txt[max(0, diff_pos - 20) : diff_pos + 40],
                    "cand_snippet": c_txt[max(0, diff_pos - 20) : diff_pos + 40],
                }
            )

    def pct_delta(old_v: float, new_v: float) -> float:
        if old_v <= 0.0:
            return 0.0
        return round(((new_v - old_v) / old_v) * 100.0, 2)

    b_ov = base["overall"]
    c_ov = cand["overall"]
    cat_deltas: dict[str, Any] = {}
    for cat, b_cat in base.get("by_category", {}).items():
        c_cat = cand.get("by_category", {}).get(cat)
        if not c_cat:
            continue
        cat_deltas[cat] = {
            "base_tps": b_cat["decode_tps"],
            "cand_tps": c_cat["decode_tps"],
            "tps_delta_pct": pct_delta(b_cat["decode_tps"], c_cat["decode_tps"]),
            "base_tok_per_step": b_cat["tokens_per_step"],
            "cand_tok_per_step": c_cat["tokens_per_step"],
            "base_copied_share": b_cat["step_kind_shares"]["copied"],
            "cand_copied_share": c_cat["step_kind_shares"]["copied"],
        }

    return {
        "shared_prompts": len(shared_ids),
        "exact_text_matches": exact_matches,
        "byte_exact": (exact_matches == len(shared_ids) and len(shared_ids) > 0),
        "mismatches": mismatches,
        "overall_delta": {
            "base_tps": b_ov["decode_tps"],
            "cand_tps": c_ov["decode_tps"],
            "tps_delta_pct": pct_delta(b_ov["decode_tps"], c_ov["decode_tps"]),
            "base_tok_per_step": b_ov["tokens_per_step"],
            "cand_tok_per_step": c_ov["tokens_per_step"],
            "base_ms_per_step_p50": b_ov["ms_per_step_p50"],
            "cand_ms_per_step_p50": c_ov["ms_per_step_p50"],
            "ms_per_step_p50_delta_pct": pct_delta(b_ov["ms_per_step_p50"], c_ov["ms_per_step_p50"]),
        },
        "by_category_delta": cat_deltas,
    }


def print_summary(report: dict[str, Any], diff: dict[str, Any] | None = None) -> None:
    ov = report["overall"]
    print(
        f"Overall ({ov['prompts']} prompts): {ov['decode_tps']:.2f} tok/s | "
        f"{ov['tokens_per_step']:.3f} tok/step | "
        f"ms/step mean={ov['ms_per_step_mean']:.2f} p50={ov['ms_per_step_p50']:.2f} | "
        f"rows/step={ov['mean_rows_per_step']:.2f} | "
        f"kinds={ov['step_kind_counts']}"
    )
    print(
        f"  Timing breakdown (ms): draft={ov['draft_ms']:.1f} verify={ov['verify_ms']:.1f} "
        f"host={ov['host_ms']:.1f} | guesses={ov['guesses_accepted']}/{ov['guesses_offered']} "
        f"({ov['guess_acceptance_rate'] * 100.0:.1f}%)"
    )
    print(f"  Step-length histogram (1..16): {ov['step_len_hist']}")
    for cat, cs in report["by_category"].items():
        print(
            f"  [{cat:13s}] {cs['decode_tps']:7.2f} tok/s | {cs['tokens_per_step']:.3f} tok/step | "
            f"copied={cs['step_kind_counts']['copied']} drafted={cs['step_kind_counts']['drafted']} "
            f"plain={cs['step_kind_counts']['plain']}"
        )
    if diff is not None:
        od = diff["overall_delta"]
        print(
            f"Compare vs baseline: byte_exact={diff['byte_exact']} "
            f"({diff['exact_text_matches']}/{diff['shared_prompts']}) | "
            f"tps={od['base_tps']:.2f} -> {od['cand_tps']:.2f} ({od['tps_delta_pct']:+.2f}%) | "
            f"tok/step={od['base_tok_per_step']:.3f} -> {od['cand_tok_per_step']:.3f}"
        )
        for cat, cd in diff["by_category_delta"].items():
            print(
                f"  delta[{cat:13s}]: {cd['base_tps']:.2f} -> {cd['cand_tps']:.2f} ({cd['tps_delta_pct']:+.2f}%) | "
                f"tok/step {cd['base_tok_per_step']:.3f} -> {cd['cand_tok_per_step']:.3f} | "
                f"copied_share {cd['base_copied_share']:.3f} -> {cd['cand_copied_share']:.3f}"
            )


def run_selftest() -> int:
    assert len(FIXED_PROMPTS) == 20, f"Expected 20 prompts, got {len(FIXED_PROMPTS)}"
    cats = {p.category for p in FIXED_PROMPTS}
    expected_cats = {"prose", "reasoning", "code", "json", "file_edit", "summarization"}
    assert cats == expected_cats, f"Unexpected categories: {cats}"
    assert sum(1 for p in FIXED_PROMPTS if p.category == "file_edit") >= 4

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msg = body["messages"][0]["content"] if "messages" in body else body.get("prompt", "")
            is_edit = "COMPLETE" in msg
            digest = hashlib.sha256(msg.encode("utf-8")).hexdigest()[:16]
            text = f"deterministic-reply-{digest}"
            hist = [0] * 16
            if is_edit:
                hist[14] = 2  # 15 tokens/step
                kinds = {"plain": 0, "drafted": 0, "copied": 2}
                pred_ms = 24.0
                rows = 32
                offered = 30
                accepted = 28
            else:
                hist[4] = 4  # 5 tokens/step
                kinds = {"plain": 0, "drafted": 4, "copied": 0}
                pred_ms = 60.0
                rows = 64
                offered = 60
                accepted = 16
            resp = {
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 64, "completion_tokens": 30 if is_edit else 20},
                "timings": {
                    "prompt_n": 64,
                    "prompt_ms": 10.0,
                    "predicted_n": 30 if is_edit else 20,
                    "predicted_ms": pred_ms,
                    "decode_steps": sum(hist),
                    "step_kind_counts": kinds,
                    "last_step_kind": "copied" if is_edit else "drafted",
                    "rows_used": rows,
                    "guesses_offered": offered,
                    "guesses_accepted": accepted,
                    "step_len_hist": hist,
                    "draft_ms": 0.0 if is_edit else 12.0,
                    "verify_ms": 20.0 if is_edit else 42.0,
                    "host_ms": 4.0 if is_edit else 6.0,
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
        base_url = f"http://127.0.0.1:{port}"
        recs_a = [
            run_single_prompt(base_url, p, "mock", 42, None, "chat", None, 10.0)
            for p in FIXED_PROMPTS
        ]
        recs_b = [
            run_single_prompt(base_url, p, "mock", 42, None, "chat", None, 10.0)
            for p in FIXED_PROMPTS
        ]
        rep_a = build_report(recs_a, {"tag": "base"})
        rep_b = build_report(recs_b, {"tag": "cand"})
        assert rep_a["overall"]["prompts"] == 20
        assert rep_a["overall"]["step_kind_counts"]["copied"] == 8
        assert rep_a["overall"]["step_kind_counts"]["drafted"] == 64
        assert sum(rep_a["overall"]["step_len_hist"]) == rep_a["overall"]["decode_steps"]
        assert rep_a["by_category"]["file_edit"]["tokens_per_step"] == 15.0

        diff_same = compare_reports(rep_a, rep_b)
        assert diff_same["byte_exact"] is True
        assert diff_same["exact_text_matches"] == 20

        # Mutate 1 character to verify mismatch detection works cleanly
        recs_b[0]["output_text"] += "!"
        diff_mut = compare_reports(rep_a, build_report(recs_b, {"tag": "mut"}))
        assert diff_mut["byte_exact"] is False
        assert len(diff_mut["mismatches"]) == 1

        with tempfile.TemporaryDirectory() as td:
            p_out = Path(td) / "rep.json"
            p_out.write_text(json.dumps(rep_a, indent=2), encoding="utf-8")
            assert json.loads(p_out.read_text(encoding="utf-8"))["overall"]["prompts"] == 20
    finally:
        srv.shutdown()
        srv.server_close()

    print("bench_fixed_text.py --selftest: PASS (20 prompts, telemetry aggregation, byte-exact diff)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fixed-text deterministic decode speed & parity harness (S0.1)")
    ap.add_argument("--url", default="http://127.0.0.1:8091", help="Base URL of valinor-server")
    ap.add_argument("--model", default="default", help="Model name field for OpenAI requests")
    ap.add_argument("--endpoint", choices=["chat", "completions"], default="chat")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=None, help="Override per-prompt max_tokens")
    ap.add_argument("--categories", default="", help="Comma-separated category filter (empty = all 20)")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of prompts (0 = all)")
    ap.add_argument("--warmup", type=int, default=1, help="Untimed warmup requests before measurement")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="", help="Path to write full JSON report (including exact outputs)")
    ap.add_argument("--compare", default="", help="Baseline JSON report path for byte-exact diff & speedup delta")
    ap.add_argument("--fail-on-diff", action="store_true", help="Exit non-zero if any output text differs from --compare")
    ap.add_argument("--selftest", action="store_true", help="Run offline mock self-test")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    prompts = list(FIXED_PROMPTS)
    if args.categories.strip():
        wanted = {c.strip() for c in args.categories.split(",") if c.strip()}
        prompts = [p for p in prompts if p.category in wanted]
    if args.limit > 0:
        prompts = prompts[: args.limit]
    if not prompts:
        print("Error: no prompts selected", file=sys.stderr)
        return 2

    for wi in range(args.warmup):
        _ = run_single_prompt(
            args.url, prompts[0], args.model, args.seed, 32, args.endpoint, args.api_key, args.timeout
        )

    records: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts, start=1):
        rec = run_single_prompt(
            args.url, prompt, args.model, args.seed, args.max_tokens, args.endpoint, args.api_key, args.timeout
        )
        records.append(rec)
        print(
            f"[{idx:02d}/{len(prompts):02d}] {prompt.id:30s} "
            f"{rec['decode_tps']:7.2f} tok/s | {rec['tokens_per_step']:.2f} tok/step | "
            f"steps={rec['decode_steps']:3d} kinds={rec['step_kind_counts']}"
        )

    monitor_metrics = None
    try:
        monitor_metrics = http_json_request(
            f"{args.url.rstrip('/')}/v1/monitor/metrics", timeout_s=10.0, api_key=args.api_key
        )
    except Exception:
        monitor_metrics = None

    report = build_report(
        records,
        {
            "label": args.label,
            "url": args.url,
            "endpoint": args.endpoint,
            "seed": args.seed,
            "timestamp_unix": round(time.time(), 3),
            "monitor_metrics": monitor_metrics,
        },
    )

    diff = None
    if args.compare:
        base = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        diff = compare_reports(base, report)
        report["comparison"] = diff

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print_summary(report, diff)
    if args.fail_on_diff and diff is not None and not diff["byte_exact"]:
        print(f"ERROR: byte-exact diff failed ({len(diff['mismatches'])} mismatches)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

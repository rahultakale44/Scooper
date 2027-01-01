"""ST-1 — Streaming concurrency isolation benchmark (BASELINE).

Measures cross-stream contamination caused by defect D-1:

    runtime/stream.py::_run_streaming_loop temporarily mutates
    ``executor.model_provider = interceptor`` and restores it in a
    ``finally`` block.  Two overlapping ``execute_stream()`` calls on one
    shared ``AgentExecutor`` therefore interfere through that shared
    attribute.

What this benchmark measures (all against the CURRENT, unmodified
implementation):

  * Cross-stream text contamination — a stream receiving TextChunkEvents
    whose content carries another stream's unique token.
  * Incorrect execution-ID association — TextChunkEvents inside one
    stream carrying an execution_id that is not that stream's own
    (uniform per-stream ID is the correct invariant).
  * Missing terminal events — a stream ending with neither
    StreamCompletionEvent nor StreamErrorEvent (the expected outcome of
    the ``assert isinstance(executor.model_provider, StreamingModelProvider)``
    failing for the late-starting stream while a foreign interceptor is
    installed, which ``AgentStream._run`` swallows as a generic error).
  * Duplicated terminal events — more than one terminal event per stream.
  * Incomplete delivery — a stream that completes but never receives its
    own full chunk payload (routing fell back to the provider's
    non-streaming ``generate()`` after a restore).

Deterministic reproduction technique
------------------------------------
Every stream receives a unique token (e.g. ``R0G007A``).  The shared fake
provider echoes that token as K distinct word-chunks, so payload
ownership is exactly checkable by substring.  For GATED pairs the
provider parks after its first chunk on an ``asyncio.Event`` pair:

    arrived[token].set()   # stream is mid-generate_stream, interceptor installed
    await release[token].wait()

While stream A is parked, the harness starts stream B.  B's
``_run_streaming_loop`` reads ``executor.model_provider`` — currently A's
interceptor — and the install-time isinstance assertion fails.  No
timing sleeps are used for this path; the gate alone forces the
interleaving.  UNGATED pairs run both consumers under ``asyncio.gather``
and record whatever the real scheduler produces, as a secondary
realistic workload.  Both modes use an identical workload and
configuration.

This file intentionally contains ONLY benchmark code.  It does not
import or patch Scooper internals beyond the public API and the
provider extension point, and it does not modify any Scooper source.

Run:
    python benchmarks/streaming/bench_stream_isolation.py \
        --runs 5 --pairs 200 --words 6
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Import bootstrap: allow running as a plain script from the repo root even if
# the editable install is absent.  No new dependencies are introduced.
# --------------------------------------------------------------------------- #
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from scooper.config import ModelProviderConfig, ScooperConfig  # noqa: E402
from scooper.models.base import (  # noqa: E402
    ModelRequest,
    ModelResponse,
    StreamChunk,
    StreamingModelProvider,
)
from scooper.runtime import (  # noqa: E402
    Agent,
    AgentConfig,
    AgentExecutor,
    StreamCompletionEvent,
    StreamErrorEvent,
    TextChunkEvent,
)

REPORTS_DIR = _REPO_ROOT / "benchmarks" / "reports"

# Token embedded in the streamed payload of every stream.  Mode char:
#   G = gated pair (deterministic interleaving via asyncio.Event gates)
#   U = ungated pair (natural gather scheduling)
TOKEN_RE = re.compile(r"\bR\d+[GU]\d{3}[AB]\b")


# --------------------------------------------------------------------------- #
# Deterministic shared streaming provider
# --------------------------------------------------------------------------- #


class GatedEchoStreamingProvider(StreamingModelProvider):
    """Stateless-per-request echo provider shared by every stream.

    ``generate_stream`` parses the stream's task token out of the last user
    message and streams that token's unique word payload chunk by chunk.
    ``generate`` returns the same payload whole (this is the non-streaming
    fallback path that D-1's restore/routing windows can silently select).

    The provider is SHARED across all streams of a run, exactly like one
    Ollama client shared by concurrent tasks in a real application.
    """

    def __init__(self, words_per_stream: int) -> None:
        self.words_per_stream = words_per_stream
        # token -> (arrived, release) gates, used only for mode 'G'
        self._arrived: dict[str, asyncio.Event] = {}
        self._release: dict[str, asyncio.Event] = {}
        # counters for routing forensics
        self.stream_calls: dict[str, int] = {}
        self.generate_calls: dict[str, int] = {}

    # -- gate plumbing (harness-facing) ------------------------------------ #
    def register_gates(self, token: str) -> tuple[asyncio.Event, asyncio.Event]:
        arrived: asyncio.Event = asyncio.Event()
        release: asyncio.Event = asyncio.Event()
        self._arrived[token] = arrived
        self._release[token] = release
        return arrived, release

    # -- payload construction ---------------------------------------------- #
    def _payload_words(self, token: str) -> list[str]:
        words = [token] + [f"{token}-w{i}" for i in range(self.words_per_stream - 1)]
        return words

    def _token_from(self, request: ModelRequest) -> str | None:
        texts: list[str] = []
        if request.prompt:
            texts.append(request.prompt)
        for msg in request.messages or []:
            texts.append(msg.content or "")
        for text in reversed(texts):
            m = TOKEN_RE.search(text)
            if m:
                return m.group(0)
        return None

    # -- provider API ------------------------------------------------------- #
    async def generate(self, request: ModelRequest) -> ModelResponse:
        token = self._token_from(request)
        if token is None:
            return ModelResponse(response_type="text", content="", finish_reason="completed")
        self.generate_calls[token] = self.generate_calls.get(token, 0) + 1
        content = " ".join(self._payload_words(token))
        return ModelResponse(
            response_type="text",
            content=content,
            finish_reason="completed",
            token_count=len(self._payload_words(token)),
        )

    async def generate_stream(self, request: ModelRequest):  # type: ignore[override]
        return self._stream(request)

    async def _stream(self, request: ModelRequest):
        token = self._token_from(request)
        if token is None:
            yield StreamChunk(
                content="",
                is_final=True,
                final_response=ModelResponse(
                    response_type="text", content="", finish_reason="completed"
                ),
            )
            return

        self.stream_calls[token] = self.stream_calls.get(token, 0) + 1
        words = self._payload_words(token)
        gated = "G" in token

        for i, word in enumerate(words):
            yield StreamChunk(content=word, is_final=False)
            if gated and i == 0:
                # Park this stream mid-generate_stream with its interceptor
                # installed — the deterministic D-1 window.
                self._arrived[token].set()
                await self._release[token].wait()

        yield StreamChunk(
            content="",
            is_final=True,
            final_response=ModelResponse(
                response_type="text",
                content=" ".join(words),
                finish_reason="completed",
                token_count=len(words),
            ),
        )

    async def health_check(self) -> bool:
        return True


# --------------------------------------------------------------------------- #
# Per-stream record and classification
# --------------------------------------------------------------------------- #


@dataclass
class StreamRecord:
    run: int
    pair: int
    mode: str
    slot: str
    token: str
    expected_words: list[str] = field(default_factory=list)
    chunk_texts: list[str] = field(default_factory=list)
    chunk_exec_ids: list[str] = field(default_factory=list)
    terminal_events: list[str] = field(default_factory=list)
    terminal_exec_ids: list[str] = field(default_factory=list)
    # classification flags (filled by classify())
    completed: bool = False
    error_terminal: bool = False
    contaminated_text: bool = False
    wrong_execid: bool = False
    terminal_missing: bool = False
    terminal_duplicated: bool = False
    incomplete_delivery: bool = False
    foreign_tokens_seen: list[str] = field(default_factory=list)

    def as_csv_row(self) -> dict[str, Any]:
        return {
            "run": self.run,
            "pair": self.pair,
            "mode": self.mode,
            "slot": self.slot,
            "token": self.token,
            "chunk_count": len(self.chunk_texts),
            "chunk_exec_ids": ";".join(sorted(set(self.chunk_exec_ids))),
            "terminal_events": ";".join(self.terminal_events),
            "completed": self.completed,
            "error_terminal": self.error_terminal,
            "contaminated_text": self.contaminated_text,
            "wrong_execid": self.wrong_execid,
            "terminal_missing": self.terminal_missing,
            "terminal_duplicated": self.terminal_duplicated,
            "incomplete_delivery": self.incomplete_delivery,
            "foreign_tokens": ";".join(self.foreign_tokens_seen),
        }


def classify(rec: StreamRecord, all_tokens: set[str]) -> None:
    own = rec.token
    foreign = all_tokens - {own}

    rec.completed = any(t == "completion" for t in rec.terminal_events)
    rec.error_terminal = any(t == "error" for t in rec.terminal_events)

    # Cross-stream text contamination: any chunk carrying a foreign token.
    for text in rec.chunk_texts:
        hit = next((f for f in foreign if f in text), None)
        if hit is not None:
            rec.contaminated_text = True
            if hit not in rec.foreign_tokens_seen:
                rec.foreign_tokens_seen.append(hit)

    # Execution-ID association: chunks inside one stream must carry a single
    # uniform execution_id, and that id must match the terminal event's id
    # whenever both exist.
    chunk_ids = set(rec.chunk_exec_ids)
    terminal_ids = set(rec.terminal_exec_ids)
    if len(chunk_ids) > 1 or chunk_ids and terminal_ids and chunk_ids != terminal_ids:
        rec.wrong_execid = True

    # Terminal-event multiplicity.
    n_terminals = len(rec.terminal_events)
    rec.terminal_missing = n_terminals == 0
    rec.terminal_duplicated = n_terminals > 1

    # Incomplete delivery: completed stream that never received all of its
    # own payload words as chunks (routing fell back to generate()).
    if rec.completed:
        joined = " ".join(rec.chunk_texts)
        rec.incomplete_delivery = any(w not in joined for w in rec.expected_words)


def is_contaminated(rec: StreamRecord) -> bool:
    """Strict stream-level contamination: foreign payload OR wrong exec id."""
    return rec.contaminated_text or rec.wrong_execid


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #


def _token(run: int, mode: str, pair: int, slot: str) -> str:
    return f"R{run}{mode}{pair:03d}{slot}"


async def _consume_stream(
    executor: AgentExecutor,
    agent: Agent,
    token: str,
    rec: StreamRecord,
) -> None:
    """Iterate one stream and record everything it delivers."""
    stream = executor.execute_stream(agent, token)
    try:
        async for event in stream:
            if isinstance(event, TextChunkEvent):
                rec.chunk_texts.append(event.content)
                rec.chunk_exec_ids.append(event.execution_id)
            elif isinstance(event, StreamCompletionEvent):
                rec.terminal_events.append("completion")
                rec.terminal_exec_ids.append(event.execution_id)
            elif isinstance(event, StreamErrorEvent):
                rec.terminal_events.append("error")
                rec.terminal_exec_ids.append(event.execution_id)
    finally:
        # Ensure the background task is torn down even if iteration raised.
        await stream.cancel()


async def run_pair(
    executor: AgentExecutor,
    agent: Agent,
    provider: GatedEchoStreamingProvider,
    run: int,
    pair: int,
    mode: str,
) -> tuple[StreamRecord, StreamRecord]:
    token_a = _token(run, mode, pair, "A")
    token_b = _token(run, mode, pair, "B")

    rec_a = StreamRecord(
        run=run,
        pair=pair,
        mode=mode,
        slot="A",
        token=token_a,
        expected_words=provider._payload_words(token_a),
    )
    rec_b = StreamRecord(
        run=run,
        pair=pair,
        mode=mode,
        slot="B",
        token=token_b,
        expected_words=provider._payload_words(token_b),
    )

    if mode == "G":
        # Deterministic interleaving.  Register gates for BOTH tokens up front
        # so either stream can park inside generate_stream regardless of the
        # routing behaviour of the implementation under test.
        provider.register_gates(token_a)
        provider.register_gates(token_b)

        task_a = asyncio.get_event_loop().create_task(
            _consume_stream(executor, agent, token_a, rec_a)
        )
        arrived_a, release_a = provider._arrived[token_a], provider._release[token_a]
        arrived_b, release_b = provider._arrived[token_b], provider._release[token_b]

        # Wait until A is parked inside generate_stream — no sleeps, pure
        # event synchronisation.  On the current (unfixed) implementation this
        # also means A's interceptor currently holds executor.model_provider.
        await arrived_a.wait()

        # Start B while A is parked, then drive the loop with zero-length
        # yields until B has EITHER parked in its own generate_stream call
        # (post-fix routing reaches the provider) or its stream task has
        # finished (pre-fix: install-time routing failure kills the stream).
        task_b = asyncio.get_event_loop().create_task(
            _consume_stream(executor, agent, token_b, rec_b)
        )
        while not arrived_b.is_set() and not task_b.done():
            await asyncio.sleep(0)

        # Release both parks and collect both streams.
        release_a.set()
        release_b.set()
        await task_a
        await task_b
    else:
        # Ungated: natural gather scheduling, identical workload/config.
        await asyncio.gather(
            _consume_stream(executor, agent, token_a, rec_a),
            _consume_stream(executor, agent, token_b, rec_b),
        )

    return rec_a, rec_b


async def run_benchmark(runs: int, pairs: int, words: int) -> dict[str, Any]:
    records: list[StreamRecord] = []
    run_summaries: list[dict[str, Any]] = []
    provider_counters: list[dict[str, dict[str, int]]] = []

    for run in range(runs):
        provider = GatedEchoStreamingProvider(words_per_stream=words)
        config = ScooperConfig(log_level="CRITICAL", max_iterations=5)
        agent = Agent(
            AgentConfig(
                name="st1-agent",
                provider_config=ModelProviderConfig(
                    provider_type="fake",
                    base_url="http://localhost:8000",
                    model_name="st1",
                ),
            )
        )
        # ONE shared executor and ONE shared provider for the entire run —
        # exactly the deployment shape the defect describes.
        executor = AgentExecutor(config, provider)

        run_start = time.perf_counter()
        for pair in range(pairs):
            mode = "G" if pair % 2 == 0 else "U"
            rec_a, rec_b = await run_pair(executor, agent, provider, run, pair, mode)
            records.append(rec_a)
            records.append(rec_b)
        elapsed = time.perf_counter() - run_start

        run_tokens = {_token(run, "G", p, s) for p in range(pairs) for s in ("A", "B")} | {
            _token(run, "U", p, s) for p in range(pairs) for s in ("A", "B")
        }
        for rec in records:
            if rec.run == run:
                classify(rec, run_tokens)

        provider_counters.append(
            {
                "stream_calls": dict(provider.stream_calls),
                "generate_calls": dict(provider.generate_calls),
            }
        )

        run_records = [r for r in records if r.run == run]
        run_summaries.append(
            {
                "run": run,
                "streams": len(run_records),
                "elapsed_s": round(elapsed, 3),
                **aggregate(run_records)["totals"],
            }
        )

    return {
        "records": records,
        "run_summaries": run_summaries,
        "provider_counters": provider_counters,
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def aggregate(records: list[StreamRecord]) -> dict[str, Any]:
    total = len(records)
    contaminated = [r for r in records if is_contaminated(r)]
    completed = [r for r in records if r.completed]
    dead = [r for r in records if r.terminal_missing]
    duplicated = [r for r in records if r.terminal_duplicated]
    incomplete = [r for r in records if r.incomplete_delivery]
    err_terminal = [r for r in records if r.error_terminal]
    text_contaminated = [r for r in records if r.contaminated_text]
    wrong_id = [r for r in records if r.wrong_execid]

    # Event-based secondary metrics.
    total_chunk_events = sum(len(r.chunk_texts) for r in records)

    # Misrouted chunks: count chunk events carrying any foreign token of the
    # same run (event-based).
    by_run_tokens: dict[int, set[str]] = {}
    for r in records:
        by_run_tokens.setdefault(r.run, set()).add(r.token)
    misrouted_chunk_events = 0
    for r in records:
        foreign = by_run_tokens.get(r.run, set()) - {r.token}
        misrouted_chunk_events += sum(1 for t in r.chunk_texts if any(f in t for f in foreign))

    totals = {
        "total_streams": total,
        "completed_streams": len(completed),
        "contaminated_streams": len(contaminated),
        "text_contaminated_streams": len(text_contaminated),
        "wrong_execid_streams": len(wrong_id),
        "dead_streams_no_terminal": len(dead),
        "duplicated_terminal_streams": len(duplicated),
        "incomplete_delivery_streams": len(incomplete),
        "error_terminal_streams": len(err_terminal),
        "total_chunk_events": total_chunk_events,
        "misrouted_chunk_events": misrouted_chunk_events,
        "terminal_events_total": sum(len(r.terminal_events) for r in records),
        "expected_terminal_events": total,
    }
    rates = {
        # Stream-based rates (percent).
        "contamination_rate_pct": (round(len(contaminated) / total * 100, 3) if total else 0.0),
        "completion_rate_pct": (round(len(completed) / total * 100, 3) if total else 0.0),
        "missing_terminal_rate_pct": (round(len(dead) / total * 100, 3) if total else 0.0),
        "text_contamination_rate_pct": (
            round(len(text_contaminated) / total * 100, 3) if total else 0.0
        ),
        "wrong_execid_rate_pct": (round(len(wrong_id) / total * 100, 3) if total else 0.0),
        "incomplete_delivery_rate_pct": (round(len(incomplete) / total * 100, 3) if total else 0.0),
        # Event-based secondary rate: share of chunk events that were misrouted.
        "misrouted_chunk_event_rate_pct": (
            round(misrouted_chunk_events / total_chunk_events * 100, 3)
            if total_chunk_events
            else 0.0
        ),
    }
    # Mode split (G gated / U ungated), stream-based.
    split: dict[str, dict[str, Any]] = {}
    for mode in ("G", "U"):
        subset = [r for r in records if r.mode == mode]
        n = len(subset)
        split[mode] = {
            "total_streams": n,
            "contaminated_streams": sum(1 for r in subset if is_contaminated(r)),
            "dead_streams_no_terminal": sum(1 for r in subset if r.terminal_missing),
            "completed_streams": sum(1 for r in subset if r.completed),
            "incomplete_delivery_streams": sum(1 for r in subset if r.incomplete_delivery),
            "contamination_rate_pct": (
                round(sum(1 for r in subset if is_contaminated(r)) / n * 100, 3) if n else 0.0
            ),
            "missing_terminal_rate_pct": (
                round(sum(1 for r in subset if r.terminal_missing) / n * 100, 3) if n else 0.0
            ),
        }

    examples = [
        {
            "token": r.token,
            "mode": r.mode,
            "chunk_count": len(r.chunk_texts),
            "chunk_exec_ids": sorted(set(r.chunk_exec_ids)),
            "terminals": r.terminal_events,
            "foreign_tokens": r.foreign_tokens_seen,
            "flags": {
                "contaminated_text": r.contaminated_text,
                "wrong_execid": r.wrong_execid,
                "terminal_missing": r.terminal_missing,
                "incomplete_delivery": r.incomplete_delivery,
            },
        }
        for r in contaminated + dead + duplicated + incomplete
    ][:25]

    return {"totals": totals, "rates": rates, "mode_split": split, "examples": examples}


# --------------------------------------------------------------------------- #
# Report writing
# --------------------------------------------------------------------------- #


def write_reports(result: dict[str, Any], cfg: dict[str, Any], report_name: str) -> dict[str, Path]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    agg = aggregate(result["records"])

    json_path = REPORTS_DIR / f"{report_name}.json"
    csv_path = REPORTS_DIR / f"{report_name}.csv"
    md_path = REPORTS_DIR / f"{report_name}.md"

    payload = {
        "benchmark": "ST-1 streaming concurrency isolation (BASELINE)",
        "report_name": report_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "configuration": cfg,
        "metric_definitions": {
            "contamination_rate": "contaminated_streams / total_streams * 100 (stream-based; contaminated = foreign payload text OR non-uniform/mismatched execution id)",
            "completion_rate": "completed_streams / total_streams * 100 (stream-based; completed = exactly one StreamCompletionEvent observed)",
            "missing_terminal_rate": "streams with zero terminal events / total_streams * 100 (stream-based)",
            "misrouted_chunk_event_rate": "chunk events carrying a foreign token / total chunk events * 100 (event-based)",
        },
        "run_summaries": result["run_summaries"],
        "aggregate": agg,
        "provider_counters": result["provider_counters"],
        "records": [r.as_csv_row() for r in result["records"]],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(result["records"][0].as_csv_row().keys()))
        writer.writeheader()
        for rec in result["records"]:
            writer.writerow(rec.as_csv_row())

    md: list[str] = []
    md.append(f"# ST-1 Streaming Concurrency Isolation — {report_name}\n")
    md.append(f"Generated (UTC): {payload['generated_at']}\n")
    md.append("## Environment\n")
    md.append(
        f"- Python {payload['environment']['python']} on {payload['environment']['platform']}"
    )
    md.append(f"- CPU: {payload['environment']['processor']} ({payload['environment']['machine']})")
    md.append("- Scooper HEAD under test: see git log at benchmark time (no source modified)\n")
    md.append("## Configuration\n")
    for k, v in cfg.items():
        md.append(f"- {k}: {v}")
    md.append("\n## Methodology\n")
    md.append(
        "One shared AgentExecutor and one shared deterministic streaming provider per run. "
        "Every stream echoes a unique token payload as word-chunks. GATED pairs park the "
        "first stream inside generate_stream via asyncio.Event gates (interceptor installed), "
        "then start the second stream — forcing the D-1 overlap deterministically with no "
        "timing sleeps. UNGATED pairs run both consumers under asyncio.gather as a secondary "
        "realistic workload. All streams classify independently for foreign-payload chunks, "
        "execution-id uniformity, terminal-event multiplicity, and payload completeness.\n"
    )
    md.append("## Run-by-run\n")
    md.append("| run | streams | elapsed_s | contaminated | dead(no terminal) | completed |")
    md.append("|---|---|---|---|---|---|")
    for s in result["run_summaries"]:
        md.append(
            f"| {s['run']} | {s['streams']} | {s['elapsed_s']} | "
            f"{s['contaminated_streams']} | {s['dead_streams_no_terminal']} | {s['completed_streams']} |"
        )
    md.append("\n## Aggregate metrics\n")
    md.append("| metric | value |")
    md.append("|---|---|")
    for k, v in agg["totals"].items():
        md.append(f"| {k} | {v} |")
    for k, v in agg["rates"].items():
        md.append(f"| {k} | {v} |")
    md.append("\n### Mode split\n")
    md.append("| mode | streams | contaminated | dead | completed | incomplete |")
    md.append("|---|---|---|---|---|---|")
    for mode, s in agg["mode_split"].items():
        md.append(
            f"| {mode} | {s['total_streams']} | {s['contaminated_streams']} | "
            f"{s['dead_streams_no_terminal']} | {s['completed_streams']} | {s['incomplete_delivery_streams']} |"
        )
    md.append("\n## Reproduced failure examples (up to 25)\n")
    if agg["examples"]:
        md.append("```")
        for ex in agg["examples"]:
            md.append(json.dumps(ex))
        md.append("```")
    else:
        md.append("None observed under this workload.")
    md.append("\n## Limitations\n")
    md.append(
        "- Gated pairs force the install-window/routing overlap deterministically via "
        "asyncio.Event gates; observed manifestations on the implementation under test are "
        "recorded verbatim in the aggregate metrics and example records above.\n"
        "- Ungated pairs depend on real asyncio scheduling; results may vary by machine.\n"
        "- All measurements use fake providers; no real LLM calls are involved.\n"
        "- Metric definitions and workload are identical across report names; only the "
        "output basename differs (see the report_name field).\n"
    )
    md_path.write_text("\n".join(md), encoding="utf-8")

    return {"json": json_path, "csv": csv_path, "markdown": md_path}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


async def _main_async(cfg: dict[str, Any]) -> dict[str, Any]:
    return await run_benchmark(
        runs=cfg["runs"],
        pairs=cfg["pairs_per_run"],
        words=cfg["words_per_stream"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="ST-1 streaming isolation baseline")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--words", type=int, default=6, help="chunks per stream payload")
    parser.add_argument(
        "--report-name",
        default="st1_baseline",
        help="Output basename under benchmarks/reports (e.g. st1_after_fix)",
    )
    args = parser.parse_args()

    cfg = {
        "runs": args.runs,
        "pairs_per_run": args.pairs,
        "streams_per_pair": 2,
        "total_streams": args.runs * args.pairs * 2,
        "words_per_stream": args.words,
        "gated_pairs_per_run": (args.pairs + 1) // 2,
        "ungated_pairs_per_run": args.pairs // 2,
        "shared_executor_per_run": 1,
        "shared_provider_per_run": 1,
        "model": "deterministic fake echo streaming provider (no network)",
    }

    started = time.perf_counter()
    result = asyncio.run(_main_async(cfg))
    wall = time.perf_counter() - started

    paths = write_reports(result, cfg, args.report_name)
    agg = aggregate(result["records"])

    print("=" * 72)
    print(f"ST-1 STREAMING CONCURRENCY ISOLATION — {args.report_name.upper()}")
    print("=" * 72)
    print(f"config           : {cfg}")
    print(f"wall time        : {wall:.2f}s")
    for k, v in agg["totals"].items():
        print(f"{k:32}: {v}")
    for k, v in agg["rates"].items():
        print(f"{k:32}: {v}")
    for mode, s in agg["mode_split"].items():
        print(f"mode {mode}: {s}")
    print(f"reports          : {paths['json']}")
    print(f"                   {paths['csv']}")
    print(f"                   {paths['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

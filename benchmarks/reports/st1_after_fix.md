# ST-1 Streaming Concurrency Isolation — st1_after_fix

Generated (UTC): 2026-12-14T20:30:55.246821+00:00

## Environment

- Python 3.10.0 on Windows-10-10.0.26300-SP0
- CPU: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel (AMD64)
- Scooper HEAD under test: see git log at benchmark time (no source modified)

## Configuration

- runs: 5
- pairs_per_run: 200
- streams_per_pair: 2
- total_streams: 2000
- words_per_stream: 6
- gated_pairs_per_run: 100
- ungated_pairs_per_run: 100
- shared_executor_per_run: 1
- shared_provider_per_run: 1
- model: deterministic fake echo streaming provider (no network)

## Methodology

One shared AgentExecutor and one shared deterministic streaming provider per run. Every stream echoes a unique token payload as word-chunks. GATED pairs park the first stream inside generate_stream via asyncio.Event gates (interceptor installed), then start the second stream — forcing the D-1 overlap deterministically with no timing sleeps. UNGATED pairs run both consumers under asyncio.gather as a secondary realistic workload. All streams classify independently for foreign-payload chunks, execution-id uniformity, terminal-event multiplicity, and payload completeness.

## Run-by-run

| run | streams | elapsed_s | contaminated | dead(no terminal) | completed |
|---|---|---|---|---|---|
| 0 | 400 | 0.14 | 0 | 0 | 400 |
| 1 | 400 | 0.134 | 0 | 0 | 400 |
| 2 | 400 | 0.14 | 0 | 0 | 400 |
| 3 | 400 | 0.136 | 0 | 0 | 400 |
| 4 | 400 | 0.14 | 0 | 0 | 400 |

## Aggregate metrics

| metric | value |
|---|---|
| total_streams | 2000 |
| completed_streams | 2000 |
| contaminated_streams | 0 |
| text_contaminated_streams | 0 |
| wrong_execid_streams | 0 |
| dead_streams_no_terminal | 0 |
| duplicated_terminal_streams | 0 |
| incomplete_delivery_streams | 0 |
| error_terminal_streams | 0 |
| total_chunk_events | 12000 |
| misrouted_chunk_events | 0 |
| terminal_events_total | 2000 |
| expected_terminal_events | 2000 |
| contamination_rate_pct | 0.0 |
| completion_rate_pct | 100.0 |
| missing_terminal_rate_pct | 0.0 |
| text_contamination_rate_pct | 0.0 |
| wrong_execid_rate_pct | 0.0 |
| incomplete_delivery_rate_pct | 0.0 |
| misrouted_chunk_event_rate_pct | 0.0 |

### Mode split

| mode | streams | contaminated | dead | completed | incomplete |
|---|---|---|---|---|---|
| G | 1000 | 0 | 0 | 1000 | 0 |
| U | 1000 | 0 | 0 | 1000 | 0 |

## Reproduced failure examples (up to 25)

None observed under this workload.

## Limitations

- Gated pairs force the install-window/routing overlap deterministically via asyncio.Event gates; observed manifestations on the implementation under test are recorded verbatim in the aggregate metrics and example records above.
- Ungated pairs depend on real asyncio scheduling; results may vary by machine.
- All measurements use fake providers; no real LLM calls are involved.
- Metric definitions and workload are identical across report names; only the output basename differs (see the report_name field).

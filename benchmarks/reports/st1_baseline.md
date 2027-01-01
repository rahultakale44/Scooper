# ST-1 Streaming Concurrency Isolation — BASELINE

Generated (UTC): 2026-12-14T20:10:58.681655+00:00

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
| 0 | 400 | 0.131 | 100 | 0 | 400 |
| 1 | 400 | 0.132 | 100 | 0 | 400 |
| 2 | 400 | 0.151 | 100 | 0 | 400 |
| 3 | 400 | 0.14 | 100 | 0 | 400 |
| 4 | 400 | 0.139 | 100 | 0 | 400 |

## Aggregate metrics

| metric | value |
|---|---|
| total_streams | 2000 |
| completed_streams | 2000 |
| contaminated_streams | 500 |
| text_contaminated_streams | 500 |
| wrong_execid_streams | 0 |
| dead_streams_no_terminal | 0 |
| duplicated_terminal_streams | 0 |
| incomplete_delivery_streams | 500 |
| error_terminal_streams | 0 |
| total_chunk_events | 9500 |
| misrouted_chunk_events | 500 |
| terminal_events_total | 2000 |
| expected_terminal_events | 2000 |
| contamination_rate_pct | 25.0 |
| completion_rate_pct | 100.0 |
| missing_terminal_rate_pct | 0.0 |
| text_contamination_rate_pct | 25.0 |
| wrong_execid_rate_pct | 0.0 |
| incomplete_delivery_rate_pct | 25.0 |
| misrouted_chunk_event_rate_pct | 5.263 |

### Mode split

| mode | streams | contaminated | dead | completed | incomplete |
|---|---|---|---|---|---|
| G | 1000 | 500 | 0 | 1000 | 500 |
| U | 1000 | 0 | 0 | 1000 | 0 |

## Reproduced failure examples (up to 25)

```
{"token": "R0G000A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["fa6a4c02fac64ac1"], "terminals": ["completion"], "foreign_tokens": ["R0G000B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G002A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["275db3bb52f642dd"], "terminals": ["completion"], "foreign_tokens": ["R0G002B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G004A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["dee7b72efac4424c"], "terminals": ["completion"], "foreign_tokens": ["R0G004B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G006A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["782e782aafc446a9"], "terminals": ["completion"], "foreign_tokens": ["R0G006B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G008A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["87831805d9ac4378"], "terminals": ["completion"], "foreign_tokens": ["R0G008B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G010A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["f7d6259a5bb445d0"], "terminals": ["completion"], "foreign_tokens": ["R0G010B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G012A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["b6704c8e866a490e"], "terminals": ["completion"], "foreign_tokens": ["R0G012B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G014A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["8baf2017cda94c50"], "terminals": ["completion"], "foreign_tokens": ["R0G014B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G016A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["73658fc5f44f4974"], "terminals": ["completion"], "foreign_tokens": ["R0G016B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G018A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["ea9631703c824e01"], "terminals": ["completion"], "foreign_tokens": ["R0G018B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G020A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["f79f561cf7634a7f"], "terminals": ["completion"], "foreign_tokens": ["R0G020B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G022A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["053e0380bc4748d3"], "terminals": ["completion"], "foreign_tokens": ["R0G022B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G024A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["7dd19d411d634fe2"], "terminals": ["completion"], "foreign_tokens": ["R0G024B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G026A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["ce60931e7a5f4897"], "terminals": ["completion"], "foreign_tokens": ["R0G026B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G028A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["b5ee11b71fe04437"], "terminals": ["completion"], "foreign_tokens": ["R0G028B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G030A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["81b83ab4e4de4522"], "terminals": ["completion"], "foreign_tokens": ["R0G030B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G032A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["fd19266f684b490b"], "terminals": ["completion"], "foreign_tokens": ["R0G032B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G034A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["9394d26b409e4324"], "terminals": ["completion"], "foreign_tokens": ["R0G034B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G036A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["addb405231fa46d2"], "terminals": ["completion"], "foreign_tokens": ["R0G036B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G038A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["80731d2b2b2543e0"], "terminals": ["completion"], "foreign_tokens": ["R0G038B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G040A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["3c16a6612e7f4d4e"], "terminals": ["completion"], "foreign_tokens": ["R0G040B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G042A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["3a8469f4a74046d4"], "terminals": ["completion"], "foreign_tokens": ["R0G042B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G044A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["b69a7ff02b81454e"], "terminals": ["completion"], "foreign_tokens": ["R0G044B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G046A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["90a535390525455d"], "terminals": ["completion"], "foreign_tokens": ["R0G046B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
{"token": "R0G048A", "mode": "G", "chunk_count": 7, "chunk_exec_ids": ["6a98df32e5e34b18"], "terminals": ["completion"], "foreign_tokens": ["R0G048B"], "flags": {"contaminated_text": true, "wrong_execid": false, "terminal_missing": false, "incomplete_delivery": false}}
```

## Limitations

- Gated pairs reproduce the install-window overlap deterministically; the specific manifestation captured is the swallowed install-time assertion (dead stream, zero events) plus any scheduling-dependent text/exec-id contamination observed.
- Ungated pairs depend on real asyncio scheduling; results may vary by machine.
- All measurements use fake providers; no real LLM calls are involved.
- This is a baseline of the CURRENT implementation. No fix has been applied.

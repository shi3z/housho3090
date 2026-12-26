# Parallel Web Research

Many research agents on one GPU, built on what housho already has: fork with shared KV, prefix snapshots, continuous
batching. No other agent framework. Code: `webui/research.py` (orchestrator, fetcher, evidence store),
`webui/research_bench.py` (fixed corpus and benchmark), `/v1/ctx` in `src/server/serve.cpp`, page `/research` in the Web UI.

## How it works

1. **Shared prefix.** The lead fetches an overview of the topic once, then evaluates `system rules + goal + background`
   once and parks it as a snapshot (`POST /v1/ctx`, `snapshot: true`).
2. **Fork.** The planner and every researcher are forks of that context (`parent: id`): the history is shared, no KV is
   copied and nothing is evaluated again; each fork then appends its own assignment. Without `kv_share` every researcher gets
   its own prefix (the "independent" configuration); automatic prefix sharing (same prompt start, snapshot hit) is the
   scheduler's own and works with `snapshot_messages` on `/v1/ctx`.
3. **Tools off the batch.** A researcher answers with action lines (`SEARCH`, `FETCH`, `LOOKUP`, `NOTE`, `DONE`, `OPEN`).
   Tools run on threads (up to 3 per turn, concurrently). While a researcher waits for the network its context has no job, so
   it takes no part in the decode batch and keeps its KV; the next round appends only the tool result (measured: 2 to 12 new
   prompt tokens for a short answer, no re-prefill).
4. **Fetch deduplication.** `Fetcher`: single-flight per (kind, URL, request headers); cache of pages (text, title, fetch
   time, content hash); same content at another URL is flagged (`dup_content`) and the researcher is told it is not an
   independent source. Requests that carry a Cookie or Authorization header are never shared or cached. The live backend
   obeys robots.txt, spaces requests to one host by 1 s, identifies itself, accepts http(s) only and refuses private,
   loopback and link-local addresses (SSRF). PDFs go through `pdftotext` when installed.
5. **Evidence store** (sqlite in memory): sources (URL, title, time, hash, duplicate-of), facts (subject, attribute, value,
   URL, quote), topics (claims), open questions, conflicts. A fact is accepted only when the cited URL was fetched and the
   quote is on that page. Researchers query it with `LOOKUP: subject` (a few rows), they are never given the whole store; only
   the final report writer sees a compact digest. The vector search / external RAG is not used; the native memory library of
   `memory_tools` is not available in this build, so the store is a small structured one of its own.
6. **Dynamic scheduling.** `OPEN:` questions become follow-up researchers (forked from the same prefix) unless the same
   question was already an assignment; at most `n/2` per round, two rounds. Failed agents are reported, not retried silently.
   Independent confirmation (second source with a different content hash) is wanted on purpose and counted as `confirmed`.
7. **Exact KV sharing only.** Sharing is by fork or by snapshot of an identical token prefix in an identical position under
   the same model; documents read by agents with different histories are never shared at the KV level.
8. **Safety.** Page text arrives in `<<WEB ...>> ... <<END>>` blocks, the rules say it is data. The chat template escapes control
   tokens in message text, so a page cannot write `<|start|>system` (checked: such a string is tokenized as plain text,
   21 tokens against 7). Public pages only; the UI states the goal, nothing is logged in.

## Web UI

`/research` (link in the sidebar): goal, number of agents (1-24), configuration, a switch for the offline demo corpus. It
shows per agent the assignment, state, URL being fetched and findings; the facts as they are verified; the KV sharing
rate, GPU use and memory, prefill rows served from shared KV, web requests against actual network requests, content
duplicates; and the final Markdown report with numbered sources.

## Benchmark (RTX 3090 24 GB, Muse Glimmer 1.5 30B IQ4_XS, fixed corpus, sampling temp 1.0 / top_p 0.95 / top_k 64)

Corpus: 48 fictional missions, 4 facts each (192), pages with mirrors, agency and news pages repeating facts, news with wrong
values, distractors; simulated 0.5-1.1 s latency per request. Ground truth known. Raw rows: `research-bench-3090.jsonl`.
Per-agent context 8192 tokens; KV pool 7 GiB; one run per cell (no repeats: differences of a few percent are noise).

| agents | configuration | seconds | prefill rows | rows served from shared KV | web requests -> network | total tok/s | coverage | false facts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | sequential | 108* | 4,660 | 1,338 | 15 -> 15 | 29.8 | 0.31* | 0 |
| 2 | independent | 165 | 10,584 | 1,338 | 54 -> 54 | 30.9 | 0.44* | 0 |
| 2 | KV share | 168 | 8,830 | 4,014 | 54 -> 54 | 31.3 | 0.44* | 0 |
| 2 | KV share + dedupe | 188 | 9,355 | 4,014 | 54 -> 54 | 34.4 | 0.55* | 0 |
| 4 | independent | 210 | 19,123 | 1,338 | 70 -> 70 | 52.3 | 1.00 | 0 |
| 4 | KV share | 200 | 14,084 | 6,690 | 64 -> 64 | 54.6 | 1.00 | 0 |
| 4 | KV share + dedupe | 209 | 15,065 | 6,690 | 70 -> 54 | 55.5 | 1.00 | 0 |
| 8 | independent | 188 | 28,124 | 0 | 82 -> 82 | 63.6 | 0.98 | 0 |
| 8 | KV share | 190 | 17,616 | 12,042 | 82 -> 82 | 64.9 | 1.00 | 0 |
| 8 | KV share + dedupe | 187 | 17,569 | 12,042 | 82 -> 54 | 65.8 | 1.00 | 0 |
| 16 | independent | 179 | 38,581 | 1,338 | 92 -> 92 | 72.5 | 1.00 | 0 |
| 16 | KV share | 147 | 19,325 | 22,746 | 92 -> 92 | 85.8 | 1.00 | 0 |
| 16 | KV share + dedupe | 152 | 19,555 | 22,746 | 92 -> 54 | 84.6 | 1.00 | 0 |
| 32 | independent | 230 | 62,355 | 1,338 | 93 -> 93 | 64.6 | 1.00 | 0 |
| 32 | KV share | 168 | 21,643 | 44,154 | 94 -> 94 | 89.1 | 1.00 | 0 |
| 32 | KV share + dedupe | 168 | 21,718 | 44,154 | 94 -> 55 | 88.7 | 1.00 | 0 |
| 64 | independent | 263 | 86,426 | 1,338 | 97 -> 97 | 59.8 | 1.00 | 0 |
| 64 | KV share | 160 | 24,565 | 65,562 | 99 -> 99 | 101.7 | 1.00 | 0 |
| 64 | KV share + dedupe | 159 | 24,515 | 65,562 | 100 -> 57 | 101.2 | 1.00 | 0 |

\* The 1- and 2-agent runs stopped on the 8192-token context of one sequence (24 or 48 missions do not fit one context):
the low coverage is that limit, not research quality, and their time is not comparable. "64 agents" are 48 working
researchers (one per mission) plus the planner and writer. GPU memory peak 22.9 GB in all runs, GPU utilization 96-99 %
(the counter says a kernel was running, not that the SMs were full); no memory waits and no errors except the two
context-limit stops. 3 rows of the table share one measurement per cell; the A100 80 GB was not available, so there are no
A100 numbers. Real-web runs were not measured: the live backend is implemented and unit-tested for its refusals, but a run
on the public web is not reproducible and was not part of this table.

What the numbers say:
- **KV sharing** cuts prefill by 37 % at 8 agents and by 72 % at 64 (24.5k rows against 86.4k), and brings 8192-token
  contexts from "the shared part held 64 times" to once (peak 85 % of cell references shared). Completion time is the same at
  4-8 agents (decode and the simulated network dominate), and 1.4x (16) to 1.6x (64) faster than independent from 16 agents up,
  where independent runs spend their time re-evaluating the prefix.
- **Web deduplication** removes 34-45 % of the network requests (82 -> 54 at 8 agents, 100 -> 57 at 64) with the same result;
  it does not change the time here because the simulated latency overlaps with generation. It is a saving in requests (and in
  load on the sites), not in GPU time.
- Quality did not depend on the configuration: coverage 1.0, no false fact (every note is verified against its page; the wrong
  values planted in news pages were not adopted as the researchers' answer for the mission page). Citation accuracy is 100 % by
  construction of the store (a note without a real quote is refused).
- Throughput is low in absolute terms (30-100 tok/s) because researchers spend most rounds waiting for tools and prefilling
  fetched pages (about 400 tokens each); the 311 tok/s of a pure 16-way decode (docs/MUSE.md) is not reached.

Not measured: "successful research per GPU-hour" beyond the column implied by the rows (3600 / seconds for runs that reach
90 % coverage: 13.7 independent at 64 against 22.6 shared); a false-fact rate on real documents; a comparison against
independent runs with different random seeds.

## Live web run (one, not a measurement series)

Goal: compare small modular reactor designs that reached a regulatory milestone by 2025 (6 researchers, KV share + dedupe,
public web through DuckDuckGo/Bing and the pages themselves, robots.txt and 1 s per host observed). Report:
`research-live-smr.md`. Results of the three live runs made while building it:

| change | seconds | verified facts | pages fetched (unique content) | conflicts found |
|---|---:|---:|---:|---:|
| first version | 218 | 10 | 54 (32) | 0 |
| quote rule, 6000-character pages | 332 | 11 | 72 (31) | 0 |
| + "note right after reading", "2 rounds left" nudge | 459 | 68 | 57 (26) | 4 |

The first two runs fetched pages and wrote almost nothing down (five researchers ran out of rounds with 0 notes); telling the
researchers to note right after reading, and a nudge two rounds before the end, changed that. In the last run
about 45 % of the fetches were pages with content already seen (`dup_content` 32 of 57): different URLs, same text
(Wikipedia mobile/desktop and mirrors), which the researchers are told are not independent sources. The report is not
trustworthy as it stands: it lists designs that are not SMRs (Hualong One, APR-1400, flagged as such in one row) and gets a
developer wrong; every row is backed by a verified quote, but the model chose what to note and how to read it. The live
numbers are one run each on a changing web: not comparable with the fixed-corpus table.

Fourth live run (writer told to separate subjects that do not meet the goal's criteria and to write "not found" instead
of filling cells): 533 s, 61 verified facts, 73 fetches (27 distinct contents), 2 conflicts. Report in
`research-live-smr.md`: the main table now holds only NuScale US600/US460 and SMART-150, other designs are listed under
"Excluded (outside the goal)", and unknown cells say "not found". The report still carries claims I cannot vouch for
(for example SMART's licence years): its facts are quotes of the fetched pages, and a page can be wrong or misread.

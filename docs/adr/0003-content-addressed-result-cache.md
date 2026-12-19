# ADR 0003: Content-addressed result cache and versioning

**Status:** Accepted

## Context
Eval runs against real models cost money and time. Most re-runs change only one
thing (a new grader, a different gate threshold, a report) and should not re-call the
model; but a change to anything that affects outputs must never be served stale.

## Options
1. Cache keyed by run id / timestamp; user decides when to invalidate.
2. Cache keyed by item id only.
3. Content-addressed key: `sha256(dataset content hash, target config hash, item id)`,
   where the target config includes everything output-relevant (model, effort,
   max_tokens, URL, payload template, the prompt's content hash) and nothing secret.

## Decision
Option 3, plus a second cache for judge verdicts keyed by the grader's config hash,
the item and the output text. Errors are never cached. Dataset versions are the hash
of canonicalised items (sorted keys, sorted by id) so formatting changes don't create
new versions.

## Consequences
* (+) Adding a grader or re-running a report costs zero API calls.
* (+) Editing a prompt file invalidates automatically, even if the version label was
  not bumped, and the run record shows a different prompt sha.
* (+) The Message Batches path writes into the same cache, so offline batch results
  flow through the normal runner unchanged.
* (-) Targets must implement `config()` honestly; a target whose output depends on
  something outside its config (e.g. the RAG service's current index) will be cached
  across index changes. Mitigation: `--no-cache` for HTTP targets in scheduled runs, or
  include an index version in the payload/config.
* (-) Non-deterministic targets are cached as one sample; measuring variance needs
  `--no-cache` and repeated runs.

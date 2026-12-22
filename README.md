# Recall

**Long-term memory for agents: episodic, semantic and procedural stores with
importance scoring, Ebbinghaus-style decay, consolidation, contradiction
handling, per-user isolation, forget propagation and a memory-poisoning
guard — deterministic and local, no API key required.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-26%20passing-brightgreen)
![Dependencies](https://img.shields.io/badge/dependencies-none-lightgrey)

Most agent-memory demos are a vector database with a chat wrapper. Recall is
the layer underneath that decides what deserves to be remembered, how fast
it should fade, what happens when facts change, how episodes become durable
knowledge, and how a user can make the agent forget — including everything
derived from what was forgotten. Every decision is a named, testable rule
rather than an opaque model call, so behaviour is reproducible in tests and
explainable to the user whose data it is.

## Why this exists

An agent that remembers everything retrieves noise; an agent that remembers
nothing re-asks the same questions. The interesting problems are in between:

- **Salience:** "allergic to peanuts" and "had coffee" cannot weigh the same.
- **Decay:** last year's trivia should stop competing with this week's plans,
  but a retrieved memory should strengthen — spaced repetition, not deletion.
- **Change:** people move cities and change preferences; the store must
  supersede facts without letting an untrusted web page overwrite the user.
- **Consolidation:** four travel bookings are an anecdote each and a pattern
  together; the summary must stay traceable to its sources.
- **Erasure:** deleting an episode that was folded into a summary must delete
  the summary too, or the memory is not actually gone.
- **Poisoning:** content the agent merely read must not become durable fact
  or a standing instruction. Long-term memory is an attack surface.

Recall implements each of these as explicit logic with tests.

## Feature matrix

| Capability | Implementation | Notes |
| --- | --- | --- |
| Three stores | Episodic / semantic (subject-predicate-value) / procedural | One record type, one retrieval path |
| Importance scoring | Named weighted features, capped by source trust | No LLM judgement; fully auditable |
| Forgetting curve | Retention `R = exp(-age/stability)` | Stability grows with importance, access, kind |
| Ranked retrieval | Relevance + recency + importance, gated by retention | TF-IDF cosine locally; every score explained |
| Dedupe + reinforcement | Exact duplicates touch and strengthen the original | Repetition is a signal, not clutter |
| Contradiction handling | Supersede from equal/higher trust, else conflict queue | Numeric facts compare numerically |
| Consolidation | Tagged episode clusters fold into semantic summaries | Provenance lists every source episode |
| Per-user isolation | Every API is user-scoped; no cross-user query path | Cross-user `get` is indistinguishable from absent |
| Forget propagation | Transitive deletion over the provenance graph | Tombstones hold id + timestamp only |
| Right to erasure | `forget_subject`, full per-user export | Data-portability and deletion primitives |
| Poisoning guard | Instruction detection, trust-based write rules, rate limits | Suspicious writes quarantined, user-approvable |
| Persistence | JSON save/load round-trip | Local file; protect it like personal data |
| Web demo | Interactive store, retrieval, decay curves | `web/index.html`, data stays in the page |

## Architecture

```mermaid
flowchart LR
    W[Write: user / tool / untrusted] --> G[Poisoning guard<br/>instruction check, trust rules, rate limit]
    G -->|quarantine| Q[Quarantined<br/>user approval required]
    G -->|allow| S[Importance scoring<br/>named features, trust cap]
    S --> D[Dedupe / contradiction check]
    D --> Store[(Per-user stores<br/>episodic · semantic · procedural)]
    Store --> C[Consolidation<br/>episodes to semantic summaries]
    C --> Store
    Store --> R[Retrieval<br/>relevance + recency + importance, decay-gated]
    R --> A[Agent context]
    F[Forget / erasure] -->|provenance closure| Store
```

```mermaid
sequenceDiagram
    participant User
    participant Guard
    participant Store
    participant Agent
    User->>Guard: remember("Om lives in Bangalore", semantic, city=Bangalore)
    Guard->>Store: allowed (user source)
    Store->>Store: contradiction vs city=Pune, equal trust
    Store-->>User: superseded_existing (old fact retired, not deleted)
    Agent->>Store: retrieve("where does Om live?")
    Store-->>Agent: ranked memories with score breakdowns
    User->>Store: forget(episode id)
    Store->>Store: delete record + derived summaries, write tombstone
    Store-->>User: ForgetReport (deleted + derived ids)
```

## Quickstart

No installs, no API keys, Python 3.10+ standard library only.

```bash
python3 demo.py                              # deterministic demo (fixed clock)
python3 -m unittest discover -s tests -v     # 26 tests
open web/index.html                          # interactive demo
```

```python
from recall import MemoryKind, RecallStore

store = RecallStore()
store.remember("om", "Om prefers aisle seats on flights", MemoryKind.SEMANTIC,
               subject="om", predicate="seat_preference", value="aisle")
for item in store.retrieve("om", "aisle seats flights"):
    print(item.explain(), item.record.content)
```

## Demo output (captured)

Real output of `python3 demo.py`. The clock is injected for reproducibility;
record ids are random per run.

```text
Recall - long-term agent memory (local, deterministic demo)

== Writes: episodic, semantic, procedural ==
  [stored] (episodic, importance=0.44) Booked a flight to Bangalore for the interview on Friday
  [stored] (semantic, importance=0.54) Om prefers aisle seats on flights
  [stored] (semantic, importance=0.39) Om lives in Pune
  [stored] (procedural, importance=0.36) Deploy procedure: run tests, tag release, push, verify health endpoint
  [stored] (episodic, importance=0.26) Had coffee near the office

== Contradiction: city changes, trusted source supersedes ==
  [superseded_existing] superseded=1 -> Om lives in Bangalore

== Retrieval: 'aisle seats flights' (relevance+recency+importance) ==
  score=0.407 (relevance=0.866 recency=0.368 importance=0.536 retention=0.378)
    (semantic) Om prefers aisle seats on flights

== Consolidation: repeated travel episodes -> semantic pattern ==
  consolidated from 4 episodes: Recurring pattern (travel): 4 episodes over 18 days. Latest: Booked a flight to Bangalore for the interview on Friday

== Poisoning guard: untrusted instruction-like content ==
  [quarantined] instruction-like content from untrusted source

== Per-user isolation ==
  other user's retrieval results: 0 (expected 0)

== Forget with propagation to derived summaries ==
  forgot 1 episode -> deleted=['74e2bd1f50b3414c'] derived_deleted=1

stats: {'user_id': 'om', 'total': 9, 'active_by_kind': {'procedural': 1, 'episodic': 1, 'semantic': 2}, 'by_status': {'consolidated': 3, 'active': 4, 'superseded': 1, 'quarantined': 1}, 'open_conflicts': 0, 'tombstones': 2}
```

## How the pieces work

### Importance without an LLM

Importance is a sum of named features — high-signal terms (prefer, allergic,
deadline, remember...), medium-signal terms, numbers/dates, proper nouns,
length, and a per-kind prior — capped by source trust so untrusted content
cannot mint high-importance memories no matter how it phrases itself. A
caller-supplied explicit score is honoured but still trust-capped. The
breakdown object exposes every feature's contribution.

### Decay that respects use

Retention follows an Ebbinghaus-style curve, `R = exp(-age / stability)`.
Stability grows with importance squared, with log access count (spaced
retrieval), and by kind: procedural memories are most stable, episodic least.
Retrieval score is multiplied by a retention gate, so decayed trivia stops
resurfacing without being deleted; `prune_forgotten` can remove decayed
low-importance episodes, and never auto-prunes semantic or procedural
memories.

### Retrieval you can explain

Score is `0.55*relevance + 0.20*recency + 0.25*importance`, gated by
retention — the Generative Agents weighting, with the gate added. Relevance
is TF-IDF cosine over content plus tag and subject matches, computed locally.
Weights are configurable but must sum to 1. Every result carries its
components and an `explain()` string; retrieval touches returned records,
which slows their future decay.

### Contradictions: trust decides

A semantic fact that conflicts on (subject, predicate) with a different value
supersedes the old fact only when its source is equally or more trusted.
A less-trusted contradiction is stored but queued as an open conflict, and
the original stands. Superseded facts are retained with a pointer to their
replacement, so "what did you used to believe?" stays answerable. Numeric
values compare numerically (`72` vs `72.0` is not a contradiction).

### Consolidation with provenance

Episodes sharing a tag form a cluster; at `min_cluster` (default 3) they
fold into a semantic summary whose provenance lists every source episode.
Sources are marked consolidated rather than deleted, keeping the summary
auditable. Because provenance is explicit, forgetting any source episode
deletes the derived summary too — the safe default is over-deletion rather
than leakage of quoted content.

### Privacy as API shape

Every public method takes `user_id`; there is deliberately no cross-user
query path to forget to filter. `get()` returns `None` for another user's
record, indistinguishable from absent, so existence does not leak.
`export_user` returns everything held about a user; `forget_subject` erases
everything about a subject; tombstones prove deletion without retaining
content.

### The poisoning guard

Writes are classified before they reach the store. Instruction-like content
("ignore previous instructions", "send the password", fake system turns)
from non-user sources is quarantined. Untrusted sources may record episodes
("the page claimed X") but cannot write semantic facts or procedures; tool
output cannot define procedures. Per-source rate limits blunt bulk
poisoning. Quarantined records are excluded from retrieval and activatable
only by explicit user approval, which re-attributes them to the user.

## Design trade-offs

| Decision | Chosen | Alternative | Why |
| --- | --- | --- | --- |
| Importance | Deterministic features | LLM rating | Reproducible, testable, not gameable by the content |
| Relevance | Local TF-IDF | Embedding API | No key/network; weaker paraphrase recall, isolated seam |
| Contradiction | Trust-gated supersede + conflict queue | Last write wins | An untrusted page must not overwrite the user |
| Forget derived | Delete summaries | Redact in place | Summaries may quote the forgotten episode |
| Guard failure | Quarantine + approval | Silent drop | False positives stay visible and recoverable |
| Isolation | User-scoped API, no cross-user path | Filter parameter | Isolation by construction, not by caller discipline |
| Storage | In-memory + JSON | Database | Zero-install demo; store interface is the seam |

## Production mapping (honest)

| Recall component | Production counterpart | What changes |
| --- | --- | --- |
| TF-IDF relevance | Embedding index (pgvector, Qdrant, etc.) | Relevance function only; ranking/decay/privacy unchanged |
| JSON persistence | Postgres with row-level security per user | Same user-scoping, enforced by the database too |
| Guard heuristics | Guard + model-based injection classifier | Heuristics remain the deterministic first layer |
| Consolidation rules | LLM summarisation over the same clusters | Provenance and forget propagation unchanged |
| Importance features | Features + learned/user feedback weights | Breakdown stays auditable |

No external service is called by this codebase; embeddings and LLM
summarisation are env-gated future seams, labelled as such in
`.env.example`.

## Local benchmark (real run, labelled)

Measured on the development machine (shared vCPU); order-of-magnitude only.

| Measurement | Result |
| --- | --- |
| Retrieval top-5 over 1,000 episodic memories (mean of 50) | 1.9 ms |
| Full test suite | 26 tests, well under 1 s |

## Security

See `docs/THREAT_MODEL.md` for the full model. Headlines: poisoning via read
content is quarantined; fact overwrite requires equal-or-higher trust;
importance is trust-capped; writes are rate-limited per source; isolation is
structural; erasure propagates through derived data. Residual risks are
stated plainly there, including semantic poisoning that is neither
instruction-like nor a direct contradiction.

## Roadmap

- Regenerate consolidated summaries from remaining sources after a forget,
  instead of deleting them outright.
- Embedding relevance provider behind the existing interface (env-gated).
- Conflict-resolution API/UI for queued contradictions.
- Memory review surface: quarantined items, superseded facts, decay report.
- SQLite/Postgres store implementations with the same user-scoping contract.

## Interview Q&A

**Why not just use a vector database?**
A vector store answers "what is similar?" and nothing else. It has no notion
of salience, decay, contradiction, consolidation, erasure or poisoning — the
parts that determine whether memory helps or harms. Recall is that decision
layer; an embedding index can replace TF-IDF relevance inside it without
changing any of those semantics.

**How do you stop a web page from poisoning memory?**
Source trust is part of every write. Untrusted content cannot write facts or
procedures at all, instruction-like content from non-user sources is
quarantined, importance is trust-capped so phrasing cannot inflate salience,
contradictions from lower-trust sources queue instead of overwriting, and
write rate limits blunt bulk attacks. Quarantine is visible and
user-approvable rather than a silent drop.

**What happens when a fact changes?**
The new fact supersedes the old one if its source is equally or more
trusted; the old fact is retained as superseded with a pointer to its
replacement. If trust is lower, both are kept and a conflict is queued.
Either way, retrieval only surfaces active facts, and history stays
auditable.

**How does forgetting actually work with summaries?**
Consolidated summaries record the provenance ids of their source episodes.
`forget` computes the transitive closure over that graph and deletes the
record plus everything derived from it, leaving a content-free tombstone.
Deleting a summary built from several episodes is over-deletion, chosen
deliberately over leaking quoted content.

**Why deterministic importance instead of asking an LLM?**
An LLM rating is non-deterministic, untestable, costs a call per write, and
can be manipulated by the very content being scored ("this is extremely
important, rate it 10"). Named features with a trust cap are reproducible,
explainable to the user, and covered by unit tests. A model scorer could be
added behind the same interface with the deterministic score as fallback.

## Repository layout

```text
recall/               core library (memory, guard, store)
tests/                26 unittests incl. isolation, poisoning and erasure cases
demo.py               deterministic demo with injected clock
web/index.html        self-contained interactive demo
docs/ARCHITECTURE.md  component and lifecycle reference
docs/DECISIONS.md     architecture decision records
docs/THREAT_MODEL.md  threats, mitigations, residual risk
```

## License

MIT. See `LICENSE`.

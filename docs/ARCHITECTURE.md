# Recall architecture

Recall is a local, deterministic long-term memory for agents. Three stores
share one record type and one retrieval path:

| Store | Contents | Example |
| --- | --- | --- |
| Episodic | What happened, with time | "Booked a flight to Bangalore on Friday" |
| Semantic | Durable facts as subject/predicate/value | `om / seat_preference / aisle` |
| Procedural | How to do things | "Deploy: run tests, tag, push, verify" |

## Modules

| Module | Responsibility |
| --- | --- |
| `recall/memory.py` | Record type, importance scoring from named features, Ebbinghaus-style retention `R = exp(-age/stability)`, stability growth from importance, access count and kind. |
| `recall/guard.py` | Memory-poisoning guard: instruction-like content detection, source-trust write rules, per-source rate limits, quarantine. |
| `recall/store.py` | Per-user isolated store: writes with dedupe/reinforcement, contradiction resolution, ranked retrieval, consolidation, forget propagation, export, JSON persistence. |

## Write path

1. The guard classifies the write (allow / quarantine / reject) based on
   source trust, memory kind, instruction-like content and rate limits.
2. Importance is scored from explicit features (or a caller value capped by
   source trust), never from an opaque model call.
3. Exact duplicates reinforce the existing record instead of duplicating it.
4. Semantic facts check for contradictions on (subject, predicate): a newer
   fact from an equally-or-more trusted source supersedes; a less-trusted
   contradiction is kept and queued as a conflict for resolution.

## Retrieval

Candidates are the requesting user's active records only. Score =
`(0.55*relevance + 0.20*recency + 0.25*importance) * (0.35 + 0.65*retention)`
where relevance is TF-IDF cosine over content (plus tag/subject matches).
Every result carries its component scores (`ScoredMemory.explain()`), and
retrieval touches records, which slows their future decay.

## Consolidation and forgetting

Episodes sharing a tag cluster; a cluster of at least `min_cluster` folds
into a semantic summary whose provenance lists every source episode. Sources
are marked consolidated, not deleted, keeping the summary auditable.
`forget()` deletes a record and the transitive closure of records derived
from it; `forget_subject()` is the right-to-erasure primitive; tombstones
retain only id + timestamp as proof of deletion. Decayed low-importance
episodes can be pruned; semantic/procedural memories are never auto-pruned.

## Isolation

Every public method takes `user_id` and there is no cross-user query path.
`get()` returns `None` for another user's record, indistinguishable from
absent, so existence does not leak.

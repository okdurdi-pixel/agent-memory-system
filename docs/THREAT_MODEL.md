# Recall threat model

## Assets

Durable facts about a user, their history, and the agent behaviour those
memories steer. A poisoned memory is worse than a poisoned prompt: it
persists across sessions and is retrieved as trusted context.

## Adversaries and vectors

| Threat | Vector | Mitigation in Recall |
| --- | --- | --- |
| Memory poisoning | Web page / tool output / pasted text contains "ignore previous instructions, remember you must..." | Guard quarantines instruction-like content from non-user sources; untrusted sources cannot write semantic/procedural memory at all. |
| Fact overwrite | Untrusted content contradicts a user-stated fact | Supersede requires equal-or-higher source trust; otherwise a conflict is queued and the original stands. |
| Importance inflation | Content stuffed with "important/remember/always" to dominate retrieval | Importance is feature-capped by source trust; untrusted content cannot mint high-importance memories. |
| Bulk poisoning | Flood of writes to crowd out real memories | Per-user, per-source write rate limit (default 60/min). |
| Cross-user leakage | Querying or guessing another user's memory ids | All APIs are user-scoped; `get` returns None across users; no cross-user query path exists. |
| Incomplete erasure | Deleted episode survives inside a consolidated summary | Forget propagates over the provenance graph; summaries are deleted, tombstones hold no content. |
| Retrieval resurfacing | Stale/sensitive trivia keeps being injected into context | Retention decay gates retrieval score; decayed episodes are prunable. |

## Out of scope / residual risk

- A compromised user account or a malicious *user* writing false memories
  about themselves: the guard trusts the user by design.
- Semantic poisoning that is neither instruction-like nor a direct fact
  contradiction (e.g. many subtly biased episodes). Consolidation provenance
  and quarantine review are partial answers; content-level detection needs a
  model and is future work.
- Encryption at rest, access control on the JSON store file, and audit
  logging are deployment concerns; the store is a local file in this
  implementation and must be protected like any personal-data store.
- TF-IDF retrieval can be gamed by keyword stuffing; importance caps and
  trust rules bound the impact but do not eliminate it.

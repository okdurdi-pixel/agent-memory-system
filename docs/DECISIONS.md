# Architecture decision records

## ADR-001: Deterministic scoring instead of LLM-judged importance

**Status:** accepted. **Context:** many agent-memory systems ask an LLM to
rate importance 1-10; that is non-deterministic, untestable and gameable by
the content being scored. **Decision:** importance is a sum of named,
weighted features with a source-trust cap. **Consequences:** less nuanced
than a model judgement, but auditable, reproducible and unit-testable; an
LLM scorer could be added behind the same interface with the deterministic
score as fallback.

## ADR-002: TF-IDF relevance, embeddings env-gated

**Status:** accepted. **Context:** embedding APIs need keys and network,
breaking the no-install demo/test promise. **Decision:** local TF-IDF cosine
is the default relevance signal. **Consequences:** paraphrase recall is
weaker than embeddings; the retrieval interface isolates relevance so an
embedding provider can replace it without touching ranking, decay or privacy
logic.

## ADR-003: Contradictions supersede only from equal-or-higher trust

**Status:** accepted. **Context:** facts change (people move), but an
untrusted page must not overwrite what the user said. **Decision:** trust
comparison decides supersede vs conflict-queue. **Consequences:** some
genuine updates from tool sources wait for resolution; that is the safe
failure mode.

## ADR-004: Forget deletes derived summaries rather than editing them

**Status:** accepted. **Context:** a consolidated summary may quote the
forgotten episode. **Decision:** deletion propagates transitively and
summaries are deleted, not redacted in place. **Consequences:** forgetting
one episode can remove a summary built from several; leakage is treated as
worse than over-deletion. Regeneration from remaining sources is on the
roadmap.

## ADR-005: Quarantine instead of silent drop

**Status:** accepted. **Context:** guard false positives would otherwise lose
legitimate memories invisibly. **Decision:** suspicious writes are stored as
quarantined, excluded from retrieval, and activatable by explicit user
approval. **Consequences:** a review surface is needed in production; the
store exposes quarantined records for exactly that.

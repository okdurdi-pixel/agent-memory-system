"""Recall store: per-user isolated memory with ranked retrieval,
contradiction handling, consolidation and forget propagation.

Every public method takes ``user_id`` and only ever touches that user's
records. There is deliberately no cross-user query path: isolation is a
property of the API shape, not a filter callers must remember to apply.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .guard import PoisoningGuard
from .memory import (
    DAY,
    MemoryKind,
    MemoryRecord,
    MemoryStatus,
    SourceTrust,
    content_tokens,
    score_importance,
    term_frequencies,
)


@dataclass(frozen=True)
class RetrievalWeights:
    relevance: float = 0.55
    recency: float = 0.20
    importance: float = 0.25

    def __post_init__(self) -> None:
        total = self.relevance + self.recency + self.importance
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"retrieval weights must sum to 1, got {total}")


@dataclass
class ScoredMemory:
    record: MemoryRecord
    score: float
    relevance: float
    recency: float
    importance: float
    retention: float

    def explain(self) -> str:
        return (
            f"score={self.score:.3f} (relevance={self.relevance:.3f} "
            f"recency={self.recency:.3f} importance={self.importance:.3f} "
            f"retention={self.retention:.3f})"
        )


@dataclass
class WriteResult:
    record: MemoryRecord | None
    status: str  # stored | duplicate | quarantined | rejected | superseded_existing | conflict
    detail: str = ""
    superseded_ids: tuple[str, ...] = ()


@dataclass
class Conflict:
    user_id: str
    subject: str
    predicate: str
    existing_id: str
    incoming_id: str
    existing_value: str | None
    incoming_value: str | None
    detected_at: float
    resolved: bool = False


@dataclass
class ForgetReport:
    user_id: str
    deleted_ids: list[str] = field(default_factory=list)
    derived_deleted_ids: list[str] = field(default_factory=list)
    derived_updated_ids: list[str] = field(default_factory=list)

    @property
    def total_deleted(self) -> int:
        return len(self.deleted_ids) + len(self.derived_deleted_ids)


class RecallStore:
    def __init__(
        self,
        guard: PoisoningGuard | None = None,
        weights: RetrievalWeights | None = None,
    ) -> None:
        self.guard = guard or PoisoningGuard()
        self.weights = weights or RetrievalWeights()
        self._records: dict[str, MemoryRecord] = {}
        self._by_user: dict[str, set[str]] = defaultdict(set)
        self._fingerprints: dict[str, str] = {}
        self.conflicts: list[Conflict] = []
        # Tombstones keep only id + timestamp: proof of deletion, no content.
        self.tombstones: list[dict] = []

    # -- helpers -----------------------------------------------------------
    def _user_records(self, user_id: str) -> list[MemoryRecord]:
        return [self._records[i] for i in self._by_user.get(user_id, ()) if i in self._records]

    def _index(self, record: MemoryRecord) -> None:
        self._records[record.id] = record
        self._by_user[record.user_id].add(record.id)
        self._fingerprints[record.fingerprint()] = record.id

    def get(self, user_id: str, memory_id: str) -> MemoryRecord | None:
        record = self._records.get(memory_id)
        if record is None or record.user_id != user_id:
            return None  # indistinguishable from absent: no existence leak
        return record

    def list_memories(
        self, user_id: str, kind: MemoryKind | None = None,
        status: MemoryStatus | None = MemoryStatus.ACTIVE,
    ) -> list[MemoryRecord]:
        out = self._user_records(user_id)
        if kind is not None:
            out = [r for r in out if r.kind is kind]
        if status is not None:
            out = [r for r in out if r.status is status]
        return sorted(out, key=lambda r: r.created_at)

    # -- writes ------------------------------------------------------------
    def remember(
        self,
        user_id: str,
        content: str,
        kind: MemoryKind = MemoryKind.EPISODIC,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        value: str | None = None,
        tags: tuple[str, ...] = (),
        source: SourceTrust = SourceTrust.USER,
        importance: float | None = None,
        created_at: float | None = None,
        provenance: tuple[str, ...] = (),
    ) -> WriteResult:
        now = time.time() if created_at is None else created_at
        verdict = self.guard.check(user_id, kind, content, source, now=now)
        scored = score_importance(content, kind, source, explicit=importance)
        record = MemoryRecord(
            user_id=user_id, kind=kind, content=content, importance=scored.score,
            subject=subject, predicate=predicate, value=value, tags=tags,
            source=source, created_at=now, provenance=provenance,
        )
        if verdict.quarantined:
            record.status = MemoryStatus.QUARANTINED
            self._index(record)
            return WriteResult(record, "quarantined", "; ".join(verdict.reasons))
        if not verdict.allowed:
            return WriteResult(None, "rejected", "; ".join(verdict.reasons))

        existing_id = self._fingerprints.get(record.fingerprint())
        if existing_id and existing_id in self._records:
            existing = self._records[existing_id]
            if existing.status is MemoryStatus.ACTIVE:
                existing.touch(now)  # repetition strengthens the memory
                existing.importance = max(existing.importance, record.importance)
                return WriteResult(existing, "duplicate", "identical memory already stored; reinforced")

        superseded: list[str] = []
        status = "stored"
        if kind is MemoryKind.SEMANTIC and subject and predicate and value is not None:
            outcome, superseded = self._resolve_contradictions(record, now)
            status = outcome
        self._index(record)
        return WriteResult(record, status, superseded_ids=tuple(superseded))

    def _values_equal(self, a: str | None, b: str | None) -> bool:
        if a is None or b is None:
            return a == b
        if a.strip().lower() == b.strip().lower():
            return True
        try:  # numeric facts: 72 and 72.0 are the same fact
            return abs(float(a) - float(b)) < 1e-9
        except ValueError:
            return False

    def _resolve_contradictions(self, incoming: MemoryRecord, now: float) -> tuple[str, list[str]]:
        """Same subject+predicate, different value.

        A newer fact from an equally-or-more trusted source supersedes the
        old one (people move cities; preferences change). A less-trusted
        contradiction does not overwrite: both are kept and a conflict is
        queued for resolution instead of silently picking a winner.
        """
        superseded: list[str] = []
        conflicted = False
        for other in self._user_records(incoming.user_id):
            if (
                other.kind is MemoryKind.SEMANTIC
                and other.status is MemoryStatus.ACTIVE
                and other.subject == incoming.subject
                and other.predicate == incoming.predicate
                and not self._values_equal(other.value, incoming.value)
            ):
                if incoming.source.weight >= other.source.weight:
                    other.status = MemoryStatus.SUPERSEDED
                    other.superseded_by = incoming.id
                    superseded.append(other.id)
                else:
                    conflicted = True
                    self.conflicts.append(Conflict(
                        user_id=incoming.user_id, subject=incoming.subject or "",
                        predicate=incoming.predicate or "", existing_id=other.id,
                        incoming_id=incoming.id, existing_value=other.value,
                        incoming_value=incoming.value, detected_at=now,
                    ))
        if conflicted:
            return "conflict", superseded
        return ("superseded_existing" if superseded else "stored"), superseded

    def approve_quarantined(self, user_id: str, memory_id: str) -> bool:
        """Explicit user approval activates a quarantined record."""
        record = self.get(user_id, memory_id)
        if record is None or record.status is not MemoryStatus.QUARANTINED:
            return False
        record.status = MemoryStatus.ACTIVE
        record.source = SourceTrust.USER  # the user has vouched for it
        return True

    # -- retrieval ---------------------------------------------------------
    def _idf(self, records: list[MemoryRecord]) -> dict[str, float]:
        df: Counter = Counter()
        for record in records:
            df.update(set(content_tokens(record.content)))
        n = max(1, len(records))
        return {term: math.log(1 + n / (1 + count)) for term, count in df.items()}

    @staticmethod
    def _cosine(query_tf: Counter, doc_tf: Counter, idf: dict[str, float]) -> float:
        if not query_tf or not doc_tf:
            return 0.0
        dot = sum(query_tf[t] * doc_tf.get(t, 0) * idf.get(t, 0.5) ** 2 for t in query_tf)
        q_norm = math.sqrt(sum((c * idf.get(t, 0.5)) ** 2 for t, c in query_tf.items()))
        d_norm = math.sqrt(sum((c * idf.get(t, 0.5)) ** 2 for t, c in doc_tf.items()))
        return dot / (q_norm * d_norm) if q_norm and d_norm else 0.0

    def retrieve(
        self,
        user_id: str,
        query: str,
        *,
        top_k: int = 5,
        kinds: tuple[MemoryKind, ...] | None = None,
        now: float | None = None,
        min_score: float = 0.05,
        touch: bool = True,
    ) -> list[ScoredMemory]:
        """Rank by relevance + recency + importance (Generative-Agents style),
        gated by retention so long-forgotten trivia stops resurfacing."""
        now = time.time() if now is None else now
        candidates = [
            r for r in self._user_records(user_id)
            if r.status is MemoryStatus.ACTIVE and (kinds is None or r.kind in kinds)
        ]
        if not candidates or top_k <= 0:
            return []
        idf = self._idf(candidates)
        query_tf = term_frequencies(query)
        w = self.weights
        scored: list[ScoredMemory] = []
        for record in candidates:
            relevance = self._cosine(query_tf, term_frequencies(record.content), idf)
            # Tag and fact-field matches count as relevance too.
            query_terms = set(content_tokens(query))
            if query_terms & set(record.tags):
                relevance = min(1.0, relevance + 0.25)
            if record.subject and record.subject in query_terms:
                relevance = min(1.0, relevance + 0.15)
            recency = record.recency_score(now)
            retention = record.retention(now)
            score = (
                w.relevance * relevance + w.recency * recency + w.importance * record.importance
            ) * (0.35 + 0.65 * retention)
            if score >= min_score and relevance > 0:
                scored.append(ScoredMemory(record, round(score, 4), round(relevance, 4),
                                           round(recency, 4), record.importance, round(retention, 4)))
        scored.sort(key=lambda s: (-s.score, -s.record.created_at))
        result = scored[:top_k]
        if touch:
            for item in result:
                item.record.touch(now)
        return result

    # -- consolidation -----------------------------------------------------
    def consolidate(self, user_id: str, *, min_cluster: int = 3, now: float | None = None) -> list[MemoryRecord]:
        """Fold repeated episodic memories into semantic summaries.

        Episodes sharing a tag (or a dominant content term) form a cluster;
        a cluster of >= ``min_cluster`` produces one semantic summary whose
        provenance lists every source episode. Sources are marked
        CONSOLIDATED, not deleted, so the summary stays auditable -- and so
        forget-propagation can find it later.
        """
        now = time.time() if now is None else now
        episodes = [
            r for r in self._user_records(user_id)
            if r.kind is MemoryKind.EPISODIC and r.status is MemoryStatus.ACTIVE
        ]
        clusters: dict[str, list[MemoryRecord]] = defaultdict(list)
        for ep in episodes:
            key = ep.tags[0] if ep.tags else self._dominant_term(ep.content)
            if key:
                clusters[key].append(ep)
        created: list[MemoryRecord] = []
        for key, members in sorted(clusters.items()):
            if len(members) < min_cluster:
                continue
            members.sort(key=lambda r: r.created_at)
            span_days = max(0.0, (members[-1].created_at - members[0].created_at) / DAY)
            summary_text = (
                f"Recurring pattern ({key}): {len(members)} episodes over "
                f"{span_days:.0f} days. Latest: {members[-1].content}"
            )
            importance = min(1.0, max(m.importance for m in members) + 0.05 * len(members))
            result = self.remember(
                user_id, summary_text, MemoryKind.SEMANTIC,
                subject=user_id, predicate=f"pattern:{key}", value=f"{len(members)} episodes",
                tags=(key, "consolidated"), source=SourceTrust.SYSTEM,
                importance=importance, created_at=now,
                provenance=tuple(m.id for m in members),
            )
            if result.record is not None and result.status in ("stored", "superseded_existing"):
                for member in members:
                    member.status = MemoryStatus.CONSOLIDATED
                created.append(result.record)
        return created

    @staticmethod
    def _dominant_term(content: str) -> str | None:
        counts = Counter(content_tokens(content))
        return counts.most_common(1)[0][0] if counts else None

    def prune_forgotten(self, user_id: str, *, now: float | None = None,
                        retention_floor: float = 0.02) -> list[str]:
        """Delete active episodic memories whose retention has decayed below
        the floor. Semantic/procedural memories are never auto-pruned."""
        now = time.time() if now is None else now
        pruned = []
        for record in list(self._user_records(user_id)):
            if (
                record.kind is MemoryKind.EPISODIC
                and record.status is MemoryStatus.ACTIVE
                and record.retention(now) < retention_floor
                and record.importance < 0.8
            ):
                self._delete_record(record, now)
                pruned.append(record.id)
        return pruned

    # -- forgetting / privacy ----------------------------------------------
    def _delete_record(self, record: MemoryRecord, now: float) -> None:
        self._records.pop(record.id, None)
        self._by_user[record.user_id].discard(record.id)
        self._fingerprints.pop(record.fingerprint(), None)
        self.tombstones.append({"id": record.id, "user_id": record.user_id, "deleted_at": now})

    def forget(self, user_id: str, memory_id: str, *, now: float | None = None) -> ForgetReport:
        """Delete a memory and propagate to everything derived from it.

        A consolidated summary whose provenance includes the forgotten
        memory is deleted if that was its only source; if other sources
        remain, the provenance link is removed and the summary is flagged
        for regeneration (its text may quote the forgotten episode, so in
        this implementation it is deleted too when it quotes the latest
        episode -- the safe default is deletion over leakage).
        """
        now = time.time() if now is None else now
        report = ForgetReport(user_id=user_id)
        target = self.get(user_id, memory_id)
        if target is None:
            return report
        # Transitive closure over provenance.
        doomed = {memory_id}
        frontier = [memory_id]
        while frontier:
            current = frontier.pop()
            for record in self._user_records(user_id):
                if current in record.provenance and record.id not in doomed:
                    doomed.add(record.id)
                    frontier.append(record.id)
        for record_id in sorted(doomed):
            record = self._records.get(record_id)
            if record is None:
                continue
            self._delete_record(record, now)
            if record_id == memory_id:
                report.deleted_ids.append(record_id)
            else:
                report.derived_deleted_ids.append(record_id)
        return report

    def forget_subject(self, user_id: str, subject: str, *, now: float | None = None) -> ForgetReport:
        """Erase every memory about a subject (right-to-erasure primitive)."""
        now = time.time() if now is None else now
        combined = ForgetReport(user_id=user_id)
        targets = [
            r.id for r in self._user_records(user_id)
            if (r.subject and r.subject == subject.strip().lower())
            or subject.strip().lower() in r.content.lower()
        ]
        for memory_id in targets:
            part = self.forget(user_id, memory_id, now=now)
            combined.deleted_ids.extend(part.deleted_ids)
            combined.derived_deleted_ids.extend(part.derived_deleted_ids)
        return combined

    def export_user(self, user_id: str) -> list[dict]:
        """Full export of one user's memories (data-portability primitive)."""
        return [r.to_dict() for r in self.list_memories(user_id, status=None)]

    def stats(self, user_id: str, *, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        records = self._user_records(user_id)
        by_kind = Counter(r.kind.value for r in records if r.status is MemoryStatus.ACTIVE)
        by_status = Counter(r.status.value for r in records)
        return {
            "user_id": user_id,
            "total": len(records),
            "active_by_kind": dict(by_kind),
            "by_status": dict(by_status),
            "open_conflicts": sum(1 for c in self.conflicts if c.user_id == user_id and not c.resolved),
            "tombstones": sum(1 for t in self.tombstones if t["user_id"] == user_id),
        }

    # -- persistence ---------------------------------------------------------
    def save(self, path: str | Path) -> None:
        data = {
            "records": [r.to_dict() for r in self._records.values()],
            "tombstones": self.tombstones,
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RecallStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        for item in data.get("records", []):
            store._index(MemoryRecord.from_dict(item))
        store.tombstones = data.get("tombstones", [])
        return store

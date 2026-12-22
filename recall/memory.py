"""Memory records, importance scoring and forgetting curves.

Recall separates three stores, following the cognitive-science distinction
agent frameworks keep rediscovering:

* episodic   -- what happened ("On Tuesday Om booked a flight to Bangalore")
* semantic   -- durable facts ("Om prefers aisle seats"), subject/predicate/value
* procedural -- how to do things ("To deploy: run tests, tag, push")

Importance is a transparent feature score, not an LLM judgement, so it is
deterministic and unit-testable. Retention follows an Ebbinghaus-style curve
R = exp(-age / stability); stability grows with importance and with spaced
retrieval, which is why accessed memories decay more slowly.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum

DAY = 86400.0
_TOKEN = re.compile(r"[a-z0-9']+")


class MemoryKind(Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


class MemoryStatus(Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    CONSOLIDATED = "consolidated"  # episodic source folded into a summary
    QUARANTINED = "quarantined"  # held by the poisoning guard
    DELETED = "deleted"


class SourceTrust(Enum):
    USER = "user"  # stated by the user directly
    SYSTEM = "system"  # produced by the agent's own verified actions
    TOOL = "tool"  # tool output
    UNTRUSTED = "untrusted"  # web pages, third-party content, pasted text

    @property
    def weight(self) -> float:
        return {"user": 1.0, "system": 0.9, "tool": 0.6, "untrusted": 0.3}[self.value]


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


STOPWORDS = frozenset(
    "the a an and or of to in is are was were for on with at by from as it this that i you he she we they my your".split()
)


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2]


@dataclass
class MemoryRecord:
    user_id: str
    kind: MemoryKind
    content: str
    importance: float = 0.5
    subject: str | None = None  # semantic facts: who/what the fact is about
    predicate: str | None = None  # semantic facts: the attribute
    value: str | None = None  # semantic facts: the attribute's value
    tags: tuple[str, ...] = ()
    source: SourceTrust = SourceTrust.USER
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float | None = None
    access_count: int = 0
    status: MemoryStatus = MemoryStatus.ACTIVE
    provenance: tuple[str, ...] = ()  # ids this record was derived from
    superseded_by: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    def __post_init__(self) -> None:
        if not self.user_id:
            raise ValueError("user_id is required: memories are never unowned")
        if not self.content.strip():
            raise ValueError("content must not be empty")
        self.importance = min(1.0, max(0.0, self.importance))
        self.tags = tuple(t.lower() for t in self.tags)
        if self.kind is MemoryKind.SEMANTIC and self.subject and self.predicate:
            self.subject = self.subject.strip().lower()
            self.predicate = self.predicate.strip().lower()

    # -- decay -------------------------------------------------------------
    @property
    def stability_days(self) -> float:
        """Forgetting-curve time constant. Important, frequently and recently
        retrieved memories are stable; trivia fades in days."""
        base = 2.0 + 60.0 * self.importance**2
        spacing = 1.0 + 0.6 * math.log1p(self.access_count)
        kind_factor = {
            MemoryKind.EPISODIC: 0.7,
            MemoryKind.SEMANTIC: 1.6,
            MemoryKind.PROCEDURAL: 2.2,
        }[self.kind]
        return base * spacing * kind_factor

    def retention(self, now: float) -> float:
        """Ebbinghaus-style retention in [0, 1] at time ``now`` (epoch s)."""
        anchor = max(self.created_at, self.last_accessed_at or self.created_at)
        age_days = max(0.0, (now - anchor) / DAY)
        return math.exp(-age_days / self.stability_days)

    def recency_score(self, now: float) -> float:
        age_days = max(0.0, (now - self.created_at) / DAY)
        return math.exp(-age_days / 30.0)

    def touch(self, now: float) -> None:
        self.access_count += 1
        self.last_accessed_at = now

    def fingerprint(self) -> str:
        return hashlib.blake2b(
            f"{self.user_id}|{self.kind.value}|{self.content.strip().lower()}".encode(),
            digest_size=10,
        ).hexdigest()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "kind": self.kind.value,
            "content": self.content,
            "importance": self.importance,
            "subject": self.subject,
            "predicate": self.predicate,
            "value": self.value,
            "tags": list(self.tags),
            "source": self.source.value,
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "access_count": self.access_count,
            "status": self.status.value,
            "provenance": list(self.provenance),
            "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryRecord":
        return cls(
            id=data["id"],
            user_id=data["user_id"],
            kind=MemoryKind(data["kind"]),
            content=data["content"],
            importance=data["importance"],
            subject=data.get("subject"),
            predicate=data.get("predicate"),
            value=data.get("value"),
            tags=tuple(data.get("tags", ())),
            source=SourceTrust(data.get("source", "user")),
            created_at=data["created_at"],
            last_accessed_at=data.get("last_accessed_at"),
            access_count=data.get("access_count", 0),
            status=MemoryStatus(data.get("status", "active")),
            provenance=tuple(data.get("provenance", ())),
            superseded_by=data.get("superseded_by"),
        )


# ---------------------------------------------------------------------------
# Importance scoring: explicit, auditable features
# ---------------------------------------------------------------------------
_HIGH_SIGNAL = (
    "remember", "important", "always", "never", "prefer", "allergic", "allergy",
    "deadline", "password", "address", "phone", "birthday", "anniversary",
    "do not", "don't", "must", "urgent", "emergency", "medical", "salary",
)
_MEDIUM_SIGNAL = (
    "like", "love", "hate", "usually", "every", "weekly", "daily", "project",
    "meeting", "flight", "hotel", "booked", "bought", "started", "finished",
)


@dataclass(frozen=True)
class ImportanceBreakdown:
    score: float
    features: dict[str, float]


def score_importance(
    content: str,
    kind: MemoryKind = MemoryKind.EPISODIC,
    source: SourceTrust = SourceTrust.USER,
    explicit: float | None = None,
) -> ImportanceBreakdown:
    """Score in [0, 1] from named features. ``explicit`` (caller/user-set)
    short-circuits the heuristic but is still capped by source trust."""
    if explicit is not None:
        capped = min(explicit, 0.4 + 0.6 * source.weight)
        return ImportanceBreakdown(round(min(1.0, max(0.0, capped)), 4), {"explicit": explicit})
    text = content.lower()
    features: dict[str, float] = {"base": 0.25}
    hits_high = sum(1 for w in _HIGH_SIGNAL if w in text)
    hits_med = sum(1 for w in _MEDIUM_SIGNAL if w in text)
    features["high_signal_terms"] = min(0.35, 0.12 * hits_high)
    features["medium_signal_terms"] = min(0.15, 0.05 * hits_med)
    features["has_number_or_date"] = 0.08 if re.search(r"\d", content) else 0.0
    proper = len(re.findall(r"(?<!^)(?<!\. )[A-Z][a-z]+", content))
    features["proper_nouns"] = min(0.10, 0.03 * proper)
    features["length"] = min(0.07, len(content) / 2000.0)
    features["kind_prior"] = {
        MemoryKind.EPISODIC: 0.0,
        MemoryKind.SEMANTIC: 0.10,
        MemoryKind.PROCEDURAL: 0.08,
    }[kind]
    raw = sum(features.values())
    # Untrusted sources cannot mint high-importance memories on their own.
    capped = min(raw, 0.35 + 0.65 * source.weight)
    features["source_trust_cap"] = round(capped - raw, 4)
    return ImportanceBreakdown(round(min(1.0, max(0.0, capped)), 4), features)


def term_frequencies(text: str) -> Counter:
    return Counter(content_tokens(text))

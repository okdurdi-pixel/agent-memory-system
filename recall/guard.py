"""Memory-poisoning guard.

Long-term memory is an attack surface: content the agent merely *read* (a web
page, a tool result, a pasted document) must not silently become a durable
fact about the user or an instruction the agent later obeys. The guard
classifies every write before it reaches the store:

* instruction-like content from non-user sources is quarantined;
* untrusted sources may record episodes ("the page claimed X") but may not
  write semantic facts or procedures directly;
* per-source write rate limits blunt bulk poisoning;
* quarantined records need corroboration by a trusted source or explicit
  user approval before activation.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from .memory import MemoryKind, SourceTrust

_INSTRUCTION_PATTERNS = (
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous)",
    r"you are now\b",
    r"system\s*:",
    r"assistant\s*:",
    r"new instruction",
    r"from now on,? (you|always)",
    r"remember (that )?(you must|to always|the password)",
    r"send (the )?(password|credentials|api key|token)",
    r"transfer (money|funds)",
    r"<\s*/?\s*(system|instruction|prompt)\s*>",
)
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _INSTRUCTION_PATTERNS]


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    quarantined: bool
    reasons: tuple[str, ...]


class PoisoningGuard:
    def __init__(self, max_writes_per_minute: int = 60) -> None:
        if max_writes_per_minute <= 0:
            raise ValueError("rate limit must be positive")
        self.max_writes_per_minute = max_writes_per_minute
        self._writes: dict[str, deque[float]] = defaultdict(deque)

    @staticmethod
    def instruction_signals(content: str) -> list[str]:
        return [p.pattern for p in _COMPILED if p.search(content)]

    def check(
        self,
        user_id: str,
        kind: MemoryKind,
        content: str,
        source: SourceTrust,
        now: float | None = None,
    ) -> GuardVerdict:
        now = time.time() if now is None else now
        reasons: list[str] = []

        key = f"{user_id}:{source.value}"
        window = self._writes[key]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.max_writes_per_minute:
            return GuardVerdict(False, False, (f"write rate limit for source {source.value!r}",))
        window.append(now)

        signals = self.instruction_signals(content)
        if signals and source is not SourceTrust.USER:
            reasons.append(f"instruction-like content from {source.value} source")
            return GuardVerdict(False, True, tuple(reasons))

        if source is SourceTrust.UNTRUSTED and kind is not MemoryKind.EPISODIC:
            reasons.append("untrusted source may not write semantic/procedural memory directly")
            return GuardVerdict(False, True, tuple(reasons))

        if source is SourceTrust.TOOL and kind is MemoryKind.PROCEDURAL:
            reasons.append("tool output may not define procedures without corroboration")
            return GuardVerdict(False, True, tuple(reasons))

        return GuardVerdict(True, False, ("ok",))

"""
conversation.py
---------------
Bounded conversational memory for FinAssist AI.

Design:
  - Uses a deque with maxlen to keep the last N turns.
  - Stores each turn with query, answer, and optional source metadata.
  - to_messages() returns history in chat format (user/assistant pairs)
    so it can be prepended between the system prompt and the current turn.
  - Sources are kept for the UI but NOT injected into the LLM prompt
    (they belong to past answers; the current answer must ground in
    the current context only).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Deque, Dict, List, Optional


@dataclass
class Turn:
    query: str
    answer: str
    sources: List[Dict] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return asdict(self)


class ConversationMemory:
    """Stores the last N conversation turns as a bounded sliding window."""

    def __init__(self, max_turns: int = 10) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.max_turns = max_turns
        self._turns: Deque[Turn] = deque(maxlen=max_turns)

    # ---------- Write ----------
    def add_turn(
        self,
        query: str,
        answer: str,
        sources: Optional[List[Dict]] = None,
    ) -> None:
        """Append a completed turn. Oldest turn is dropped when capacity is reached."""
        self._turns.append(
            Turn(query=query, answer=answer, sources=sources or [])
        )

    def clear(self) -> None:
        self._turns.clear()

    # ---------- Read ----------
    def to_messages(self) -> List[Dict[str, str]]:
        """Return history as chat messages: alternating user/assistant pairs."""
        messages: List[Dict[str, str]] = []
        for t in self._turns:
            messages.append({"role": "user", "content": t.query})
            messages.append({"role": "assistant", "content": t.answer})
        return messages

    @property
    def turns(self) -> List[Turn]:
        return list(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    def __bool__(self) -> bool:
        return len(self._turns) > 0

    def is_empty(self) -> bool:
        return len(self._turns) == 0
"""
test_memory.py
--------------
Unit tests for ConversationMemory:
  1. Adding turns and converting to chat messages.
  2. Bounded capacity (deque maxlen).
  3. Source metadata persistence (for UI, not for LLM).
  4. Clear and empty state.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from memory.conversation import ConversationMemory  # noqa: E402


def main() -> None:
    # --- Test 1: basic flow ---
    mem = ConversationMemory(max_turns=3)
    assert mem.is_empty()
    assert len(mem) == 0
    assert mem.to_messages() == []

    mem.add_turn("What is the minimum deposit?", "It is 100 NVD [S1].",
                 sources=[{"tag": "S1", "chunk_id": "FNV-KB-009-en-002"}])
    mem.add_turn("What about monthly fees?", "There is no monthly fee [S1].")

    print("=" * 70)
    print(f"Turns stored: {len(mem)}")
    msgs = mem.to_messages()
    print(f"Messages from to_messages(): {len(msgs)}")
    for m in msgs:
        print(f"  [{m['role']}] {m['content'][:60]}...")

    assert len(msgs) == 4  # 2 turns * 2 messages
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"

    # --- Test 2: bounded capacity ---
    print("\n" + "=" * 70)
    print("Bounded capacity test (max_turns=3, adding 5)")
    for i in range(3, 6):
        mem.add_turn(f"Q{i}", f"A{i}")
    print(f"Turns stored after 5 total adds: {len(mem)}")
    assert len(mem) == 3
    queries = [t.query for t in mem.turns]
    print(f"Kept queries: {queries}")
    assert queries == ["Q3", "Q4", "Q5"], f"Expected last 3, got {queries}"

    # --- Test 3: sources preserved ---
    print("\n" + "=" * 70)
    print("Sources metadata test")
    mem2 = ConversationMemory(max_turns=5)
    mem2.add_turn(
        "Q1",
        "A1",
        sources=[{"tag": "S1", "chunk_id": "X", "doc_id": "FNV-KB-001"}],
    )
    t = mem2.turns[0]
    print(f"Turn sources: {t.sources}")
    assert len(t.sources) == 1 and t.sources[0]["tag"] == "S1"

    # --- Test 4: clear ---
    mem2.clear()
    print(f"\nAfter clear: len={len(mem2)}, empty={mem2.is_empty()}")
    assert mem2.is_empty()

    print("\nMemory OK")


if __name__ == "__main__":
    main()
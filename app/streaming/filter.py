"""Streaming filter for hiding internal chain-of-thought XML tokens while emitting semantic status."""

from typing import Any, List, Tuple


class ReasoningTokenFilter:
    """State machine that intercepts and suppresses <think>...</think> reasoning tokens

    while emitting high-level semantic reasoning progress events to the client.
    """

    THINK_START_TAG = "<think>"
    THINK_END_TAG = "</think>"

    def __init__(self) -> None:
        self._in_thinking: bool = False
        self._buffer: str = ""
        self._thinking_tokens_count: int = 0
        self._reasoning_status_emitted: bool = False
        self._intermediate_status_emitted: bool = False

    def process_chunk(self, chunk: str) -> List[Tuple[str, str]]:
        """Process an incremental token chunk.

        Returns a list of tuples:
        - ("status", "<friendly progress message>")
        - ("content", "<clean text delta for user>")
        """
        if not chunk:
            return []

        events: List[Tuple[str, str]] = []
        text = self._buffer + chunk
        self._buffer = ""

        idx = 0
        while idx < len(text):
            if not self._in_thinking:
                # Outside of think block: look for "<think>"
                pos = text.find("<", idx)
                if pos == -1:
                    # No potential tag start, emit rest of text
                    events.append(("content", text[idx:]))
                    idx = len(text)
                else:
                    # Emit text up to the '<'
                    if pos > idx:
                        events.append(("content", text[idx:pos]))
                        idx = pos

                    # Check if text from pos has enough chars to match or discard "<think>"
                    remaining = text[pos:]
                    if self.THINK_START_TAG.startswith(remaining):
                        # Partial match at the end of the chunk; buffer and wait for next chunk
                        self._buffer = remaining
                        break
                    elif remaining.startswith(self.THINK_START_TAG):
                        # Full match of <think>
                        self._in_thinking = True
                        idx = pos + len(self.THINK_START_TAG)
                        if not self._reasoning_status_emitted:
                            events.append(
                                ("status", "Analyzing question and formulating plan...")
                            )
                            self._reasoning_status_emitted = True
                    else:
                        # '<' was a regular character (e.g. "x < 5" or "<div>")
                        events.append(("content", text[pos : pos + 1]))
                        idx = pos + 1

            else:
                # Inside think block: look for "</think>"
                self._thinking_tokens_count += 1
                pos = text.find("</", idx)

                if pos == -1:
                    # Suppress entire remaining text inside think block
                    idx = len(text)
                    if (
                        self._thinking_tokens_count > 25
                        and not self._intermediate_status_emitted
                    ):
                        events.append(
                            ("status", "Evaluating candidate hypotheses and evidence...")
                        )
                        self._intermediate_status_emitted = True
                else:
                    remaining = text[pos:]
                    if self.THINK_END_TAG.startswith(remaining):
                        # Partial match at end of chunk; buffer
                        self._buffer = remaining
                        break
                    elif remaining.startswith(self.THINK_END_TAG):
                        # Full match of </think>
                        self._in_thinking = False
                        idx = pos + len(self.THINK_END_TAG)
                        events.append(
                            ("status", "Synthesizing final verified response...")
                        )
                    else:
                        # Just some other tag or chars inside think; skip
                        idx = pos + 2

        return events

    def flush(self) -> List[Tuple[str, str]]:
        """Flush any pending buffered tokens at the end of the stream."""
        events: List[Tuple[str, str]] = []
        if self._buffer and not self._in_thinking:
            events.append(("content", self._buffer))
        self._buffer = ""
        return events


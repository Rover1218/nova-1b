"""A stand-in for the teacher model: fixed, valid answers for each kind of request."""
from __future__ import annotations

from collections.abc import Sequence

from llmdata.distill.generate import Completion
from llmdata.distill.templates import ANSWER_SYSTEM
from tests.distill.helpers import implement_output


class FakeTeacher:
    """Answers each kind of teacher request with a fixed, valid output and records batch sizes."""

    def __init__(self, code_output: str | None = None, truncated: bool = False) -> None:
        self.code_output = code_output or implement_output()
        self.truncated = truncated
        self.batches: list[int] = []
        self.max_tokens: list[int | None] = []

    def __call__(self, conversations: Sequence[Sequence[dict]], max_tokens: int | None = None) -> list[Completion]:
        self.batches.append(len(conversations))
        self.max_tokens.append(max_tokens)
        outputs = []
        for conversation in conversations:
            request = conversation[-1]["content"]
            if conversation[0]["content"] == ANSWER_SYSTEM:
                outputs.append("Gravity is the force that pulls masses toward each other.")
            elif "follow-up question" in request:
                outputs.append("Can you give an example?")
            elif request.startswith("Write one question"):
                outputs.append('"What is gravity?"')
            else:
                outputs.append(self.code_output)
        return [Completion(text, self.truncated) for text in outputs]

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class InterviewPhase(str, Enum):
    SETUP = "setup"
    QUESTION_READY = "question_ready"
    AI_SPEAKING = "ai_speaking"
    CANDIDATE_TURN = "candidate_turn"
    CANDIDATE_SPEAKING = "candidate_speaking"
    THINKING = "thinking"
    SCORING = "scoring"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class InterviewEvent:
    type: str
    phase: str
    payload: Dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class InterviewOrchestrator:
    session_id: str
    phase: InterviewPhase = InterviewPhase.SETUP
    turn_index: int = 0
    last_question: str = ""
    last_candidate_answer: str = ""
    error: Optional[str] = None
    events: List[InterviewEvent] = field(default_factory=list)

    def record(
        self,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
        phase: Optional[InterviewPhase] = None,
    ) -> InterviewEvent:
        if phase is not None:
            self.phase = phase
        event = InterviewEvent(
            type=event_type,
            phase=self.phase.value,
            payload=payload or {},
        )
        self.events.append(event)
        self.events = self.events[-80:]
        return event

    def question_ready(self, question: str) -> None:
        self.last_question = question
        self.turn_index += 1
        self.error = None
        self.record(
            "question.ready",
            {"question": question, "turn_index": self.turn_index},
            InterviewPhase.QUESTION_READY,
        )

    def ai_speaking(self) -> None:
        self.record("tts.started", {"turn_index": self.turn_index}, InterviewPhase.AI_SPEAKING)

    def candidate_turn(self) -> None:
        self.record("tts.ended", {"turn_index": self.turn_index}, InterviewPhase.CANDIDATE_TURN)

    def candidate_speaking(self) -> None:
        self.record("candidate.speaking", {"turn_index": self.turn_index}, InterviewPhase.CANDIDATE_SPEAKING)

    def thinking(self, answer: str) -> None:
        self.last_candidate_answer = answer
        self.record(
            "candidate.answer.received",
            {"answer_preview": answer[:220], "turn_index": self.turn_index},
            InterviewPhase.THINKING,
        )

    def scoring(self) -> None:
        self.record("score.started", {"turn_index": self.turn_index}, InterviewPhase.SCORING)

    def complete(self) -> None:
        self.record("score.ready", {"turn_index": self.turn_index}, InterviewPhase.COMPLETE)

    def fail(self, message: str) -> None:
        self.error = message
        self.record("error", {"message": message}, InterviewPhase.ERROR)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "phase": self.phase.value,
            "turn_index": self.turn_index,
            "last_question": self.last_question,
            "last_candidate_answer": self.last_candidate_answer,
            "error": self.error,
            "events": [event.__dict__ for event in self.events[-30:]],
        }

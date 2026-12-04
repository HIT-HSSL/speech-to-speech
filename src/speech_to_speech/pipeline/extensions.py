"""Generic lifecycle observation and speech injection at the pipeline boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Queue
from typing import Protocol
from uuid import uuid4

from speech_to_speech.pipeline.events import AssistantOutputEvent
from speech_to_speech.pipeline.messages import AssistantTextPart, TTSInput


@dataclass(frozen=True)
class GroundedUtterance:
    """Text that an extension may safely project into an active response."""

    text: str
    response_key: str
    turn_id: str | None = None
    turn_revision: int | None = None
    cancel_generation: int | None = None


@dataclass(frozen=True)
class AudibleRevision:
    value: int
    owner: str


class AudibleRevisionScope:
    """Tracks speech revisions independently from effectful generation cancellation."""

    def __init__(self) -> None:
        self.owner = uuid4().hex
        self._next_revision = 1
        self._stale_revisions: set[int] = set()

    def allocate(self) -> AudibleRevision:
        revision = AudibleRevision(self._next_revision, self.owner)
        self._next_revision += 1
        return revision

    def supersede(self, revision: AudibleRevision) -> None:
        if revision.owner == self.owner:
            self._stale_revisions.add(revision.value)

    def is_stale(self, revision: int | None) -> bool:
        return revision is not None and revision in self._stale_revisions


@dataclass(frozen=True)
class TurnAdmitted:
    session_id: str
    response_key: str
    turn_id: str | None
    turn_revision: int | None


@dataclass(frozen=True)
class FunctionStarted:
    session_id: str
    response_key: str | None
    call_id: str
    name: str


@dataclass(frozen=True)
class FunctionFinished:
    session_id: str
    call_id: str


@dataclass(frozen=True)
class FinalTextStarted:
    session_id: str
    response_key: str | None
    text: str


@dataclass(frozen=True)
class TurnFinished:
    session_id: str
    response_key: str | None
    status: str
    input_tokens: int = 0
    output_tokens: int = 0
    input_audio_duration_s: float = 0.0
    output_audio_duration_s: float = 0.0
    latencies: dict[str, float] = field(default_factory=dict)
    context: str | None = None


class RealtimeLifecycleObserver(Protocol):
    """Optional read-only observation of accepted realtime lifecycle events."""

    def turn_admitted(self, event: TurnAdmitted) -> None: ...

    def function_started(self, event: FunctionStarted) -> None: ...

    def function_finished(self, event: FunctionFinished) -> None: ...

    def final_text_started(self, event: FinalTextStarted) -> None: ...

    def turn_finished(self, event: TurnFinished) -> None: ...


class SpeechInjectionPort:
    """Insert grounded speech through the normal ordered assistant/TTS queue."""

    def __init__(
        self,
        queue: Queue,
        revisions: AudibleRevisionScope | None = None,
        generation: Callable[[], int | None] | None = None,
    ) -> None:
        self._queue = queue
        self.revisions = revisions or AudibleRevisionScope()
        self._generation = generation or (lambda: None)
        self.cancel_generation: int | None = None

    def enqueue(self, utterance: GroundedUtterance) -> AudibleRevision:
        revision = self.revisions.allocate()
        cancel_generation = utterance.cancel_generation
        if cancel_generation is None:
            cancel_generation = self._generation()
        self.cancel_generation = cancel_generation
        common = {
            "turn_id": utterance.turn_id,
            "turn_revision": utterance.turn_revision,
            "cancel_generation": cancel_generation,
            "response_key": utterance.response_key,
            "audible_revision": revision.value,
        }
        self._queue.put(
            AssistantOutputEvent(
                parts=[AssistantTextPart(text=utterance.text)],
                **common,
            )
        )
        self._queue.put(TTSInput(text=utterance.text, **common))
        return revision

    def supersede(self, revision: AudibleRevision) -> None:
        self.revisions.supersede(revision)

    def is_stale(self, revision: int | None) -> bool:
        return self.revisions.is_stale(revision)

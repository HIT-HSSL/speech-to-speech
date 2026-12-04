from __future__ import annotations

from queue import Queue
from threading import Event
from types import SimpleNamespace

from openai.types.realtime import ConversationItemCreateEvent, ResponseCreateEvent
from openai.types.realtime.realtime_conversation_item_function_call_output import (
    RealtimeConversationItemFunctionCallOutput,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall

from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.api.openai_realtime.websocket_router import _revision_is_discardable, _should_discard_audio
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.events import (
    AssistantOutputEvent,
    AssistantResponseDoneEvent,
    AssistantToolCallReadyEvent,
    TokenUsageEvent,
)
from speech_to_speech.pipeline.extensions import (
    AudibleRevisionScope,
    GroundedUtterance,
    SpeechInjectionPort,
)
from speech_to_speech.pipeline.messages import AssistantToolCallPart, AudioOutput, TTSInput


def utterance(text: str = "One moment.") -> GroundedUtterance:
    return GroundedUtterance(
        text=text,
        response_key="response-1",
        turn_id="turn-1",
        turn_revision=2,
        cancel_generation=3,
    )


def test_injected_speech_uses_the_ordered_assistant_and_tts_path() -> None:
    queue = Queue()
    port = SpeechInjectionPort(queue)

    revision = port.enqueue(utterance())

    assistant = queue.get_nowait()
    tts = queue.get_nowait()
    assert isinstance(assistant, AssistantOutputEvent)
    assert assistant.text == "One moment."
    assert isinstance(tts, TTSInput)
    assert tts.text == "One moment."
    assert assistant.response_key == tts.response_key == "response-1"
    assert assistant.cancel_generation == tts.cancel_generation == 3
    assert assistant.audible_revision == tts.audible_revision == revision.value


def test_injected_speech_inherits_the_pipeline_cancel_generation() -> None:
    queue = Queue()
    port = SpeechInjectionPort(queue, generation=lambda: 7)

    port.enqueue(
        GroundedUtterance(
            text="One moment.",
            response_key="response-1",
        )
    )

    assistant = queue.get_nowait()
    tts = queue.get_nowait()
    assert assistant.cancel_generation == tts.cancel_generation == 7


def test_superseding_one_revision_does_not_cancel_effectful_generation() -> None:
    queue = Queue()
    port = SpeechInjectionPort(queue)
    acknowledgement = port.enqueue(utterance())

    port.supersede(acknowledgement)
    final = port.enqueue(utterance("The door is locked."))

    assert port.is_stale(acknowledgement.value) is True
    assert port.is_stale(final.value) is False
    assert final.value > acknowledgement.value
    assert port.cancel_generation == 3


def test_supersede_is_idempotent_and_scoped_to_its_port() -> None:
    first = SpeechInjectionPort(Queue())
    second = SpeechInjectionPort(Queue())
    revision = first.enqueue(utterance())

    first.supersede(revision)
    first.supersede(revision)

    assert first.is_stale(revision.value) is True
    assert second.is_stale(revision.value) is False


def test_superseded_audio_is_dropped_without_staling_the_cancel_generation() -> None:
    scope = AudibleRevisionScope()
    port = SpeechInjectionPort(Queue(), scope)
    revision = port.enqueue(utterance())
    port.supersede(revision)
    cancel_scope = CancelScope()
    unit = SimpleNamespace(audible_revisions=scope, cancel_scope=cancel_scope)

    output = AudioOutput(audio=b"pcm", cancel_generation=cancel_scope.generation, audible_revision=revision.value)

    assert _should_discard_audio(unit, output) is True
    assert _revision_is_discardable(
        unit,
        AssistantOutputEvent(text="old", audible_revision=revision.value),
    ) is True
    assert cancel_scope.is_stale(cancel_scope.generation) is False


class RecordingObserver:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def turn_admitted(self, event: object) -> None:
        self.events.append(("turn_admitted", event))

    def function_started(self, event: object) -> None:
        self.events.append(("function_started", event))

    def function_finished(self, event: object) -> None:
        self.events.append(("function_finished", event))

    def final_text_started(self, event: object) -> None:
        self.events.append(("final_text_started", event))

    def turn_finished(self, event: object) -> None:
        self.events.append(("turn_finished", event))


def test_lifecycle_observer_sees_only_the_accepted_realtime_lifecycle() -> None:
    observer = RecordingObserver()
    queue = Queue()
    service = RealtimeService(text_prompt_queue=queue, should_listen=Event(), lifecycle_observer=observer)
    session_id = service.register()

    created = service.handle_response_create(session_id, ResponseCreateEvent(type="response.create"))
    request = queue.get_nowait()
    assert created is not None and created.type == "response.created"
    service.response.mark_response_created_sent(session_id, request.response_key)
    service.dispatch_pipeline_event(
        session_id,
        AssistantOutputEvent(text="Working on it.", response_key=request.response_key),
    )
    service.dispatch_pipeline_event(
        session_id,
        AssistantOutputEvent(text=" Still working.", response_key=request.response_key),
    )
    tool = ResponseFunctionToolCall(
        type="function_call",
        id="fc_1",
        call_id="call_1",
        name="lookup",
        arguments="{}",
    )
    service.dispatch_pipeline_event(
        session_id,
        AssistantToolCallReadyEvent(
            part=AssistantToolCallPart(tool=tool),
            output_sequence=0,
            response_key=request.response_key,
        ),
    )
    service.dispatch_pipeline_event(
        session_id,
        AssistantResponseDoneEvent(response_key=request.response_key),
    )
    service.handle_conversation_item_create(
        session_id,
        ConversationItemCreateEvent(
            type="conversation.item.create",
            item=RealtimeConversationItemFunctionCallOutput(
                type="function_call_output", call_id="call_1", output="ok"
            ),
        ),
    )

    assert [name for name, _event in observer.events] == [
        "turn_admitted",
        "final_text_started",
        "function_started",
        "turn_finished",
        "function_finished",
    ]


def test_turn_finished_carries_content_free_usage_and_latency_snapshot() -> None:
    observer = RecordingObserver()
    queue = Queue()
    service = RealtimeService(text_prompt_queue=queue, should_listen=Event(), lifecycle_observer=observer)
    session_id = service.register()
    service.handle_response_create(session_id, ResponseCreateEvent(type="response.create"))
    request = queue.get_nowait()
    service.response.mark_response_created_sent(session_id, request.response_key)
    service.dispatch_pipeline_event(
        session_id,
        TokenUsageEvent(
            response_key=request.response_key,
            input_tokens=12,
            output_tokens=5,
        ),
    )
    state = service._state(session_id)
    state.response_usage.audio_duration_s = 1.25
    service.begin_audio_output(session_id, request.response_key, samples=40_000)
    tracker = service.turn_latency_store.get_or_create_response(request.response_key)
    tracker.record_stt(0.1)
    tracker.record_llm(0.4)
    tracker.record_tts_ttfa(0.08)
    tracker.record_e2e(0.65)

    service.dispatch_pipeline_event(
        session_id,
        AssistantResponseDoneEvent(response_key=request.response_key),
    )

    terminal = [event for name, event in observer.events if name == "turn_finished"][-1]
    assert terminal.input_tokens == 12
    assert terminal.output_tokens == 5
    assert terminal.input_audio_duration_s == 1.25
    assert terminal.output_audio_duration_s == 2.5
    assert terminal.latencies == {
        "stt_s": 0.1,
        "llm_s": 0.4,
        "tts_first_audio_s": 0.08,
        "e2e_s": 0.65,
    }


def test_caller_supplied_trace_id_becomes_the_internal_session_correlation() -> None:
    service = RealtimeService()

    session_id = service.register("corr-8f14e45f", "project-42")

    assert session_id == "corr-8f14e45f"
    assert service._state(session_id).lifecycle_context == "project-42"
    service.unregister(session_id)

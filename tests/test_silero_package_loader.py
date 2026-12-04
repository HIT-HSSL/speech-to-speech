from queue import Queue
from threading import Event
from types import ModuleType

import pytest
import torch

from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.VAD.vad_handler import VADHandler
from tests.test_vad_iterator import _FakeVADModel


def test_installed_silero_package_avoids_runtime_torch_hub_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeVADModel([])
    package = ModuleType("silero_vad")
    package.load_silero_vad = lambda: model  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "silero_vad", package)
    monkeypatch.setattr(
        torch.hub,
        "load",
        lambda *_args, **_kwargs: pytest.fail("torch hub must not be used"),
    )

    handler = VADHandler(
        Event(),
        Queue(),
        Queue(),
        setup_kwargs={
            "should_listen": Event(),
            "speculative_turns": SpeculativeTurnTracker(),
            "smart_turn": False,
        },
    )

    assert handler.model is model

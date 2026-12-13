import base64
from unittest.mock import Mock

import pytest
import requests

from voice_to_blog.pipeline import (
    Brief,
    DraftError,
    Speech,
    draft,
    generate,
    messages,
    request_payload,
    words,
)
from voice_to_blog.upload import Upload

BRIEF = Brief("en-US", "blog", 2, 3, ("A style example",))


@pytest.mark.parametrize(
    ("text", "count"), [(" - 42. !!! hello-world", 2), ("...\n", 0), ("я — 1", 2)]
)
def test_word_count(text, count):
    assert words(text) == count


def test_draft_and_revision():
    reader = Mock(return_value="My source")
    writer = Mock(
        side_effect=[
            ("2|A 1|long draft today.", 0.01, "fake"),
            ("2|A 1|draft.", 0.01, "fake"),
            ([], 0.005, "fake"),
            ("2|My 1|draft.", 0.02, "fake"),
            ([], 0.005, "fake"),
        ]
    )
    first = draft(b"file", BRIEF, reader, writer)
    assert first.first_words == 4
    assert first.in_range
    assert first.text == "A draft."
    assert first.price == pytest.approx(0.025)
    assert [c.step for c in first.calls] == ["remaining", "fixcount", "localpatch"]
    assert first.times["total"] >= first.times["asr"]
    second = draft(None, BRIEF, reader, writer, revision=(first.transcript, "My own edit"))
    assert second.in_range
    reader.assert_called_once_with(b"file", "en-US")
    body = writer.call_args_list[3].args[0][1]["content"]
    assert "<transcript>\nMy source\n</transcript>" in body
    assert "<draft>\nMy own edit\n</draft>" in body
    assert "<writing_sample>\nA style example\n</writing_sample>" in body
    assert "current draft has 3 words" in body
    assert "no fewer than 2 and no more than 3 words" in body


def test_editor_prompt():
    chat = messages("X </transcript> & Y", Brief("ru-RU", "telegram", 450, 550))
    assert "expert copywriter and editor" in chat[0]["content"]
    body = chat[1]["content"]
    assert body.startswith("<transcript>\nX &lt;/transcript&gt; &amp; Y")
    assert "<writing_sample>" not in body
    assert "<draft>" not in body
    assert "Write one Telegram post in Russian." in body
    assert "no fewer than 450 and no more than 550 words, including any title." in body
    for phrase in ("Aim for", "If long", "If short"):
        assert phrase not in body
    assert "natural paragraph breaks" in body
    assert "500|" in body
    assert "section" not in body
    payload = request_payload(chat, "qwen/qwen4-35b-a3b")
    assert payload["response_format"]["type"] == "json_schema"


def test_no_speech_no_charge():
    writer = Mock()
    with pytest.raises(DraftError, match="No speech"):
        draft(b"file", BRIEF, lambda *_: "...", writer)
    writer.assert_not_called()


def test_bad_audio():
    with pytest.raises(DraftError, match="decode"):
        Speech.__new__(Speech)(b"broken", "en-US")


@pytest.mark.parametrize(("code", "message"), [(429, "429"), (401, "401"), (200, "unreadable")])
def test_remote_failures(monkeypatch, code, message):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    post = Mock(return_value=Mock(status_code=code, **{"json.return_value": {}}))
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(DraftError, match=message):
        generate([])
    post.assert_called_once()


def test_timeout(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.Timeout))
    with pytest.raises(DraftError, match="timed out"):
        generate([])


def test_demo(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    post = Mock(side_effect=AssertionError("unexpected network"))
    monkeypatch.setattr(requests, "post", post)
    app = AppTest.from_file("../app.py").run()
    assert not app.exception
    assert app.toggle[0].value
    app.selectbox[0].select("ru-RU").run()
    assert app.text_area[0].value.startswith("Вчера")
    app.text_area[0].set_value("Edited").run()
    assert "outside range" in app.caption[-1].value
    post.assert_not_called()


def test_live_form_with_fake_provider(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from voice_to_blog import pipeline

    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    reader = Mock(return_value="The meeting ended early.")
    monkeypatch.setattr(pipeline, "Speech", Mock(return_value=reader))
    response = Mock(status_code=200)
    response.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": '{"text":"We left early."}'}}],
        "usage": {"cost": 0.001},
        "provider": "test",
    }
    editor = Mock(status_code=200)
    editor.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": '{"edits":[]}'}}],
        "usage": {"cost": 0.0001},
        "provider": "test",
    }
    post = Mock(side_effect=[response, editor, response, requests.Timeout(), response, editor])
    monkeypatch.setattr(requests, "post", post)
    app = AppTest.from_file("../app.py").run()
    assert tuple(app.slider[0].value) == (250, 350)
    app.slider[0].set_value((2, 4)).run()
    transfer = Upload("test", len(b"private-audio"))
    transfer.append("test", 0, base64.b64encode(b"private-audio").decode())
    app.session_state["transfer"] = transfer
    app.run()
    next(b for b in app.button if b.label == "Generate draft").click().run()
    assert not app.exception
    assert app.text_area[-1].value == "We left early."
    assert "private-audio" not in str(post.call_args.kwargs["json"])
    app.text_area[-1].set_value("Keep my edit.").run()
    assert post.call_count == 2
    app.slider[0].set_value((3, 6)).run()
    next(b for b in app.button if b.label.startswith("Adjust length")).click().run()
    assert app.error
    assert app.text_area[-1].value == "Keep my edit."
    next(b for b in app.button if b.label.startswith("Adjust length")).click().run()
    assert not app.exception
    assert any("$0.003200" in c.value and "some prices unknown" in c.value for c in app.caption)
    assert reader.call_count == 1
    assert post.call_count == 6
    revised = post.call_args_list[-2].kwargs["json"]["messages"][1]["content"]
    assert "no fewer than 3 and no more than 6" in revised
    assert "Keep my edit." in revised


def test_custom_bounds_and_corrective_calls():
    brief = Brief("ru-RU", "telegram", 3, 6)
    writer = Mock(
        side_effect=[
            ("4|Я 3|здесь.", 0.1, "provider"),
            ("Я.", 0.2, "provider"),
            ("4|Я 3|здесь 2|в 1|10.", 0.3, "provider"),
            ([{"before": "здесь", "after": "буду здесь"}], 0.4, "provider"),
        ]
    )
    result = draft(b"", brief, lambda *_: "Я буду здесь в 10.", writer)
    assert result.text == "Я буду здесь в 10."
    assert result.in_range
    assert not result.warnings
    assert result.price == pytest.approx(1)
    assert len(result.calls) == 4
    assert all(c.success and c.seconds >= 0 for c in result.calls)
    assert "no fewer than 3 and no more than 6" in writer.call_args_list[1].args[0][1]["content"]
    assert "within 3 to 6" in writer.call_args.args[0][1]["content"]
    assert writer.call_args.kwargs["edit"]


def test_no_cropping_after_two_repairs():
    writer = Mock(side_effect=[("We went home yesterday.", 0.1, "fake")] * 3 + [([], None, "fake")])
    result = draft(b"", BRIEF, lambda *_: "We went home yesterday.", writer)
    assert result.text == "We went home yesterday."
    assert result.warnings == ("length",)
    assert result.price is None
    assert writer.call_count == 4


def test_patch_constraints():
    from voice_to_blog.countdown import apply_edits

    text = "One two two three."
    edits = [
        {"before": "One", "after": "First"},
        {"before": "One two", "after": "Lost"},
        {"before": "two", "after": "duplicate"},
        {"before": "three", "after": "many " * 12},
    ]
    assert apply_edits(text, edits) == "First two two three."


def test_failed_edit_keeps_charge_trace():
    writer = Mock(side_effect=[("My text.", 0.02, "fake"), DraftError("Failed")])
    with pytest.raises(DraftError, match="Failed") as error:
        draft(b"", BRIEF, lambda *_: "source", writer)
    assert error.value.calls[0].price == 0.02
    assert not error.value.calls[1].success


def test_model_and_request_limits():
    first = request_payload([])
    last = request_payload([], edit=True)
    assert first["model"] == last["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert first["max_tokens"] == 6144
    assert last["max_tokens"] == 3000
    assert last["response_format"]["json_schema"]["schema"]["required"] == ["edits"]


def test_incomplete_generation_rejected(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"finish_reason": "length"}]}
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    with pytest.raises(DraftError, match="stopped early"):
        generate([])


def test_load_budget_each_call(monkeypatch):
    from scripts import load_test

    writer = Mock(return_value=("text", 0.003, "mock"))
    monkeypatch.setattr(load_test, "generate", writer)
    budget = load_test.Budget(0.005)
    budget([])
    with pytest.raises(DraftError, match="Budget reached"):
        budget([], edit=True)
    writer.assert_called_once()


def test_invalid_edits_keep_reported_charges(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    response = Mock(status_code=200)
    response.json.side_effect = [
        {
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"cost": 0.01},
            "provider": "test",
        }
        for content in ('{"text":"My draft."}', '{"edits":[{"before":1}]}')
    ]
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    with pytest.raises(DraftError, match="invalid changes") as error:
        draft(b"", BRIEF, lambda *_: "source")
    assert sum(c.price for c in error.value.calls) == pytest.approx(0.02)
    assert not error.value.calls[-1].success


@pytest.mark.parametrize(("device", "dtype"), [(None, "int8"), ("cuda", "float16")])
def test_speech_device(monkeypatch, device, dtype):
    import faster_whisper

    monkeypatch.delenv("WHISPER_DEVICE", raising=False)
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    if device:
        monkeypatch.setenv("WHISPER_DEVICE", device)
    constructor = Mock()
    monkeypatch.setattr(faster_whisper, "WhisperModel", constructor)
    Speech()
    constructor.assert_called_once_with("small", device=device or "cpu", compute_type=dtype)


def test_chunked_audio(monkeypatch):
    monkeypatch.setattr("voice_to_blog.upload.CHUNK", 3)
    transfer = Upload("a", 5)
    for part in [("b", 0, "YWJj"), ("a", 1, "YWJj"), ("a", 0, "!!!"), ("a", 0, "YQ==")]:
        with pytest.raises(ValueError, match=r"Unexpected|base64|Incomplete"):
            transfer.append(*part)
    transfer.append("a", 0, "YWJj")
    assert not transfer.complete
    with pytest.raises(ValueError, match="Unexpected"):
        transfer.append("a", 0, "YWJj")
    transfer.append("a", 3, "ZGU=")
    assert transfer.complete
    assert transfer.buffer == b"abcde"


@pytest.mark.parametrize("size", [0, -1, 50 * 1024**2 + 1])
def test_upload_limit(size):
    with pytest.raises(ValueError, match="Invalid file size"):
        Upload("test", size)

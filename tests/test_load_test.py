"""Offline checks of load metrics and controlled provider failures."""

from unittest.mock import Mock

import pytest
import requests

from scripts import load_test
from voice_to_blog.pipeline import Brief, generate

BRIEF = Brief("en-US", "blog", 2, 4)


def speech(audio, language, *, timings):
    timings["queue"] = 0.02
    return "Private transcript."


def test_local_only(monkeypatch, capsys):
    monkeypatch.setattr(load_test, "monitor", lambda *_: None)
    monkeypatch.setattr(requests, "post", Mock(side_effect=AssertionError))
    report = load_test.run_level([(b"clip", BRIEF)] * 12, 4, speech, None)
    assert report["calls"] == 0
    assert report["failures"] == 0
    assert report["p95_s"] == report["maximum_s"]
    assert report["median_queue_s"] == 0.02
    assert "Private transcript" not in capsys.readouterr().err
    requests.post.assert_not_called()


@pytest.mark.parametrize("fault", [requests.Timeout(), Mock(status_code=429)])
def test_partial_failure(monkeypatch, fault):
    monkeypatch.setattr(load_test, "monitor", lambda *_: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    response = Mock(status_code=200)
    response.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": '{"text":"My draft."}'}}],
        "usage": {"cost": 0.001},
    }
    edit = Mock(status_code=200)
    edit.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": '{"edits":[]}'}}],
        "usage": {"cost": 0.0002},
    }
    monkeypatch.setattr(requests, "post", Mock(side_effect=[response, fault, response, edit]))
    report = load_test.run_level([(b"audio", BRIEF)] * 2, 1, speech, generate)
    assert report["attempts"] == 2
    assert report["failures"] == 1
    assert report["calls"] == 4
    assert report["unknown_prices"] == 1
    assert report["reported_usd"] == pytest.approx(0.0022)
    assert report["mean_usd"] == pytest.approx(0.0012)
    assert report["per_min"] == pytest.approx(60 / report["wall_s"])
    assert "failure" in report["rows"][0]
    assert "failure" not in report["rows"][1]
    assert "Private transcript" not in str(report)

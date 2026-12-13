"""Single-user inference shared by the UI, evaluation and load tests."""

import json
import math
import os
import re
from dataclasses import dataclass
from threading import Lock
from time import perf_counter

import requests

from . import countdown
from .countdown import words

MODEL = "deepseek/deepseek-v4.1-flash-1017"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MAX_AUDIO = 50 * 1024**2
SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


class DraftError(Exception):
    """Safe message for the author. Never include provider payloads or secrets."""

    def __init__(self, message, *, price=None, provider="OpenRouter", calls=()):
        super().__init__(message)
        self.calls = calls
        self.price = price
        self.provider = provider


@dataclass(frozen=True)
class Call:
    step: str
    seconds: float
    price: float | None
    provider: str
    success: bool


@dataclass(frozen=True)
class Brief:
    language: str
    format: str
    low: int
    high: int
    examples: tuple[str, ...] = ()

    def __post_init__(self):
        if self.language not in {"en-US", "en-GB", "ru-RU"} or self.format not in {
            "blog",
            "telegram",
        }:
            raise DraftError("Select a supported language and format.")
        if not 1 <= self.low <= self.high <= 550:
            raise DraftError("Choose a valid word range up to 550 words.")
        if sum(map(len, self.examples)) > 18000:
            raise DraftError("Shorten the examples to 18,000 characters in total.")


@dataclass(frozen=True)
class Draft:
    text: str
    transcript: str
    brief: Brief
    price: float | None
    provider: str
    times: dict[str, float]
    calls: tuple[Call, ...]
    first_words: int
    warnings: tuple[str, ...]

    @property
    def in_range(self):
        return self.brief.low <= words(self.text) <= self.brief.high


class Speech:
    """Keep one Whisper model resident and allow a single GPU inference at a time."""

    def __init__(self, device=None):
        from faster_whisper import WhisperModel

        self.lock = Lock()
        path = os.getenv("WHISPER_MODEL", "small")
        # A visible GPU does not imply that CUDA runtime libraries are installed.
        self.device = device or os.getenv("WHISPER_DEVICE", "cpu")
        if self.device not in {"cpu", "cuda"}:
            raise DraftError("Set WHISPER_DEVICE to cpu or cuda.")
        cuda = self.device == "cuda"
        self.model = WhisperModel(
            path, device=self.device, compute_type="float16" if cuda else "int8"
        )

    def __call__(self, audio, language, *, timings=None):
        import io

        from faster_whisper.audio import decode_audio

        if not audio or len(audio) > MAX_AUDIO:
            raise DraftError("Choose a nonempty recording of at most 50 MiB.")
        try:
            samples = decode_audio(io.BytesIO(audio), sampling_rate=16000)
        except Exception as exc:
            raise DraftError("Cannot decode the recording. Try a WAV or MP3 file.") from exc
        if not 16000 <= len(samples) <= 16000 * 60 * 15:
            raise DraftError("Use an audio note between 1 second and 15 minutes.")
        waiting = perf_counter()
        with self.lock:
            if timings is not None:
                timings["queue"] = perf_counter() - waiting
            segments, _ = self.model.transcribe(
                samples,
                language=language[:2],
                beam_size=5,
                temperature=0,
                vad_filter=False,
                condition_on_previous_text=True,
            )
            return "".join(s.text for s in segments).strip()


def job_for(source, brief, previous=None):
    languages = {"en-US": "American English", "en-GB": "British English", "ru-RU": "Russian"}
    return countdown.Job(
        source,
        languages[brief.language],
        "blog post" if brief.format == "blog" else "Telegram post",
        brief.low,
        brief.high,
        brief.examples,
        previous,
    )


def chat_messages(pair):
    system, user = pair
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def messages(source, brief, previous=None):
    return chat_messages(countdown.prompt(job_for(source, brief, previous)))


def request_payload(chat, model=MODEL, *, edit=False):
    caps = {
        "deepseek/deepseek-v3.2": (0.29, 0.43),
        "deepseek/deepseek-v4.1-flash-1017": (0.15, 0.61),
        "qwen/qwen4-35b-a3b": (0.04, 0.30),
    }
    if model not in caps:
        raise DraftError("Missing price limits for this model.")
    prompt, completion = caps[model]
    return {
        "model": model,
        "messages": chat,
        "temperature": 0.3,
        "seed": 1729,
        "top_p": 1,
        "max_tokens": 3000 if edit else 6144,
        "reasoning": {"enabled": False},
        "provider": {
            "require_parameters": True,
            "sort": "price",
            "max_price": {"prompt": prompt, "completion": completion},
        },
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "draft",
                "strict": True,
                "schema": countdown.PATCH if edit else SCHEMA,
            },
        },
    }


def generate(chat, model=MODEL, *, edit=False):
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise DraftError("Configure OPENROUTER_API_KEY in .env to use live generation.")
    payload = request_payload(chat, model, edit=edit)
    price = None
    provider = "OpenRouter"
    try:
        response = requests.post(
            ENDPOINT,
            json=payload,
            headers={"Authorization": "Bearer " + key},
            timeout=(5, 60),
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise DraftError(f"OpenRouter returned HTTP {response.status_code}. Check access.")
        result = response.json()
        if not isinstance(result, dict):
            raise DraftError("OpenRouter returned an unreadable draft.")
        usage = result.get("usage")
        cost = usage.get("cost") if isinstance(usage, dict) else None
        if isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0:
            price = cost
        if isinstance(result.get("provider"), str) and result["provider"]:
            provider = result["provider"]
        answer = result["choices"][0]
        if answer["finish_reason"] != "stop":
            raise DraftError("Generation stopped early. No complete draft was returned.")
        data = json.loads(answer["message"]["content"])
        if edit:
            value = data["edits"]
            if not isinstance(value, list) or not all(
                isinstance(item, dict)
                and all(isinstance(item.get(k), str) for k in ("before", "after"))
                for item in value
            ):
                raise DraftError("The editor returned invalid changes.")
        else:
            value = data["text"]
            if not isinstance(value, str) or not value.strip():
                raise DraftError("The provider returned an empty draft.")
        return value, price, provider
    except DraftError as exc:
        exc.price = price
        exc.provider = provider
        raise
    except requests.Timeout as exc:
        raise DraftError("OpenRouter timed out. The request may have been billed.") from exc
    except requests.RequestException as exc:
        raise DraftError("Could not reach OpenRouter. Check the connection.") from exc
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise DraftError(
            "OpenRouter returned an unreadable draft.", price=price, provider=provider
        ) from exc


def draft(audio, brief, transcribe, writer=generate, *, revision=None):
    start = perf_counter()
    if revision is None:
        source = transcribe(audio, brief.language)
        previous = None
    else:
        source, previous = revision
        if not words(previous):
            raise DraftError("Add text before adjusting length.")
    if not words(source):
        raise DraftError("No speech detected. Try a clearer recording.")
    decoded = perf_counter()
    job = job_for(source, brief, previous)
    initial = countdown.prompt(job)
    ready = perf_counter()
    calls = []

    def call(step, pair):
        before = perf_counter()
        try:
            value, price, provider = writer(chat_messages(pair), edit=step == "localpatch")
        except DraftError as exc:
            calls.append(Call(step, perf_counter() - before, exc.price, exc.provider, False))
            exc.calls = tuple(calls)
            raise
        calls.append(Call(step, perf_counter() - before, price, provider, True))
        return value

    steps = countdown.generate_steps(job, call, initial)
    text = steps[-1]
    if len(text.splitlines()) > words(text) / 2:
        text = " ".join(text.split())
    edits = call("localpatch", countdown.edit_prompt(job, text))
    text = re.sub(r"[ \t]+", " ", countdown.apply_edits(text, edits))
    if not words(text):
        raise DraftError("The provider returned an empty draft.", calls=tuple(calls))
    end = perf_counter()
    price = None if any(c.price is None for c in calls) else sum(c.price for c in calls)
    return Draft(
        text,
        source,
        brief,
        price,
        ", ".join(dict.fromkeys(c.provider for c in calls)),
        {
            "asr": decoded - start,
            "prompt": ready - decoded,
            "generation": end - ready,
            "total": end - start,
        },
        tuple(calls),
        words(steps[0]),
        tuple(countdown.issues(text, job)),
    )

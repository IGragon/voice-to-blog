# ruff: noqa: RUF001

"""Run with uv run streamlit run app.py."""

import base64
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import streamlit as st
from dotenv import load_dotenv

from voice_to_blog.pipeline import MAX_AUDIO, MODEL, Brief, DraftError, Speech, draft, words
from voice_to_blog.upload import CHUNK, Upload

st.set_page_config(page_title="Voice-to-Blog", page_icon="🎙️", layout="wide")
load_dotenv(Path(__file__).with_name(".env"))
state = st.session_state


@st.cache_resource(show_spinner=False)
def speech():
    return Speech()


def run(audio, brief, revision=None):
    start = perf_counter()
    status = st.empty()
    status.caption("Adjusting your draft…" if revision else "Transcribing and writing…")
    try:
        if not os.getenv("OPENROUTER_API_KEY"):
            raise DraftError("Add OPENROUTER_API_KEY to .env and restart the app.")
        result = draft(audio, brief, None if revision else speech(), revision=revision)
    except DraftError as exc:
        if exc.calls:
            state.setdefault("calls", []).extend(exc.calls)
        st.error(str(exc))
        return
    except Exception:
        st.error("Local processing failed. Check Whisper and the audio file. Try CPU mode.")
        return
    finally:
        status.empty()
    state.elapsed = perf_counter() - start
    state.setdefault("calls", []).extend(result.calls)
    state.result = result
    state.editor = result.text


def sample(locale):
    if locale == "ru-RU":
        return (
            "Вчера я впервые выключил уведомления на время прогулки. Через пять минут "
            "рука сама потянулась к телефону. За эти пять минут мне никто не написал.\n\n"
            "Пока не знаю, буду ли делать так каждый день. Но следующую прогулку начну так же."
        )
    return (
        "I switched off notifications for a walk yesterday. Five minutes later I caught "
        "myself reaching for the phone. Nobody had sent me a thing.\n\n"
        "I’m not sure I’ll do this every day. I do know how I’ll start my next walk."
    )


uploader = st.components.v2.component(
    "audio_upload",
    html="""<input type="file" aria-label="Upload audio" accept=".wav,.mp3,.m4a,.webm,.flac">
            <span role="status"></span>""",
    css="input { font: inherit; max-width: 100% } span { display: block }",
    js=Path(__file__).with_name("voice_to_blog").joinpath("upload.js").read_text(),
)


def upload_audio():
    transfer = state.get("transfer")
    event = uploader(
        key=f"upload_{state.get('upload_version', 0)}",
        data={
            "limit": MAX_AUDIO,
            "chunk": CHUNK,
            "transfer_id": transfer.transfer_id if transfer else None,
            "offset": len(transfer.buffer) if transfer else 0,
        },
        on_part_change=lambda: None,
    )
    if event.part is not None:
        try:
            if transfer is None:
                state.transfer = Upload(**event.part)
            else:
                transfer.append(**event.part)
        except (ValueError, TypeError):
            state.pop("transfer", None)
            state.upload_version = state.get("upload_version", 0) + 1
            state.upload_error = True
        st.rerun()
    if state.pop("upload_error", False):
        st.error("Incomplete upload. Select the file again.")
    if transfer:
        st.caption(f"Received {len(transfer.buffer):,} of {transfer.size:,} bytes")
        if st.button("Remove file"):
            del state.transfer
            state.upload_version = state.get("upload_version", 0) + 1
            st.rerun()
        if transfer.complete:
            return transfer.buffer
    return None


recorder = st.components.v2.component(
    "voice_recorder",
    html="""<button type="button">Record</button> <span role="status"></span>
            <audio hidden controls></audio><a hidden>Save recording</a>""",
    css="""button { font: inherit; color: inherit; background: transparent; cursor: pointer;
                    border: 1px solid currentColor; border-radius: 8px; padding: .4rem .9rem }
           audio { width: 100% } a { color: inherit }""",
    js=Path(__file__).with_name("voice_to_blog").joinpath("recorder.js").read_text(),
)

# Use the existing Streamlit connection for draft data. Export needs no HTTP fetch.
export_markdown = st.components.v2.component(
    "markdown_export",
    html='<button type="button">Download Markdown</button>',
    css="""button { font: inherit; color: inherit; background: transparent; cursor: pointer;
                    border: 1px solid currentColor; border-radius: 8px; padding: .4rem .9rem }
           button:disabled { opacity: .5; cursor: default }""",
    js="""
    export default function ({parentElement, data}) {
        const button = parentElement.querySelector("button");
        // A click can arrive before Streamlit commits the last edit on blur.
        const current = () => document.querySelector(".st-key-draft_area textarea")?.value ?? data;
        const update = () => { button.disabled = !current().trim(); };
        update();
        document.addEventListener("input", update);
        button.onclick = () => {
            const link = document.createElement("a");
            const file = new Blob([current()], {type: "text/markdown;charset=utf-8"});
            link.href = URL.createObjectURL(file);
            link.download = "draft.md";
            link.click();
            setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        };
        return () => document.removeEventListener("input", update);
    }
    """,
)

st.title("Voice-to-Blog")
st.caption("Turn a voice note into a blog or Telegram post.")
demo = st.toggle("Offline demo", value=not bool(os.getenv("OPENROUTER_API_KEY")))
if demo:
    st.info("Sample text only. No audio, model downloads or external requests.")
else:
    st.caption(f"Whisper small · local transcription  /  {MODEL} via OpenRouter")
left, right = st.columns([4, 6], gap="large")
with left:
    st.subheader("Voice note")
    if not demo:
        # Keep both components mounted while the author switches tabs.
        upload, record = st.tabs(["Upload", "Record"], on_change="rerun", key="voice_input")
        with upload:
            st.caption("WAV, MP3, M4A, WebM or FLAC · up to 50 MiB and 15 minutes")
            uploaded = upload_audio()
        with record:
            capture = recorder(
                key=f"mic_{state.get('mic_version', 0)}", on_clip_change=lambda: None
            )
            if capture.clip:
                state.voice_clip = base64.b64decode(capture.clip, validate=True)
            if state.get("voice_clip"):
                st.caption(f"Recording received · {len(state.voice_clip) / 1024:.1f} KiB")
                if st.button("Discard recording"):
                    del state.voice_clip
                    state.mic_version = state.get("mic_version", 0) + 1
                    st.rerun()
        recording = state.get("voice_clip") if record.open else uploaded
    language = st.selectbox(
        "Language",
        ["en-US", "en-GB", "ru-RU"],
        format_func={"en-US": "English (US)", "en-GB": "English (UK)", "ru-RU": "Русский"}.get,
    )
    channel = st.radio("Post format", ["blog", "telegram"], horizontal=True, format_func=str.title)
    low, high = st.slider(
        "Word range", 1, 550, (30, 70) if demo else (250, 350), key=f"range_{demo}"
    )
    if not demo:
        refs = st.text_area(
            "Writing samples (optional)",
            height=145,
            max_chars=18000,
            placeholder="Paste similar posts. Separate them with --- on its own line.",
        )
        st.caption(
            "OpenRouter and its model provider receive the transcript, selected settings "
            "and examples. A revision also sends your edited draft. "
            "Audio goes to the app server for transcription. "
            "Each generation or revision uses 2 to 4 paid calls, including automatic edits."
        )
        if st.button("Generate draft", type="primary", disabled=not recording):
            examples = tuple(s.strip() for s in refs.split("\n---\n") if s.strip())
            run(
                bytes(recording),
                Brief(language, channel, low, high, examples),
            )
    else:
        st.caption("Change the range to try the word counter. Sample text is fixed.")
with right:
    if not demo and state.get("calls"):
        calls = state.calls
        known = sum(c.price for c in calls if c.price is not None)
        note = " · some prices unknown" if any(c.price is None for c in calls) else ""
        st.caption(f"Session · {len(calls)} calls · reported cost ${known:.6f}{note}")
        with st.expander("Call history"):
            for i, c in enumerate(calls, 1):
                amount = "unknown" if c.price is None else f"${c.price:.6f}"
                status = "OK" if c.success else "failed"
                label = {
                    "remaining": "Draft",
                    "fixcount": "Correction",
                    "fixagain": "Second correction",
                    "localpatch": "Copyedit",
                }[c.step]
                st.text(f"{i}. {label} · {c.provider} · {status} · {c.seconds:.2f} s · {amount}")
    st.subheader("Draft")
    if demo:
        with st.container(key="draft_area"):
            st.text_area(
                "Edit sample", value=sample(language), key="sample_" + language, height=310
            )
        text = state["sample_" + language]
    elif "result" in state:
        result = state.result
        brief = result.brief
        st.caption(
            f"{brief.language} · {brief.format} · {result.provider} · "
            f"{len(result.calls)} calls · {state.elapsed:.1f} s · "
            f"{result.first_words} words before automatic edits"
        )
        if result.warnings:
            st.warning("Review required · " + ", ".join(result.warnings))
        st.caption("Check the facts and the ending before export.")
        if st.button(
            "Adjust length · paid",
            disabled=not state.get("editor", result.text).strip(),
            help="Use the selected word range with the original language, format and samples.",
        ):
            run(None, replace(brief, low=low, high=high), (result.transcript, state.editor))
            if state.result is not result:
                st.rerun()
        if "editor" not in state:
            state.editor = result.text
        with st.container(key="draft_area"):
            text = st.text_area("Edit your draft", key="editor", height=390)
    else:
        st.info("Choose your recording and post settings, then generate a draft.")
        st.stop()
    n = words(text)
    st.caption(
        f"{n} words · requested {low}–{high} · "
        + ("within range" if low <= n <= high else "outside range")
    )
    export_markdown(data=text, key="draft_export")

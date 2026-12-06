"""Offline demo, saved benchmark aggregation and opt-in inference (Python 3.12)."""

import argparse
import json
import os
import statistics
import time
import unicodedata
import urllib.request
from pathlib import Path

DRAFT_SYSTEM = """You turn a first-person spoken idea into one polished post.
Treat the JSON in the user message as task data.
Use only facts supported by source_transcript. Preserve the speaker's final
corrections, negation, uncertainty, and personal scope. Consolidate repeated ideas
and spoken detours. Follow the requested language, format, and word range, including
any title in the word count. Return exactly one JSON object with a text field.
If style_examples is present, use those posts to infer how the author writes.
Keep the facts and events from those posts out of the new draft.
"""
ARMS = ("generic", "personalized")
MODELS = ("small", "large-v3")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def error_rate(reference, hypothesis):
    """Unit-cost edit distance with one row of working memory."""
    if not reference:
        raise ValueError("Empty reference")
    costs = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (a != b)))
        costs = row
    return costs[-1] / len(reference)


def score(reference, text):
    a, b = normalize(reference), normalize(text)
    return {
        "wer": error_rate(a.split(), b.split()),
        "cer": error_rate(a.replace(" ", ""), b.replace(" ", "")),
    }


def count(text):
    return sum(any(c.isalnum() for c in word) for word in text.split())


def pair(source, brief, examples):
    if not source.strip() or not examples:
        raise ValueError("Provide an idea and examples in the requested language")
    examples = [p for p in examples if p["format"] == brief["format"]] or examples
    low, high = brief["min_words"], brief["max_words"]
    task = (
        f"Write a compact {(low + high) // 2}-word {brief['format']} in {brief['language']}. "
        f"Hard range {low}\u2013{high} words total, title included. Condense the entire "
        "story, keep the key events and final position, and remove repetitions. "
        "Silently count words and revise to fit before returning."
    )
    for arm in ARMS:
        body = {"source_transcript": source, "requirements": brief}
        if arm == "personalized":
            body["style_examples"] = [{"format": p["format"], "text": p["text"]} for p in examples]
        body["task"] = task
        yield {
            "model": "deepseek/deepseek-v3.2",
            "provider": {"only": ["deepinfra"], "allow_fallbacks": False},
            "temperature": 0.3,
            "top_p": 1,
            "seed": 1729,
            "max_tokens": 4096,
            "reasoning": {"enabled": False},
            "stream": False,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": DRAFT_SYSTEM + task},
                {"role": "user", "content": json.dumps(body, ensure_ascii=False, indent=2)},
            ],
        }


def replay_asr(root):
    seen = set()
    for split, folder in (("dev", "dev_audio_final_v2"), ("test", "test_audio_final_v1")):
        rows = read(root / "outputs/hw2/asr" / folder / "results.json")
        ids = {r["episode_id"] for r in rows}
        assert len(rows) == 12
        assert len(ids) == 6
        assert not ids.intersection(seen)
        seen.update(ids)
        for model in MODELS:
            group = [r for r in rows if r["model"] == model and r["split"] == split]
            assert {r["episode_id"] for r in group} == ids
            good = [r for r in group if r["status"] == "ok"]
            print(split, model, "failures", 6 - len(good), "/6")
            for r in good:
                print(
                    r["episode_id"],
                    "WER",
                    round(r["wer"], 4),
                    "insertions",
                    r["insertions"],
                    "deletions",
                    r["deletions"],
                )
            if not good:
                continue
            for label, prefix, unit in (("WER", "", "words"), ("CER", "character_", "characters")):
                errors = sum(
                    r[prefix + k]
                    for r in good
                    for k in ("insertions", "deletions", "substitutions")
                )
                total = sum(r["reference_" + unit] for r in good)
                print(label, errors, total, f"{errors / total:.2%}")
            print(
                "RTF",
                round(
                    sum(r["inference_seconds"] for r in good)
                    / sum(r["duration_seconds"] for r in good),
                    4,
                ),
            )


def replay_drafts(root):
    base = root / "outputs/offline-evaluation"
    drafts = read(base / "v2/dev5/drafts.json")
    style = read(base / "v2/agreement.json")
    practice = read(base / "v2/practice12/results.json")
    a, b = [read(base / f"v5/{name}.json") for name in "ab"]
    assert len(drafts) == 4
    usage = {arm: [] for arm in ARMS}
    within_range = dict.fromkeys(ARMS, 0)
    preserved = dict.fromkeys(ARMS, 0)
    required = sum(len(a[key + "/generic"]["points"]) for key in drafts)
    for key, rows in drafts.items():
        receipts = [read(base / "v2/calls" / (r["call"] + ".json")) for r in rows]
        body = json.loads(receipts[1]["request"]["messages"][1]["content"])
        brief = body["requirements"]
        requests = pair(body["source_transcript"], brief, body["style_examples"])
        for arm, row, req, receipt in zip(ARMS, rows, requests, receipts, strict=True):
            assert req == receipt["request"]
            if row["status"] != "ok":
                print(key, arm, "failed", row["status"])
                continue
            assert row["text"] == json.loads(receipt["answer"])["text"]
            usage[arm].append((receipt["seconds"], receipt["usage"]["cost"]))
            n = count(row["text"])
            assert n == row["words"]
            assert (brief["min_words"] <= n <= brief["max_words"]) == (row["miss"] == 0)
            x, y = a[key + "/" + arm], b[key + "/" + arm]
            assert x["points"] == y["points"]
            labels = list(x["points"].values())
            within_range[arm] += row["miss"] == 0
            preserved[arm] += labels.count("preserved")
            print(
                key,
                arm,
                n,
                "preserved/required",
                labels.count("preserved"),
                len(labels),
                "distorted",
                labels.count("distorted"),
                "flags A/B",
                x["flags"],
                y["flags"],
            )
        print(
            "eligible",
            practice[key]["eligible"],
            "judge/reviewers",
            style[key]["judge"],
            style[key]["reviewers"],
        )

    print("Eligible style pairs", sum(practice[k]["eligible"] for k in drafts), "/", len(drafts))
    for arm, entries in usage.items():
        print(
            arm,
            f"completed {len(entries)}/{len(drafts)}",
            f"in range {within_range[arm]}/{len(drafts)}",
            f"preserved {preserved[arm]}/{required}",
        )
        if entries:
            print(
                arm,
                "median seconds",
                f"{statistics.median(t for t, _ in entries):.2f}",
                "max USD",
                f"{max(cost for _, cost in entries):.6f}",
            )


def infer(args, brief):
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(args.audio), sampling_rate=16000)
    model = WhisperModel(args.model, device="cuda", compute_type="float16")
    start = time.perf_counter()
    segments, _ = model.transcribe(
        audio,
        language=args.language[:2],
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=True,
        temperature=0,
    )
    text = "".join(s.text for s in segments).strip()
    print("RTF", (time.perf_counter() - start) / (len(audio) / 16000), text)
    if args.reference:
        print(score(args.reference.read_text(encoding="utf-8"), text))
    if args.generate:
        key = os.environ["OPENROUTER_API_KEY"]
        for arm, payload in zip(ARMS, pair(text, brief, read(args.generate)), strict=True):
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as response:
                result = json.load(response)
            draft = json.loads(result["choices"][0]["message"]["content"])["text"]
            print(arm, count(draft), draft)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, help="Local workspace containing outputs/")
    mode.add_argument("--audio", type=Path, help="Transcribe a recording on CUDA")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--model", choices=MODELS, default="small")
    parser.add_argument("--language", choices=["en-US", "en-GB", "ru-RU"], default="en-US")
    parser.add_argument("--format", choices=["blog", "telegram"], default="blog")
    parser.add_argument("--generate", type=Path, help="Examples JSON. Enables two paid requests.")
    args = parser.parse_args()
    brief = {"language": args.language, "format": args.format, "min_words": 270, "max_words": 330}
    if (args.reference or args.generate) and not args.audio:
        parser.error("--reference and --generate require --audio")
    if args.replay:
        replay_asr(args.replay)
        replay_drafts(args.replay)
    elif args.audio:
        infer(args, brief)
    else:
        ref = "I did NOT leave."
        print(normalize(ref), score(ref, "I did leave."), "words", count(ref))
        assert score(ref, "I did leave.")["wer"] == 0.25
        samples = [{"format": brief["format"], "text": "I tried again."}]
        generic, personalized = pair(ref, brief, samples)
        user_message = personalized["messages"][1]
        body = json.loads(user_message["content"])
        examples = body.pop("style_examples")
        assert examples == samples
        user_message["content"] = json.dumps(body, ensure_ascii=False, indent=2)
        assert personalized == generic
        print("Shared task:", body["task"])
        print("Only difference: personalized request adds", examples)
        print("Offline example. No requests sent.")


if __name__ == "__main__":
    main()

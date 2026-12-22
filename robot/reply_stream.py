"""Extract a stable Mandarin phrase from an incomplete reply-first JSON object."""
import json
import re
import time

_START = re.compile(r'^\s*(?:```(?:json)?\s*)?\{\s*"reply"\s*:\s*(")')
_BREAK = re.compile(r'[。！？；，]')


def opening(text):
    for match in _BREAK.finditer(text, 0, 36):
        if match.end() >= 6:
            return text[:match.end()]
    return ""


def partial_phrase(raw):
    match = _START.match(raw)
    if not match:
        return ""
    string = raw[match.start(1):]
    try:
        value, _ = json.JSONDecoder().raw_decode(string)
        done = True
    except ValueError:
        try:
            value = json.loads(string + '"')
        except ValueError:  # token ends inside a JSON escape
            return ""
        done = False
    text = value.strip()
    return opening(text) or (text if done and len(text) <= 36 else "")


def consume(stream, preview, current, timeout):
    start = time.monotonic()
    raw = ""
    sent = False
    reason = None
    try:
        for event in stream:
            if not current() or time.monotonic() - start > timeout:
                raise InterruptedError("stale or expired voice turn")
            if not event.choices:
                continue
            item = event.choices[0]
            reason = item.finish_reason or reason
            delta = item.delta.content
            if not delta:
                continue
            raw += delta
            if not sent and len(raw) <= 512:
                phrase = partial_phrase(raw)
                if phrase:
                    preview(phrase)
                    sent = True
                    print(f"[stream → TTS] {time.monotonic()-start:.3f}s after headers", flush=True)
    finally:
        stream.close()
    if reason != "stop" or not raw.strip():
        raise ValueError("Incomplete model reply")
    return raw.strip()

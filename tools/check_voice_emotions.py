"""Run from project root with python -m tools.check_voice_emotions."""
from pathlib import Path
import random
import numpy as np
import soundfile as sf
from voice import tone, tts_mac
from dh.limbic.emotion import PAD, outlet_speech

CASES = dict(happy=(.7,.4,0), sad=(-.7,-.4,0), angry=(-.7,.6,0), neutral=(0,0,0))
TEXT = "你终于回来了，我等了你好久。"


def main():
    import torch
    out = Path("data/voice_check/verified")
    out.mkdir(exist_ok=True, parents=True)
    v = tts_mac.TTS()
    print(v.device, tts_mac.PROMPT_WAV, v._timbre)
    assert v._timbre == "custom"
    original = v.model.model.tts
    records = []

    def trace(*args, **kw):
        tokens = kw["prompt_text"]
        expected = tts_mac.PROMPT_TEXT
        if name != "neutral":
            expected = tone.instruct(name) + expected.split("<|endofprompt|>")[-1]
        assert kw["llm_prompt_speech_token"].numel() > 0
        assert torch.equal(tokens, v.model.frontend._extract_text_token(expected)[0])
        records.append((name, kw["speed"], expected))
        return original(*args, **kw)

    v.model.model.tts = trace
    for name, values in CASES.items():
        pad = PAD(*values)
        assert tone.pick_tone(pad) == name
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        records.clear()
        params = outlet_speech(pad)
        audio, sr = v.render(TEXT, tone=name, **params)
        assert records and all(r[1] == 1.0 for r in records) and np.isfinite(audio).all() and np.max(abs(audio)) > .01
        print(name, params, records, len(audio)/sr, np.max(abs(audio)))
        sf.write(out / (name + ".wav"), audio, sr)


if __name__ == "__main__":
    main()

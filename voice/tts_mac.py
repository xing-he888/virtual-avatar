"""
数字人语音合成（Mac/便携版）—— CosyVoice3 的封装

与 voice/tts.py（Windows 版，保持原样不动）同接口：speak / play / stop。
平台分派见 voice/__init__.py 的 get_tts_class()——Windows 上永远加载不到本模块。

路径纪律：本文件不出现任何硬编码绝对路径——全部由项目根（__file__ 推导）
拼出，且每一项都能用环境变量覆盖，换机器零改动。

布局（全部收在项目内 third_party/，已 gitignore）:
    third_party/CosyVoice/                                          <- 源码（含 Matcha-TTS 子模块）
    third_party/CosyVoice/pretrained_models/<VOICE_MODEL_NAME>/     <- 模型权重

一次性获取（换机器重跑即可）:
    git clone https://github.com/FunAudioLLM/CosyVoice.git third_party/CosyVoice
    git -C third_party/CosyVoice submodule update --init --recursive
    modelscope download --model FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
        --local_dir third_party/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B

环境变量（全部可选）:
    COSYVOICE_DIR      源码目录        （默认 <项目>/third_party/CosyVoice）
    VOICE_MODEL_NAME   模型子目录名    （默认 Fun-CosyVoice3-0.5B）
    VOICE_DEVICE       auto/cuda/mps/cpu（默认 auto：cuda -> mps -> cpu）
    VOICE_FP16         0 可关闭加速设备的半精度解码
    VOICE_FAST_MPS     0 可关闭 MPS 解码优化
    VOICE_MPS_MEM_FRACTION  MPS 进程内存比例，默认 0.55
"""
import os
import sys
import threading
from collections import OrderedDict

# --- 项目根：由本文件位置推导，不做绝对路径假设 ---
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- CosyVoice 是源码目录，不在 pip 里 ---
COSYVOICE_DIR = os.environ.get(
    "COSYVOICE_DIR", os.path.join(_PROJECT_ROOT, "third_party", "CosyVoice"))
sys.path.insert(0, COSYVOICE_DIR)
sys.path.insert(0, os.path.join(COSYVOICE_DIR, "third_party", "Matcha-TTS"))

import soundfile as sf                      # 读写 wav

from voice.prosody import apply_prosody     # 情绪韵律后处理（pitch/energy）
from voice import tone as tone_mod          # 语气 -> instruct 指令 + 微调

MODEL_DIR = os.path.join(
    COSYVOICE_DIR, "pretrained_models",
    os.environ.get("VOICE_MODEL_NAME", "Fun-CosyVoice3-0.5B"))

# 音色参考音频的选取顺序（首个命中者生效）：
#   1. 环境变量 VOICE_PROMPT_WAV / VOICE_PROMPT_TEXT（显式指定）
#   2. data/voice_default.wav + data/voice_default.wav.txt（用户放的「更好的默认
#      音色」——官方 qwenaudio.github.io 演示页的开心风女声，文字稿同句。
#      放 data/ 是刻意的：第三方录音不进 git，删掉这两个文件即回到出厂音色）
#   3. third_party/CosyVoice/asset/zero_shot_prompt.wav（仓库出厂参考）
_PROMPT_HEADER = "You are a helpful assistant.<|endofprompt|>"
_USER_WAV = os.path.join(_PROJECT_ROOT, "data", "voice_default.wav")
_USER_TXT = _USER_WAV + ".txt"
if os.environ.get("VOICE_PROMPT_WAV"):
    _PROMPT_IS_USER = True
    PROMPT_WAV = os.environ["VOICE_PROMPT_WAV"]
    PROMPT_TEXT = (_PROMPT_HEADER
                   + os.environ.get("VOICE_PROMPT_TEXT", "希望你以后能够做的比我还好呦。"))
elif os.path.isfile(_USER_WAV) and os.path.isfile(_USER_TXT):
    PROMPT_WAV = _USER_WAV
    with open(_USER_TXT, encoding="utf-8") as _f:
        PROMPT_TEXT = _PROMPT_HEADER + _f.read().strip()
    _PROMPT_IS_USER = True   # 非出厂参考（用户替换或显式指定）——按克隆待遇走
else:
    PROMPT_WAV = os.path.join(COSYVOICE_DIR, "asset", "zero_shot_prompt.wav")  # 音色参考音频
    PROMPT_TEXT = _PROMPT_HEADER + "希望你以后能够做的比我还好呦。"
    _PROMPT_IS_USER = False


def model_ready():
    """轻量探测：模型目录在不在。不触发 torch/cosyvoice 的重导入——
    /api/state 每 4 秒轮询一次，必须便宜。"""
    return os.path.isdir(MODEL_DIR)


def _patch_torchaudio_load():
    """torchaudio >= 2.9 把 .load 迁去了 TorchCodec（需要 ffmpeg 系统库）。
    CosyVoice 只用它读 wav——用 soundfile 提供等价实现
    （返回 (tensor[channels, frames], sr)，与 torchaudio 约定一致）。
    其余 resample/mel 都是纯张量算子，不受影响。"""
    import torch
    import torchaudio
    if getattr(torchaudio, "_via_soundfile_patch", False):
        return

    def load(filepath, *args, **kwargs):
        data, sr = sf.read(filepath, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = load
    torchaudio._via_soundfile_patch = True


def pick_device():
    """auto = cuda -> mps -> cpu。VOICE_DEVICE 可指定。"""
    import torch
    want = os.environ.get("VOICE_DEVICE", "auto").lower()
    if want == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return want


def _fast_mps_decoder(auto, half):
    """CosyVoice3 uses Qwen hidden states only. Skip its unused text vocabulary logits."""
    lm = auto.model.llm
    if type(lm).__name__ != "CosyVoice3LM" or type(lm.llm).__name__ != "Qwen2Encoder":
        return
    if half:
        lm.half()
        # Keep the ODE solver, speaker features and vocoder in float32. Only
        # run the expensive DiT matrix operations in half precision.
        estimator = auto.model.flow.decoder.estimator
        if type(estimator).__name__ == "DiT":
            estimator.half()
            predict = estimator.forward

            def predict_half(x, mask, mu, t, spks, cond, streaming=False):
                return predict(x.half(), mask.half(), mu.half(), t.half(),
                               spks.half(), cond.half(), streaming=streaming).float()

            estimator.forward = predict_half
    encoder = lm.llm
    backbone = encoder.model.model
    sample = lm.sampling

    def forward_one_step(xs, masks, cache=None):
        out = backbone(inputs_embeds=xs, attention_mask=masks[:, -1, :],
                       output_hidden_states=False, return_dict=True,
                       use_cache=True, past_key_values=cache)
        return out.last_hidden_state, out.past_key_values

    # Nucleus sampling iterates scalars. One CPU transfer avoids a GPU sync per scalar.
    def sample_cpu(scores, decoded, sampling):
        return sample(scores.float().cpu(), decoded, sampling)

    encoder.forward_one_step = forward_one_step
    lm.sampling = sample_cpu


def _to_device(auto, device):
    """CosyVoice 内部设备探测只认 cuda/cpu（cosyvoice/cli/model.py:36），
    mps 在加载后手工把三个推理模块搬过去。"""
    import torch
    m = auto.model                      # CosyVoiceModel / CosyVoice2Model
    for name in ("llm", "flow", "hift"):
        getattr(m, name).to(device)
    m.device = torch.device(device)


class _MpsFloat64Guard:
    """CosyVoice 的 HiFi-GAN 推理会把 f0 预测器挪到 float64
    （hifigan/generator.py:716-717，CPU/CUDA 的精度小动作）——MPS 不支持
    双精度。调用期间把 torch.float64 暂时指到 float32，出上下文即恢复，
    不改第三方源码、不复制推理逻辑。"""

    def __enter__(self):
        import torch
        self._orig = torch.float64
        torch.float64 = torch.float32
        return self

    def __exit__(self, *exc):
        import torch
        torch.float64 = self._orig
        return False


class _MpsCacheReleaser:
    """MPS 专用：每次推理后把分配池还回系统。

    为什么：PyTorch 的 MPS allocator 和 cuda 一样做缓存池（每次合成的峰值
    tensor 滞留在池里不还 OS），但 CosyVoice 源码只写了 torch.cuda.empty_cache
    （cosyvoice/cli/model.py:241/:393），MPS 侧永远不清——实测跑一天后
    Malloc Large 涨到 1.3GB+（29 块 ≥24MB），进程最高吃 36GB、把 16GB 机器
    挤进 11GB swap。每次推理完成后 empty_cache 一次即可归还；频率是每句
    话一次，成本微秒级，不影响合成速度。
    """

    def __init__(self):
        import torch
        self.enabled = (getattr(torch.backends, "mps", None) is not None
                        and torch.backends.mps.is_available())
        if self.enabled:
            try:
                torch.mps.set_per_process_memory_fraction(
                    float(os.environ.get("VOICE_MPS_MEM_FRACTION", "0.55")))
            except Exception as exc:         # noqa: BLE001
                print(f"      [MPS 内存上限设置失败({exc})，仅靠事后回收]")
                self.enabled = False

    def release(self):
        if not self.enabled:
            return
        import torch
        try:
            torch.mps.empty_cache()          # 缓存池归还 OS
            torch.mps.synchronize()          # 等待排空（保证归还完成）
        except Exception:                    # noqa: BLE001
            pass                             # 清理失败不影响出声


def _guard_mps_float64(auto):
    """MPS 专用：给 hift.inference 套上 float64 守卫。"""
    import types
    hift = getattr(auto.model, "hift", None)
    if hift is None:
        return
    orig = hift.inference

    def inference(self, speech_feat, finalize=True):
        with _MpsFloat64Guard():
            return orig(speech_feat, finalize=finalize)

    hift.inference = types.MethodType(inference, hift)


def _register_default_voice(auto):
    """缓存参考录音，切换音色时从缓存建立各语气的输入。"""
    fe = auto.frontend
    if "default" not in fe.spk2info:
        auto.add_zero_shot_spk(PROMPT_TEXT, PROMPT_WAV, "default")


def _set_tone_slots(fe, source, transcript=None):
    proto = dict(fe.spk2info[source])
    proto.pop("text", None)
    proto.pop("text_len", None)
    for name in tone_mod.TONE_LIB:
        sid = tone_mod.spk_id(name)
        info = dict(proto)
        body = tone_mod.instruct(name) or "You are a helpful assistant. <|endofprompt|>"
        if transcript and name != "neutral":
            # zero-shot 的语音 token 必须与指令后的参考文字对应。
            body += transcript.split("<|endofprompt|>")[-1]
        tok, tok_len = fe._extract_text_token(body)
        info["prompt_text"], info["prompt_text_len"] = tok, tok_len
        fe.spk2info[sid] = info


class TTS:
    def __init__(self, device=None, fp16=None, *, robot=False):
        self._short_audio = OrderedDict() if robot else None
        print("正在加载模型...")
        _patch_torchaudio_load()
        from cosyvoice.cli.cosyvoice import AutoModel    # 重导入放惰性：轮询/导入本模块零开销

        self.device = device or pick_device()
        self._mps_cache = _MpsCacheReleaser() if self.device == "mps" else None
        if fp16 is None:
            # 加速设备（cuda/mps）默认半精度：MPS fp32 实测 RTF≈1.8（5 秒
            # 音频要 9 秒算，2026-11-15 用户报「生成太慢」的量化结论），fp16
            # 一般能省近半。VOICE_FP16=0 可强制关（个别 MPS 版本 fp16 有
            # 数值坑时的逃生开关）。
            fp16 = (os.environ.get("VOICE_FP16") != "0"
                    and self.device in ("cuda", "mps"))
        self.model = AutoModel(model_dir=MODEL_DIR, fp16=fp16)
        if self.device == "mps":
            try:
                _to_device(self.model, "mps")
                _guard_mps_float64(self.model)
                if os.getenv("VOICE_FAST_MPS", "1") == "1":
                    _fast_mps_decoder(self.model, fp16)
            except Exception as exc:         # noqa: BLE001
                print(f"      [MPS 不可用({exc})，退回 CPU]")
                self.device = "cpu"
                _to_device(self.model, "cpu")
                self.model.model.llm.float()

        # 预注册音色槽：参考音频编码一次，之后每次合成直接复用（省约 2 秒/次）。
        # 每个语气一个槽——instruct2 的指令只在 prompt_text（LLM 侧）起作用，
        # 音色/flow 那半边完全相同，所以九个槽共用同一份参考音频编码。
        _register_default_voice(self.model)
        self._timbre = "default"   # default=自带参考音色 | custom=用户克隆音色

        self.use_default()

        # 预热：MPS 首次推理有惰性初始化——实测加载后头一两次「注册新音色 +
        # 合成」会产出空音频甚至内核报错，先烧一遍合成把管线焐热，之后
        # 用户换参考音才稳定
        try:
            self._synth("听得见，你说吧。" if robot else "你好。", tone="neutral")
            print("      [语音管线预热完成]")
        except Exception as exc:             # noqa: BLE001
            print(f"      [预热失败（不影响后续使用）: {exc}]")

        self._interrupt = threading.Event()   # 打断标志：说话途中随时可以叫停
        print(f"模型就绪（设备={self.device} fp16={fp16} "
              f"语气槽 {len(tone_mod.TONE_LIB)} 个）")

    # ------------------------------------------------ 用户克隆音色（零样本）
    # CosyVoice3 的 zero-shot 克隆：给一段 5~15s 参考音频 + 它的逐字文字稿，
    # add_zero_shot_spk 把音色编码成 custom 槽。热切换——不重载模型，
    # 下一次合成即用新音色。切换时同步刷新情绪槽。
    def use_reference(self, prompt_text, wav_path):
        """注册用户参考音色并启用。失败抛异常由调用方兜底（保持原音色）。
        每次调用都强制重编——换参考=换音色，槽已存在时跳过会让第二次
        换音静默失效（实测踩过）。"""
        fe = self.model.frontend
        self.model.add_zero_shot_spk(prompt_text, wav_path, "custom")
        self._timbre = "custom"
        if getattr(self, "_short_audio", None) is not None:
            self._short_audio.clear()
        _set_tone_slots(fe, "custom", prompt_text)
        # 注册后立即预热一次新音色：把可能的首合成空生成在这里消耗掉
        try:
            self._synth("好。", tone="neutral")
        except Exception as exc:             # noqa: BLE001
            print(f"      [新音色预热失败（下次合成重试）: {exc}]")

    def use_default(self):
        if getattr(self, "_short_audio", None) is not None:
            self._short_audio.clear()
        fe = self.model.frontend
        _set_tone_slots(fe, "default", PROMPT_TEXT if _PROMPT_IS_USER else None)
        if _PROMPT_IS_USER:
            fe.spk2info["custom"] = dict(fe.spk2info["default"])
        self._timbre = "custom" if _PROMPT_IS_USER else "default"

    def speak(self, text, out_path="output.wav", rate=1.0, pitch=1.0, energy=1.0,
              tone="neutral"):
        """把一句话合成语音，存成 wav，返回文件路径

        语气（tone）走 CosyVoice3 的 instruct 通道——这才是「换语气」；
        rate/pitch/energy 只是它上面 ±10% 的微调（voice/tone.combine）。
        """
        audio, sr = self.render(text, rate, pitch, energy, tone)
        sf.write(out_path, audio, sr)
        return out_path

    def render(self, text, rate=1.0, pitch=1.0, energy=1.0, tone="neutral"):
        """合成到内存（不落盘）：返回 (numpy 音频, 采样率)。

        语音条场景由上层直接 base64 传给前端——音频不在本地留任何文件。"""
        audio = self._synth(text, rate, pitch, energy, tone)
        return audio, self.model.sample_rate

    def _synth(self, text, rate=1.0, pitch=1.0, energy=1.0, tone="neutral"):
        import numpy as np
        name = tone_mod.normalize(tone)
        rate, pitch, energy = tone_mod.combine(name, rate, pitch, energy)
        if self._timbre == "custom":
            # 克隆音色跳过音高移位：librosa 相位声码器在小幅移调（~1 半音）
            # 时有金属感/电音伪影（用户实测），音色纯净优先——情绪的音高
            # 由模型控制，保留能量调节
            pitch = 1.0
        # Custom reference slots already encode tone and use fixed native speed.
        # Cache raw samples only, then apply current energy/pitch on every play.
        cache = self._short_audio if len(text) <= 36 else None
        key = (text, name, 1.0 if self._timbre == "custom" else rate)
        if cache is not None and key in cache:
            cache.move_to_end(key)
            return apply_prosody(cache[key].copy(), self.model.sample_rate,
                                 pitch=pitch, energy=energy)
        chunks = []
        for piece in self._inference(text, name, rate):
            chunks.append(piece["tts_speech"].squeeze(0).cpu().numpy())
        audio = (np.concatenate(chunks).astype("float32") if len(chunks) > 1
                 else chunks[0].astype("float32"))
        if self._mps_cache is not None:
            self._mps_cache.release()        # 每次合成后归还 MPS 分配池
        if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError("CosyVoice generated invalid audio")
        if cache is not None:
            cache[key] = audio.copy()
            if len(cache) > 24:
                cache.popitem(last=False)
        return apply_prosody(audio, self.model.sample_rate,
                             pitch=pitch, energy=energy)

    def _inference(self, text, tone_name, speed):
        """平常用原始参考，其余语气使用同一音色的指令槽。"""
        # 克隆语气由模型表达，避免对梅尔频谱二次插值。
        if self._timbre == "custom":
            slot = "custom" if tone_name == "neutral" else tone_mod.spk_id(tone_name)
            return self.model.inference_zero_shot(
                text, "", "", zero_shot_spk_id=slot, stream=False, speed=1.0)
        if tone_name == "neutral":
            return self.model.inference_zero_shot(
                text, "", "", zero_shot_spk_id="default",
                stream=False, speed=speed)
        return self.model.inference_instruct2(
            text, "", PROMPT_WAV, zero_shot_spk_id=tone_mod.spk_id(tone_name),
            stream=False, speed=speed)

    def play(self, text, rate=1.0, pitch=1.0, energy=1.0, tone="neutral"):
        """播放语音，途中可被 stop() 打断（先整段生成完再播，避免 RTF>1 断续）"""
        import time
        import numpy as np
        import sounddevice as sd

        audio = self._synth(text, rate, pitch, energy, tone)

        # 补 300ms 静音：模型生成的音频结尾几乎没空白，蓝牙耳机会吃掉最后一个字
        sr = self.model.sample_rate
        padding = np.zeros(int(sr * 0.3), dtype="float32")
        audio = np.concatenate([audio, padding])

        print(f"      [生成完成, 共 {len(audio) / sr:.2f} 秒音频]")

        self._interrupt.clear()
        sd.play(audio, sr)          # 非阻塞，方便随时叫停

        while True:
            stream = sd.get_stream()
            if stream is None or not stream.active:
                break
            if self._interrupt.is_set():
                sd.stop()
                print("      [被打断]")
                return
            time.sleep(0.05)

        time.sleep(0.2)   # 蓝牙缓冲，别让硬件吃掉尾音
        print("      [播放完成]")

    def stop(self):
        """立刻打断正在播的语音"""
        self._interrupt.set()

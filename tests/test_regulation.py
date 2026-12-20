"""离线验证情绪连续性、行为迟滞、调控隔离和跨重启恢复。"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dh import DigitalHuman
from dh.limbic.emotion import AffectSystem, PAD
from dh.limbic.modulation import DEFAULT, Regulation
from dh.limbic.disposition import disposition
from dh.memory.store import MemoryStore
from web.chat_service import mood_snapshot

for sign in (1, -1):
    a = AffectSystem(state=PAD(-0.60 * sign))
    a.shock(PAD(sign), novelty=0.2)
    assert -0.60 < a.state.p * sign < 0
    assert a.slow.p * sign < a.recall_state().p * sign < a.state.p * sign
    print("反向刺激", -0.60 * sign, "→", round(a.state.p, 3))
    for _ in range(10):
        a.shock(PAD(sign), novelty=0.2)
    assert 0.9 < a.state.p * sign <= 1

a = AffectSystem()
a.shock(PAD(-0.72, 0.8), novelty=1)
assert a.state.p == -0.72 and a.state.a == 0.8
assert AffectSystem(regulation=Regulation(reversal=0)).regulation != a.regulation
for edge, held, released, direction in [
        (0.30, "defer", "terse", 1), (0.45, "terse", "normal", 1),
        (0.72, "elaborate", "normal", -1)]:
    mode = None
    for offset in [-0.001, 0.001] * 50:
        mode = DEFAULT.speech_mode(edge + offset * direction, 0.4, mode)
        assert mode == held
    assert DEFAULT.speech_mode(edge + 0.03 * direction, 0.4, mode) == released

a = AffectSystem()
a.refresh_mu()
for _ in range(100):
    before = a.dyn.mean_revert(a.state, 1/60)
    a.tick(1000)
    assert max(abs(a.state.as_array() - before.as_array())) <= DEFAULT.noise_limit + 1e-9
a.decay(60000)
b = AffectSystem(state=PAD(-0.8, 0.6, -0.2))
b.refresh_mu()
expected = b.dyn.mean_revert(b.state, 1)
assert b.decay(60000) == expected

with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / "test.db")
    dh = DigitalHuman(store=MemoryStore(path))
    dh.hear("你真棒")
    dh.affect.shock(PAD(-0.7))
    saved = mood_snapshot(dh)
    for _ in range(10):
        assert round(disposition(dh).mood, 3) == saved["recall_p"]
        assert mood_snapshot(dh) == saved
    dh.save_affect()
    dh.store.commit()
    dh.store.close()
    restored = DigitalHuman(store=MemoryStore(path))
    assert mood_snapshot(restored) == saved
    restored.store.close()
print("通过：反向缓冲、恢复、强刺激、迟滞、噪声、状态隔离和重启")

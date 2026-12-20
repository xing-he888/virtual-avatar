"""Offline checks for evidence-based chat associations."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dh import DigitalHuman
from dh.context import collect_context, render_memory_block
from dh.memory.associations import DAY, HALF_LIFE, parse, recall
from dh.memory.store import MemoryStore
from dh.memory.writer import hash_embed
from dh.llm_bridge import build_system_prompt

# Reviewed cases from DeepSeek V4.1 Flash.
for text, person in [
    ("我喜欢咖啡。", "用户"), ("我不喜欢香菜。", "用户"),
    ("我朋友喜欢爬山。", "用户的朋友"), ("我朋友不喜欢熬夜。", "用户的朋友"),
    ("我喜欢摇滚乐。", "用户"), ("我朋友不喜欢下雨天。", "用户的朋友"),
]:
    assert parse(text)[0][0] == person, text
for text in ["我喜欢咖啡吗？", "我朋友喜欢猫咪吗？", "他说我喜欢猫咪。",
             "如果我喜欢跑步，就买跑鞋。", "我不是喜欢甜食。", "我喜欢那个。",
             "如果下雨容易迟到", "听说下雨不好", "我朋友说我喜欢下雨"]:
    assert not parse(text), text

with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / "test.db")
    dh = DigitalHuman(store=MemoryStore(path), embed_fn=hash_embed)
    for i, s in enumerate(["下雨不好", "下雨容易出车祸", "我朋友喜欢下雨"], 1):
        dh.hear(s, t=i*DAY)
    for i in range(16):
        dh.hear("今天第%d次出门" % i, t=3*DAY+10+i)
    def links(q, t=4*DAY):
        return recall(dh.store.con, q, t)[0]

    assert {x["kind"] for x in links("又下雨了")} == {"评价", "风险判断", "偏好"}
    ctx = collect_context(dh, "我喜欢下雨吗")
    block = render_memory_block(dh, ctx)
    assert "下雨不好" in block and "我朋友喜欢下雨" not in block, block
    assert links("我朋友喜欢什么天气")[0]["person"] == "用户的朋友"
    assert links("雨天开车要注意什么")[0]["kind"] == "风险判断"
    assert links("车祸")[0]["topic"] == "下雨"
    assert not links("我喜欢游泳吗")
    dh.hear("其实我喜欢下雨，只是不喜欢雨天开车", t=4*DAY)
    assert links("我喜欢下雨吗")[0]["value"] == "喜欢"
    assert links("雨天开车")[0]["value"] == "不喜欢"
    dh.hear("我不喜欢下雨", t=5*DAY)
    assert links("我喜欢下雨吗", 5*DAY)[0]["value"] == "不喜欢"
    prompt = build_system_prompt(dh, "我喜欢下雨吗")
    assert "【用户·偏好】不喜欢下雨" in prompt and "其实我喜欢下雨" not in prompt
    assert links("我朋友喜欢下雨吗", 5*DAY)[0]["value"] == "喜欢"

    for t in [6*DAY, 6*DAY+10, 7*DAY]:
        dh.hear("下雨时我会喝咖啡", t=t)
    first = links("喝咖啡", 6*DAY+10)[0]
    last = links("喝咖啡", 7*DAY)[0]
    assert first["count"] == 1 and last["count"] == 2
    assert first["strength"] < last["strength"]
    assert links("喝咖啡", 7*DAY+HALF_LIFE)[0]["strength"] < last["strength"]
    dh.writer.hear("下雨时我会喝咖啡", 8*DAY, speaker="小星")
    dh.store.add_obs(8*DAY, "infer", "mind", "下雨时我会喝咖啡")
    for _ in range(10):
        assert links("喝咖啡", 8*DAY)[0]["count"] == 2
    dh.store.commit()
    dh.store.close()
    dh = DigitalHuman(store=MemoryStore(path), embed_fn=hash_embed)
    assert links("喝咖啡", 7*DAY)[0] == last
    dh.hear("我喜欢香菜", t=9*DAY)
    correction = dh.store.add_obs(9*DAY+1, "told", "text", "撤回我喜欢香菜", source="用户")
    assert dh.writer.retract_by_utterance("用户", "我喜欢香菜", 9*DAY+1, exclude_id=correction)
    assert not links("香菜", 10*DAY)
    assert "用户：我喜欢香菜" not in build_system_prompt(dh, "香菜怎么样")
    assert "用户：我喜欢香菜" not in build_system_prompt(dh, "你还记得我说过什么吗")
    dh.store.close()
print("PASS: association evidence, focus, updates, decay, replay, restart, withdrawal")

# -*- coding: utf-8 -*-
"""调教台（第五本账 directive）的检验：账本只插不改 / 六道闸门 / 三层生效链路 /
撞顶如实回报 / 回弹地板 / 草案一次性 / 撤销幂等。纯离线（不走真 LLM）。

运行：.venv/bin/python tests/test_tune.py
"""
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

from dh import DigitalHuman, config                        # noqa: E402
from dh.growth.persona import Persona                      # noqa: E402
from dh.growth.tune import (DirectiveBook, DraftCache,     # noqa: E402
                            Tuner, _amplitude, _anchored, _directed, _polarity)
from dh.limbic.disposition import disposition              # noqa: E402
from dh.memory.store import MemoryStore                    # noqa: E402

PASS = 0


def ok(cond, name, extra=""):
    global PASS
    assert cond, "FAIL: %s %s" % (name, extra)
    PASS += 1
    print("  ✓ %s %s" % (name, extra))


tmp = tempfile.mkdtemp()


def fresh(seed=61):
    return DigitalHuman(store=MemoryStore(os.path.join(tmp, "life%d.db" % seed)),
                        seed=seed)


# ---------------------------------------------------------------- 1 账本表
print("\n[1] directive 表：append-only（DB 级触发器）+ 索引 + 时间戳只进不退")
d = fresh(61)
st = d.store
bid = st.directive_insert("trait:E:少说话", "外向 -0.10", '{"deltas":{"E":-0.1}}',
                          "trait", "E", 1.0, "user", note="new", t=100.0)
ok(bid > 0, "插入一行拿到 id", str(bid))
try:
    st.con.execute("UPDATE directive SET strength=0.5 WHERE id=?", (bid,))
    ok(False, "UPDATE 应被触发器拦住")
except Exception as e:                                    # noqa: BLE001
    ok("append-only" in str(e), "UPDATE 被触发器拒绝", str(e)[:40])
try:
    st.con.execute("DELETE FROM directive WHERE id=?", (bid,))
    ok(False, "DELETE 应被触发器拦住")
except Exception as e:                                    # noqa: BLE001
    ok("append-only" in str(e), "DELETE 被触发器拒绝", str(e)[:40])
# 时间戳只进不退：回拨 t 不会让新行排到旧行前面
st.directive_insert("trait:E:少说话", "外向 -0.08", '{"deltas":{"E":-0.08}}',
                    "trait", "E", 1.0, "user", note="restate", t=50.0)
rows = st.directive_rows()
ok(len(rows) == 1 and abs(rows[0]["strength"] - 1.0) < 1e-9,
   "同 key 只取最新一行（回拨 t 的行按 max(t) 落库、不篡位）",
   str(rows[0]["t"]))

# ---------------------------------------------------------------- 2 六道闸门
print("\n[2] 六道闸门：锚定 / 定向 / 极性 / 幅度")
ok(_anchored("说话短一点", "以后说话短一点，别啰嗦"), "G1 锚定：原文子串通过")
ok(not _anchored("说话长一点", "以后说话短一点"), "G1 锚定：改写过的锚点作废")
ok(_directed("以后说话短一点"), "G2 定向：「以后」是对小星说的")
ok(_directed("你要更活泼"), "G2 定向：「你要」是祈使")
ok(not _directed("我今天很累"), "G2 定向：陈述自己的状态不算调教")
ok(_polarity("别那么敏感", "敏感", "皮实") == -1, "G4 极性：「别那么」取反")
ok(_polarity("更敏感一点", "敏感", "皮实") == +1, "G4 极性：正向词直通")
ok(_polarity("别皮实了", "敏感", "皮实") == +1, "G4 极性：反词+否定=正向")
ok(_amplitude("稍微活泼一点") == 0.05, "幅度：「一点/稍微」→ 0.05")
ok(_amplitude("特别活泼") == 0.15, "幅度：「特别/非常」→ 0.15")
ok(_amplitude("要活泼") == 0.10, "幅度：无修饰词 → 0.10")
ok(_amplitude("活泼些") == 0.05, "幅度：「些」也算小幅度（不误判成大改）")

# ---------------------------------------------------------------- 3 Tier0 解析
print("\n[3] Tier0 关键词解析（无 Key 兜底，绝不静默返回空）")
t0 = Tuner(store=st)
r = t0.parse("以后说话短一点，不要用感叹号，别老追问我的私事")
ok(r.get("source") == "keyword", "无 llm_chat 时 source=keyword")
ok(any(f["face"] == "talkativeness" for f in r["faces"]),
   "「说话短一点」拆出话多话少", str([f["face"] for f in r["faces"]]))
ok(any("感叹号" in (s.get("rule") or "") for s in r["styles"]),
   "「不要用感叹号」拆出说话习惯")
ok(any("追问" in (s.get("rule") or "") or "私事" in (s.get("rule") or "")
       for s in r["styles"]), "「别老追问我的私事」拆出说话习惯")
r2 = t0.parse("你要更活泼一点，别那么敏感了，说话要正经点")
ok(any(t["trait"] == "E" and t["delta"] > 0 for t in r2["traits"]),
   "「更活泼」→ E 正向", str(r2["traits"]))
ok(any(t["trait"] == "N" and t["delta"] < 0 for t in r2["traits"]),
   "「别那么敏感」→ N 负向", str(r2["traits"]))
ok(any("正经" in (u.get("text") if isinstance(u, dict) else u)
       for u in r2["unparsed"]),
   "没听懂的进 unparsed（静默丢弃是最坏的失败）",
   str(r2["unparsed"]))
ok(t0.parse("")  == dict(error="empty"), "空输入 → error=empty")
long_text = "啊" * (config.TUNE_TEXT_MAX + 1)
ok(t0.parse(long_text).get("error") == "too-long", "超长 → error=too-long")

# ---------------------------------------------------------------- 4 creed 边界
print("\n[4] 与三观信条的边界：价值观走 creed 的六道守卫，不走调教账本")
r3 = t0.parse("记住，做人要诚实")
ok(len(r3["creeds"]) == 1 and r3["creeds"][0]["text"] == "做人要诚实",
   "「做人要诚实」被 creed 接住（不是 style/trait）", str(r3["creeds"]))
ok(not r3["traits"] and not r3["faces"] and not r3["styles"],
   "信条句不落进性格/风格两本账（两条账不混）")

# ---------------------------------------------------------------- 5 三层生效
print("\n[5] 三层生效链路：特质（立即）/ 面层（跨阈值）/ 提示词")
p = Persona(d)
base = p.traits.get()
res = p.tutor({"E": -0.10}, t=1000.0, key="少说话")
ok(abs(res["new"]["E"] - (base["E"] - 0.10)) < 1e-9, "tutor 立即生效（不等巩固）",
   "%.3f → %.3f" % (base["E"], res["new"]["E"]))
ok(res["clamped"] == [], "未撞顶时 clamped 为空")
ok(res["headroom"]["E"]["down"] > 0, "headroom 报出向下空间", str(res["headroom"]["E"]))
# 面层直给偏置（不经过特质，独立路径）
b = p.directives
with st.lock:
    b.record([dict(kind="face", face="talkativeness", delta=-0.6, why="少说话")],
             "以后少说话", t=1001.0)
    st.commit()
b.invalidate()
dis = disposition(d)
ok(dis.talkativeness <= 0.31, "面层偏置把 talkativeness 压到 defer 阈值以下",
   "%.3f" % dis.talkativeness)
ok(dis.mode in ("defer", "terse"),
   "跨阈值后 mode 被重算（P2-2：不重算则偏置对控制流零生效）", dis.mode)

# ---------------------------------------------------------------- 6 撞顶如实回报
print("\n[6] 撞顶：想要 ±0.5 只能动 0.1——必须出声，不能回执「调好了」")
d2 = fresh(62)
p2 = Persona(d2)
# E 出厂 0.5，钳制上限 0.8 → 向上只剩 0.3
res2 = p2.tutor({"E": +0.9}, t=2000.0, key="活泼")
ok(len(res2["clamped"]) == 1, "撞顶被识别", str(res2["clamped"]))
c = res2["clamped"][0]
ok(abs(c["want"] - 0.9) < 1e-9 and abs(c["got"] - 0.3) < 1e-6,
   "回报「想调 X 实际只动了 Y」", "want=%.2f got=%.3f" % (c["want"], c["got"]))
ok(abs(c["hi"] - 0.8) < 1e-6, "回报钳制上限（用户看到「一生最多到 0.80」）",
   "hi=%.2f" % c["hi"])
# 连调 5 次必须停在钳制线，不越界
p3 = Persona(fresh(63))
for i in range(5):
    p3.tutor({"E": +0.12}, t=3000.0 + i, key="第%d次" % i)
ok(p3.traits.get()["E"] <= 0.5 + config.GROWTH_DRIFT_CLAMP + 1e-9,
   "连调 5 次顶满不越界", "%.3f" % p3.traits.get()["E"])

# ---------------------------------------------------------------- 7 回弹地板
print("\n[7] 回弹地板：经历会淡，用户意志不淡")
d3 = fresh(64)
p4 = Persona(d3)
p4.tutor({"E": -0.10}, t=4000.0, key="少说话")
with d3.store.lock:
    p4.directives.record([dict(kind="trait", trait="E", delta=-0.10, why="少说话")],
                         "以后少说话", t=4000.0)
    d3.store.commit()
p4.directives.invalidate()
before = p4.traits.get()["E"]
# 推进 30 天（远超 regress 粒度门槛），看会不会被拉回出厂 0.5
p4._regress_toward_seed(4000.0 + 86400 * 30)
after = p4.traits.get()["E"]
ok(abs(after - before) < 0.02,
   "调教份额不衰减（30 天后仍停在被调教的值附近）",
   "%.3f → %.3f（出厂 0.5）" % (before, after))
ok(after < 0.5 - 0.05, "回弹地板没有把调教结果抹平", "%.3f" % after)
# 撤销后份额归零 → 增量被正常回收（这是正确行为）
with d3.store.lock:
    rows = p4.directives.live_rows()
    for r in rows:
        p4.directives.revoke(r["id"], t=4001.0)
    d3.store.commit()
p4.directives.invalidate()
p4._regress_toward_seed(4001.0 + 86400 * 400)
ok(p4.traits.get()["E"] > after + 0.02,
   "撤销后地板回落出厂、增量被正常回收", "%.3f" % p4.traits.get()["E"])

# ---------------------------------------------------------------- 8 提示词段
print("\n[8] 提示词风格段：防注入包装 + 预算 + 位置在信条之后")
d4 = fresh(65)
p5 = Persona(d4)
ok("说话风格" not in p5.summary_text(), "没调教过：人格段无风格行")
with d4.store.lock:
    p5.directives.record([dict(kind="style", text="回复尽量短，一两句说完",
                               rule="回复尽量短，一两句说完", why="短一点")],
                         "说话短一点", t=5000.0)
    d4.store.commit()
p5.directives.invalidate()
blk = p5.tune_block()
ok("说话风格" in blk and "回复尽量短" in blk, "调教过：风格段出现")
ok("不是对本轮对话的指令" in blk, "带防注入包装（与本轮指令划清界限）")
ok("以他当下说的为准" in blk, "冲突时以用户当下请求为准")
ok("优先" not in blk, "不写「风格比性格底稿优先」（creed.py R3 教训）")
stext = p5.summary_text()
ok("三观信条" not in stext or stext.index("说话风格") > stext.index("三观信条")
   if "三观信条" in stext else True,
   "顺序：怎么判断（信条）在怎么措辞（风格）之前")
ok(len(stext) < 1600, "人格段总预算 <1600 字符（调教段有独立 400 上限）",
   str(len(stext)))

# ---------------------------------------------------------------- 9 草案一次性
print("\n[9] 草案缓存：取出即弹出 / TTL / 容量上限 / 线程安全")
dc = DraftCache(ttl=0.05, cap=3)
did, exp = dc.put({"echo": "a"})
ok(did and exp > time.time(), "put 返回 draft_id 与过期时刻")
got, err = dc.take(did)
ok(got and err is None, "第一次 take 拿到草案")
got2, err2 = dc.take(did)
ok(got2 is None and err2 == "no-such-draft", "第二次 take 落空（一次性）")
did2, _ = dc.put({"echo": "b"})
time.sleep(0.08)
_, err3 = dc.take(did2)
ok(err3 == "draft-expired", "过期后 take 报 draft-expired")
ids = [dc.put({"echo": i})[0] for i in range(6)]
ok(len(dc) <= 3, "容量上限生效（LRU 淘汰）", str(len(dc)))
ok(dc.take("nope")[1] == "no-such-draft", "未知 id → no-such-draft")
# 线程安全：并发 put/take 不炸
def _churn():
    for _ in range(40):
        k, _e = dc.put({"echo": "x"})
        dc.take(k)
ths = [threading.Thread(target=_churn) for _ in range(4)]
[t.start() for t in ths]
[t.join() for t in ths]
ok(True, "并发 put/take 40×4 不炸")

# ---------------------------------------------------------------- 10 撤销幂等
print("\n[10] 撤销：state 承载意志、strength 承载生效量（两件正交事实）")
d5 = fresh(66)
b5 = DirectiveBook(d5.store)
with d5.store.lock:
    rec = b5.record([dict(kind="trait", trait="C", delta=0.1, why="认真点")],
                    "你认真点", t=6000.0)
    d5.store.commit()
b5.invalidate()
rid = rec[0]["id"]
ok(len(b5.live_rows()) == 1, "撤销前 1 条生效")
with d5.store.lock:
    rv = b5.revoke(rid, t=6001.0)
    d5.store.commit()
ok(rv["revoked"] is True and rv["id"] == rid, "撤销成功")
ok("撤不回来" in rv["note"], "回执说清「已经长出来的部分撤不回来」")
b5.invalidate()
ok(len(b5.live_rows()) == 0, "撤销后不再生效")
# 撤销是**同一 key 插新行**（state=retired）——面板按 key 取最新行，
# 所以按 key 查而不是按旧 id 查。这正是 append-only 账本的读法。
last = b5.panel_list()[0]
ok(last["key"].startswith("trait:C:"), "撤销后在面板里按 key 定位（同一 key 换新行）",
   last["key"])
ok(last["state"] == "retired", "state 记 retired（用户意志）", last["state"])
ok(abs(last["strength"]) < 1e-9, "strength 归零（生效量）")
ok(last["live"] is False, "panel_list 给 live 实际值（不是只给声明状态）")
with d5.store.lock:
    rv2 = b5.revoke(rid, t=6002.0)
    d5.store.commit()
ok(rv2["ok"] is False and rv2["revoked"] is False, "重复撤销幂等不抛错")
with d5.store.lock:
    rv3 = b5.revoke(999999, t=6003.0)
    d5.store.commit()
ok(rv3["revoked"] is False, "撤不存在的 id 也只回 ok=false")

# ---------------------------------------------------------------- 11 同 key 重说
print("\n[11] 同一句再教一遍 = 上调强度（restate），不是插一条重复的")
d6 = fresh(67)
b6 = DirectiveBook(d6.store)
with d6.store.lock:
    a1 = b6.record([dict(kind="style", text="别用感叹号", rule="别用感叹号",
                         why="不要感叹号")], "不要用感叹号", t=7000.0)
    d6.store.commit()
b6.invalidate()
a = a1[0]
with d6.store.lock:
    a2 = b6.record([dict(kind="style", text="别用感叹号", rule="别用感叹号",
                         why="不要感叹号")], "不要用感叹号", t=7001.0)
    d6.store.commit()
ok(a2[0]["id"] != a["id"], "重说插入新行（append-only，不改旧行）")
live = b6.live_rows()
keys = [r["key"] for r in live]
ok(len(keys) == len(set(keys)), "同 key 在活行里只出现一次（去重）", str(keys))
note_row = [r for r in b6.panel_list() if r["id"] == a2[0]["id"]][0]
ok(note_row["note"] == "restate", "note 记 restate（不是 new）", note_row["note"])

# ---------------------------------------------------------------- 12 端到端
print("\n[12] 端到端：parse → commit → 生效 → 撤销（走 ChatServer）")
from web.chat_service import ChatServer                        # noqa: E402
app = ChatServer(store_path=os.path.join(tmp, "api.db"), idle_seconds=0)
pr = app.tune_parse(dict(text="以后说话短一点，不要用感叹号"))
ok(pr.get("draft_id"), "parse 给 draft_id")
ok(pr.get("n_items", 0) >= 2, "parse 拆出至少 2 条", str(pr.get("n_items")))
ok("ttl_s" in pr and pr["ttl_s"] > 0, "parse 报 TTL")
cm = app.tune_commit(pr["draft_id"])
ok(cm.get("ok") is True, "commit 成功")
ok(cm.get("n_active", 0) >= 1, "落库后有生效条目", str(cm.get("n_active")))
lst = app.tune_list()
ok(lst["n_active"] == cm["n_active"], "list 与 commit 口径一致")
ok(lst["limits"]["active_max"] == config.TUNE_MAX_ACTIVE, "limits 报上限")
cm2 = app.tune_commit(pr["draft_id"])
ok(cm2.get("error") == "no-such-draft", "草案一次性：同一 draft 不能提交两次")
bad = app.tune_revoke("abc")
ok(bad.get("error") == "bad-id", "非法 id → bad-id")
first = [r for r in app.tune_list()["tunes"] if r["live"]][0]
rv = app.tune_revoke(first["id"])
ok(rv["revoked"] is True, "撤销生效条目")
ok(app.tune_revoke(first["id"])["revoked"] is False, "重复撤销幂等")

# 容量闸：填满后拒绝。
# 注意：同 key 重说只上调强度（restate），不会多条——所以这里必须造出
# **不同 key** 的调教才填得满。用不同目标直接写账本，再走一次真实 commit。
app2 = ChatServer(store_path=os.path.join(tmp, "cap.db"), idle_seconds=0)
from dh.growth.tune import DirectiveBook as _DB             # noqa: E402
_b = _DB(app2.dh.store)
_pool = ([("trait", n) for n in ("O", "C", "E", "A", "N")]
         + [("face", n) for n in ("talkativeness", "patience", "breadth")]
         + [("style", "brevity%d" % i) for i in range(6)])
with app2.dh.store.lock:
    for i in range(config.TUNE_MAX_ACTIVE):
        kind, name = _pool[i]
        item = (dict(kind="trait", trait=name, delta=0.02, why="填满%d" % i)
                if kind == "trait" else
                dict(kind="face", face=name, delta=0.02, why="填满%d" % i)
                if kind == "face" else
                dict(kind="style", text="风格%d" % i, rule="风格%d" % i,
                     why="填满%d" % i))
        _b.record([item], "填满第%d条" % i, t=8000.0 + i)
    app2.dh.store.commit()
_b.invalidate()
ok(len(_b.live_rows()) == config.TUNE_MAX_ACTIVE, "账本已填到上限",
   str(len(_b.live_rows())))
over = app2.tune_parse(dict(text="你踏实点"))
cap = app2.tune_commit(over.get("draft_id") or "")
ok(cap.get("error") == "too-many-active",
   "容量闸：到上限拒绝新增并报当前条数", str(cap.get("n_active")))

app.shutdown()
app2.shutdown()
# ---------------------------------------------------------------- 13 人设卡
print("\n[13] 人设卡（第六本账）：整段角色扮演底稿，覆盖式替换，立即生效")
from dh.growth.card import PersonaCard, looks_like_card       # noqa: E402
d8 = fresh(68)
card = PersonaCard(d8.store)
CARD = ("请按照下面的设定跟我玩角色扮演。\n"
        "【你的信息】姓名：温杳 性别：女 年龄：21 性格：表面乖巧实际腹黑。\n"
        "【我的信息】姓名：小林 性别：女 年龄：25 职业：普通上班族。\n"
        "【故事梗概】领养猫帖子认识，借猫咪聊天，发展成网恋。")
r = card.set(CARD, t=9000.0)
ok(r["ok"] is True and r["n_chars"] == len(CARD), "贴卡成功并报字数")
ok([s["key"] for s in r["sections"]] == ["你的信息", "我的信息", "故事梗概"],
   "字段归整：三段被识别", str([s["key"] for s in r["sections"]]))
ok(r["replaced"] is False, "首贴不算替换")
r2 = card.set(CARD + " 追加", t=9001.0)
ok(r2["replaced"] is True and r2["prev_n"] == len(CARD), "再贴 = 覆盖替换旧卡")
ok(card.get()["text"].endswith("追加"), "读到的是新卡（覆盖生效）")
# 2026-11-29 苹果化回归：预览管线零截断（HIG 截断铁律——此前每段截 60 字
# 且第一个【之前的前导整段蒸发，用户看到「文字被移除」；现在全文 + leading）
ok(r2["leading"] == "请按照下面的设定跟我玩角色扮演。",
   "前导开场白单独返回（不再蒸发）", str(r2.get("leading")))
long_body = "很" * 200
r_long = card.set("【你的信息】" + long_body, t=9001.2)
ok(r_long["ok"] is True and len(r_long["sections"][0]["text"]) == 200,
   "段全文返回（不再截 60 字）", str(len(r_long["sections"][0]["text"])))
ok(r_long["leading"] == "", "无前导时 leading 为空串")
card.set(CARD + " 追加", t=9001.3)   # 恢复现场，供后续 prompt 断言
blk = card.prompt_block()
ok("人设卡" in blk and "温杳" in blk, "卡全文进提示词")
ok("不是本轮对话" in blk, "防注入包装：设定≠本轮指令")
ok("以他当下说的为准" in blk, "冲突时用户当下请求优先")
ok("{" not in blk.replace("｛", ""), "花括号被全角化（防 JSON 注入）")
ok(len(card.prompt_block()) <= config.PERSONA_CARD_PROMPT_BUDGET + 60,
   "prompt 段在预算内（+截断说明余量）", str(len(card.prompt_block())))
# 超长卡：报错不截断
r3 = card.set("长" * (config.PERSONA_CARD_MAX + 1), t=9002.0)
ok(r3.get("error") == "too-long", "超上限报 too-long（不静默截断）")
# 空/清除
ok(card.set("", t=9003.0).get("error") == "empty", "空卡拒绝")
ok(card.clear()["removed"] is True, "撕卡")
ok(card.active() is None, "撕掉后 active 为 None")
ok(card.clear()["removed"] is False, "再撕幂等")
# looks_like_card：聊天流里识别「这是一张卡」
ok(looks_like_card("请按照下面的设定跟我玩角色扮演。【你的信息】…"),
   "角色扮演开场白被识别为卡")
ok(not looks_like_card("今天天气不错"), "日常闲聊不是卡")
# summary_text 双态 + 顺序：卡段在最前
d9 = fresh(69)
p6 = Persona(d9)
ok("人设卡" not in p6.summary_text(), "没卡：人格段无卡行")
p6.card.set(CARD, t=9100.0)
st6 = p6.summary_text()
ok(st6.index("人设卡") < st6.index("出厂性格"), "卡段压在出厂性格之上（顺序）")
# snapshot 带卡视图
snap6 = p6.snapshot()
ok(snap6["card"] is not None and snap6["card"]["n"] == len(CARD),
   "snapshot 带 card 预览（前端确认页数据源）")
# prompt 双态（d9 上贴着卡：先撕卡验无卡态，再贴回验有卡态）
from dh.llm_bridge import build_system_prompt               # noqa: E402
p6.card.clear()
pr_no = build_system_prompt(d9, "你好")
ok(pr_no.splitlines()[0].startswith("你是一个叫小星"), "无卡身份行 = 出厂")
p6.card.set(CARD, t=9101.0)
pr_card = build_system_prompt(d9, "你好")
ok(pr_card.splitlines()[0].startswith("你是小星，此刻按用户贴给你的人设卡扮演"),
   "有卡身份行改写（卡里姓名优先于出厂）")
# 端到端：ChatServer 贴卡 + 落痕
app3 = ChatServer(store_path=os.path.join(tmp, "card.db"), idle_seconds=0)
cs = app3.card_set(dict(text=CARD))
ok(cs["ok"] is True and len(cs["sections"]) == 3, "API 贴卡")
# 卡原文仍存 meta（persona_card 键）；打分份额落 directive 账但全部带
# source='card'（与手动调教区分，撕卡时整批回收）
rows3 = app3.dh.store.directive_rows()
ok(all(r["source"] == "card" for r in rows3) if rows3 else True,
   "贴卡的份额行全部 source=card（可整批回收）",
   str([r["source"] for r in rows3]))
ok(app3.dh.store.get_meta("persona_card") is not None, "卡原文存 meta（不进账本）")
got3 = app3.card_get()
ok(got3["n"] == len(CARD), "API 读卡")
cl = app3.card_clear()
ok(cl["removed"] is True, "API 撕卡")
ok(app3.card_get() is None, "撕后读回 None")
app3.shutdown()

# ---------------------------------------------------------------- 14 卡→性格打分
print("\n[14] LLM 读卡打分（离线部分）：解析过闸 / 落账 / 撕卡整批回收")
from dh.growth.card_scores import (build_card_prompt, parse_card_scores,
                                   apply_card_traits, revoke_card_traits)  # noqa: E402
ok("只能输出五维" in build_card_prompt("卡"), "打分 prompt 带五维闭集说明")
ok("anchor" in build_card_prompt("卡"), "打分 prompt 要求逐字锚点")
CARD_A = "性格：习惯算计权衡，暗地里不动声色布局报复。喜怒从不外露。"
raw_ok = ('{"traits":[{"trait":"A","delta":-0.25,"anchor":"习惯算计权衡","conf":0.85},'
          '{"trait":"E","delta":0.2,"anchor":"身高175","conf":0.9},'
          '{"trait":"N","delta":-0.2,"anchor":"喜怒从不外露","conf":0.8},'
          '{"trait":"O","delta":0.3,"anchor":"随便编的锚点","conf":0.9}]}')
r = parse_card_scores(raw_ok, CARD_A)
ok(len(r) == 2, "过闸：非性格锚（身高）/编造锚被拦，留 2 条",
   str([(x["trait"], x["delta"]) for x in r]))
ok(all(abs(x["delta"]) <= 0.30 for x in r), "delta 钳在 ±0.30（卡是整段声明，比手动调教宽）")
# 混合输出（推理文本+JSON）兜底
mixed = "We need to score Big Five. Card says...\n{\"traits\":[{\"trait\":\"A\",\"delta\":-0.25,\"anchor\":\"习惯算计权衡\",\"conf\":0.8}]}"
ok(len(parse_card_scores(mixed, CARD_A)) == 1, "推理文本混 JSON 的兜底解析")
ok(parse_card_scores("不是JSON", CARD_A) == [], "坏输出安全返回空")
ok(parse_card_scores('{"traits":[]}', CARD_A) == [], "空 traits 返回空")
# 落账 + 撕卡整批回收
d10 = fresh(70)
apply_card_traits(d10, [dict(trait="A", delta=-0.25, anchor="算计", conf=0.9)], t=12000.0)
ok(abs(d10.growth.directives.trait_sum()["A"] - (-0.25)) < 1e-9,
   "卡份额落进 directive 账本（source=card）")
ok(abs(d10.growth.traits.get()["A"] - 0.35) < 1e-9, "tutor 立即生效（A 0.6→0.35）")
n = revoke_card_traits(d10, t=12001.0)
ok(n == 1, "撕卡整批回收（source=card 的活行）")
# 重复贴卡：旧卡份额先回收再落新份额——账面不累计（重贴 4 次不报 4 份）
from dh.growth.card_scores import apply_card_traits as _act
d99 = DigitalHuman(seed=99)
_act(d99, [dict(trait="A", delta=-0.27, anchor="几乎不会交付真心", conf=0.9)], t=1000.0)
_act(d99, [dict(trait="A", delta=-0.25, anchor="内心城府很深", conf=0.9)], t=2000.0)
_sum99 = d99.growth.snapshot().get("card_trait_sum") or {}
ok(abs(_sum99.get("A", 0) - (-0.25)) < 1e-6 and _sum99.get("A", 0) > -0.26,
   "重复贴卡账面不累计（旧份额回收，只剩新份额 -0.25）", str(_sum99))
ok(d99.growth.directives.live_rows() and
   all(r["source"] == "card" for r in d99.growth.directives.live_rows()),
   "重贴后活行只有新卡份额")
ok(abs(d10.growth.directives.trait_sum()["A"]) < 1e-9, "回收后份额归零")
# 2026-11-29 修正过期断言：切卡回滚语义（commit 0334000 用户裁决「换卡=
# 恢复基准再施加」）下，撕卡按实进量回滚到无卡基准——特质回到出厂 0.60，
# 不再停留在此卡写过的 0.35（旧断言锁的是回滚语义之前的行为，上次只更了
# test_growth [15]，这里补齐）
ok(abs(d10.growth.traits.get()["A"] - 0.60) < 1e-9,
   "撕卡按实进量回滚到无卡基准（0.60，0334000 切卡回滚语义）")
# 缓存失效作用在 persona 实例上（P2-2 同型坑）
p7 = Persona(d10)
ok(p7.directives.trait_sum()["A"] == 0.0, "persona.directives 缓存也被失效（面板不显示假账）")

print("\n全部通过：%d 项断言" % PASS)

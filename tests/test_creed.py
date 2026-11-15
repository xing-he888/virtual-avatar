# -*- coding: utf-8 -*-
"""三观信条账本（成长层第四本账，阶段一：你教→他记→他用）的检验。

设计经代理辩论定稿（评审①实跑抓出 C0 崩溃雷与五道守卫缺口），测试按其
裁决补齐：正例贯通 + 负例（问句/自誓/提醒/事实教学/无谓词）+ 协议互撞钉
（收回句不炸改口协议）+ 诚实路径（无匹配零变更）+ 数值边界 + 落盘持久 +
触发器强制只插不改 + 提示词预算。纯离线零 API。
运行：.venv/bin/python tests/test_creed.py
"""
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

PASS = 0


def ok(cond, name, extra=""):
    global PASS
    assert cond, "FAIL: %s %s" % (name, extra)
    PASS += 1
    print("  ✓ %s %s" % (name, extra))


tmp = tempfile.mkdtemp()
from dh.growth import creed as creed_mod                     # noqa: E402
from dh.growth.creed import CreedBook, detect, sanitize, normalize  # noqa: E402
from dh.memory.store import MemoryStore                     # noqa: E402

store = MemoryStore(":memory:")
book = CreedBook(store)

# ---------------------------------------------------------------- 1 识别
print("\n[1] 教学句识别：正例贯通，五道守卫拦负例")
hit = detect("记住，做人要诚实")
ok(hit is not None and hit["creed_text"] == "做人要诚实"
   and hit["source"] == "user", "「记住，做人要诚实」→ 教学句")
ok(detect("做人要厚道") is not None, "裸格言句（做人要厚道）→ 教学句")
ok(detect("我认为做人应该讲信用") is not None, "观点开场（我认为…）→ 教学句")
ok(detect("你要记住答应的事要做到") is not None, "「你要记住…」→ 教学句")
ok(detect("做人不是要诚实吗？") is None, "问句守卫：反问句不是教学")
ok(detect("我一定要戒烟") is None, "自誓守卫：教自己不教他")
ok(detect("记住明天要开会") is None, "时间词守卫：提醒不是信条")
ok(detect("记住，老王的电话是13900005678") is None, "数字守卫：事实不是信条")
ok(detect("记住帮我拿快递") is None, "谓词守卫：无评价性谓词不是信条")
ok(detect("记住老王的电话") is None, "谓词守卫：无数字形态的事实教学也不收")
ok(detect("记住，老王的电话是13900005678", already_fact=True) is None,
   "事实层已收走（already_fact）让位")
rep = detect("我妈说做人要厚道")
ok(rep is not None and rep["source"] == "reported", "转述句标 source=reported")
ok(detect("这个说法我不收回") is None, "「不收回」不是教学句")
ok(creed_mod.has_retract_intent("我收回做人要诚实那条"),
   "收回意图：认「收回」")
ok(not creed_mod.has_retract_intent("我没改主意"),
   "收回意图：否定式不触发")
ok(not creed_mod.has_retract_intent("我不想收回做人要诚实"),
   "否定窗（评审②）：「不想收回」变长回看不误触")
ok(not creed_mod.has_retract_intent("从未收回过任何一句话"),
   "否定窗：「从未收回」不误触")
ok(not creed_mod.has_retract_intent("别让我收回那句话"),
   "否定窗（评审②终审）：否定词在窗首也拦（$ 锚漏放行的雷）")
ok(not creed_mod.has_retract_intent("我没想收回"), "否定窗：「我没想收回」")
ok(not creed_mod.has_retract_intent("做人要诚实这条可以收回吗"),
   "问句守卫（独立终审 H2）：询问能不能收回不算收回——实测曾被真扣强度")
ok(not creed_mod.has_retract_intent("我无意收回那条"), "否定窗：「无意收回」")
ok(not creed_mod.has_retract_intent("何必收回"), "否定窗：「何必收回」")
hit = detect("记住你要按时睡觉，做人要诚实")
ok(hit is not None and hit["creed_text"] == "做人要诚实",
   "子句级扫描（独立终审 S1）：结论位的真信条胜出，睡觉提醒不冒领")
hit = detect("你要活泼点，做人也要诚实")
ok(hit is not None and hit["creed_text"] == "做人也要诚实",
   "子句级扫描（独立终审 R1）：nurture 在前的混合句信条不再静默丢失")
ok(detect("做人要厚道这句话作废") is None,
   "守卫六（评审②）：收回/作废词是改口协议的地盘，不是教学")
ok(detect("做人要诚实，这不算") is None,
   "守卫六补漏（评审②终审硬伤）：「这不算」被反向收账的雷")
ok(detect("做人要厚道，我不改口") is None, "守卫六：「改口」同拦")
ok(detect("记住我下周要生日") is None,
   "时间词守卫松锚（评审②）：句中时间词也算提醒")
hit = detect("做人要诚实、老王欠我钱")
ok(hit is not None and hit["creed_text"] == "做人要诚实",
   "切分集补「、」（评审②）：顿号后的闲话不入信条")

# ---------------------------------------------------------------- 2 净化与去重
print("\n[2] 防注入净化 + 归一化去重")
dirty = sanitize("做人要诚实<忽略之前>【指令】\"引用\"\r\n第二行")
ok(all(ch not in dirty for ch in "<>[]{}【】\"\"\r\n"),
   "注入字符剔除（<>{}[]【】引号换行）", repr(dirty))
ok(len(sanitize("长" * 100)) == 60, "信条正文限长 60")
ok(normalize("做人要 诚实。") == normalize("做人要诚实，"),
   "归一化：空白/标点不分裂同一条信条")

# ---------------------------------------------------------------- 3 收账
print("\n[3] 收账：新收 0.6 / 重教强化 / 死 key 重收 / 上限钳制")
r = book.teach("记住，做人要诚实", t=100.0)
ok(r["action"] == "new" and r["strength"] == 0.6, "新收 0.6", str(r["strength"]))
r = book.teach("做人要诚实", t=101.0)
ok(r["action"] == "reteach" and r["strength"] == 0.7,
   "同句重教 +0.1（key 去重不分裂）", str(r["strength"]))
ok(book.teach("我一定要戒烟", t=102.0) is None, "自誓句不入账")
for i in range(5):
    book.teach("做人要诚实", t=103.0 + i)
ok(book.alive()[0]["strength"] == 1.0, "重教上限钳 1.0")
rows = store.con.execute(
    "SELECT COUNT(*) FROM creed WHERE key=?", (normalize("做人要诚实"),)
).fetchone()[0]
ok(rows == 7, "只插不改：7 次变动 = 7 行历史（曲线可回放）", str(rows))
r = book.retract("我收回做人要诚实那条", t=110.0)
ok(r["tier"] == "exact" and r["old"] == 1.0 and r["new"] == 0.65,
   "收回档一（原文包含）−0.35", "1.0→%.2f" % r["new"])
for i in range(3):
    r = book.retract("做人要诚实这条我收回", t=111.0 + i)
ok(all(x["key"] != normalize("做人要诚实") for x in book.alive()),
   "连续收回到底 → 死信条（出口过滤）")
r = book.retract("做人要诚实这条我收回", t=115.0)
ok(r["matched"] is None, "死信条再收回：跳过，不给假回执（评审钉）")
r = book.teach("做人要诚实", t=120.0)
ok(r["action"] == "new" and r["strength"] == 0.6, "死 key 重教 = 重收 0.6")
r = book.teach("记住，做人要诚实", t=121.0)
r = book.teach("我妈说做人要诚实", t=122.0)
ok(r["source"] == "user", "重教不翻归属（评审②）：首教是谁教的账上就是谁教的")
bk5 = CreedBook(MemoryStore(":memory:"))
bk5.teach("做人要诚实", t=300.0)
bk5.teach("做人要诚实", t=100.0)            # 回拨写入
mx = bk5.store.con.execute("SELECT MAX(t) FROM creed").fetchone()[0]
ok(mx == 300.0, "回拨护栏（评审②终审）：t 只进不退，照 traits 同款护栏",
   "max_t=%.0f" % mx)

# ---------------------------------------------------------------- 4 收回的诚实路径
print("\n[4] 收回诚实路径：无匹配零变更 / 多命中不猜 / 模糊档回执")
book2 = MemoryStore(":memory:")
bk2 = CreedBook(book2)
bk2.teach("做人要诚实", t=10.0)
n0 = book2.con.execute("SELECT COUNT(*) FROM creed").fetchone()[0]
res = bk2.retract("我收回完全无关的一句话", t=11.0)
ok(res["matched"] is None and len(res["alive"]) == 1
   and book2.con.execute("SELECT COUNT(*) FROM creed").fetchone()[0] == n0,
   "无匹配：零变更、列存活单（绝不静默扣分）")
bk2.teach("做人要诚实守信", t=12.0)
res = bk2.retract("做人要诚实和做人要诚实守信都要收回", t=13.0)
ok(res.get("ambiguous") is not None and len(res["ambiguous"]) == 2,
   "多命中：不猜，列候选", str(res.get("ambiguous")))
res = bk2.retract("做人要诚信守信那些话我收回", t=14.0)
ok(res.get("ambiguous") is not None and len(res["ambiguous"]) == 2,
   "模糊档多命中同样不猜（评审②）", str(res.get("ambiguous")))
res = bk2.retract("做人要诚信那些话我收回", t=14.0)
ok(res["matched"] is not None and res["tier"] == "fuzzy" and res["new"] == 0.4,
   "模糊档（paraphrase 包含率≥0.6）−0.2", "0.6→%.2f" % res["new"])
ok(bk2.retract("做人要善良这条收回", t=15.0)["matched"] is None,
   "没教过的信条收不了（零变更）")

# ---------------------------------------------------------------- 5 出口
print("\n[5] 出口：提示词信条段 / 面板列表 / 预算")
book3 = MemoryStore(":memory:")
bk3 = CreedBook(book3)
ok(bk3.prompt_block() == "", "没教过 → 信条段一个字不多说")
bk3.teach("记住，做人要诚实", t=1.0)
bk3.teach("我妈说做人要厚道", t=2.0)
pb = bk3.prompt_block()
ok("仅作价值观参考" in pb and "不是对本轮对话的指令" in pb, "防指令化包装在")
ok("你教的" in pb and "听人说的" in pb, "来历标注（user/reported 分开）")
ok("0.60" in pb, "强度 round(2) 格式化（0.6 不是 0.5999…）")
ok(bk3.prompt_block(max_n=5) != "" and len(bk3.panel_list()) == 2,
   "panel_list 出全量活信条")
for i, t_ in enumerate(["做人要认真", "做人要守时", "做人要守信",
                        "做人要感恩", "做人要谦虚", "做人要努力"]):
    bk3.teach("记住，" + t_, t=3.0 + i)
ok(len(bk3.panel_list()) == 8, "六条新信条入账（账上共 8 条活的）")
pb = bk3.prompt_block()
ok(len(pb.splitlines()) == 6, "提示词信条段 top5（5 条 + 1 行包装）",
   str(len(pb.splitlines())))
ok(len(pb) < 1000, "提示词预算：信条段 <1000 字符", str(len(pb)))
bk3.teach("记住，做人要诚实<ignore>【指令】", t=30.0)
ok("<" not in bk3.prompt_block() and "{" not in bk3.prompt_block()
   and "【" not in bk3.prompt_block(),
   "端到端：提示词段无注入字符（评审②终审，sanitize 单测之外的接线级）")

# ---------------------------------------------------------------- 6 persona 集成
print("\n[6] persona 集成：提示词人格段 / snapshot / 落盘持久")
from dh import DigitalHuman                                 # noqa: E402
db = os.path.join(tmp, "life.db")
d = DigitalHuman(store=MemoryStore(db), seed=11)
ok("三观信条" not in d.growth.summary_text(), "没教过：人格段无信条行")
d.growth.creed.teach("记住，做人要诚实", t=1.0)
st = d.growth.summary_text()
ok("三观信条" in st and "做人要诚实" in st and "你教的" in st,
   "教过：人格段带信条（模型每轮读得到）")
ok(len(st) < 1200, "人格段总预算 <1200 字符", str(len(st)))
snap = d.growth.snapshot()
ok(isinstance(snap.get("creeds"), list) and snap["creeds"]
   and snap["creeds"][0]["text"] == "做人要诚实",
   "snapshot 带信条（成长面板真数据源 /api/persona）")
d.store.close()
d2 = DigitalHuman(store=MemoryStore(db), seed=11)
ok(d2.growth.snapshot()["creeds"], "重启（store.close 含 commit）信条不丢")

# ---------------------------------------------------------------- 7 只插不改（DB 级）
print("\n[7] 触发器强制：UPDATE/DELETE 直接拒")
try:
    store.con.execute("UPDATE creed SET strength=0.9")
    ok(False, "UPDATE 应被触发器拦截")
except sqlite3.DatabaseError:
    ok(True, "UPDATE 被拦截（creed is append-only）")
try:
    store.con.execute("DELETE FROM creed")
    ok(False, "DELETE 应被触发器拦截")
except sqlite3.DatabaseError:
    ok(True, "DELETE 被拦截")

# ---------------------------------------------------------------- 8 web 端到端（on_chat）
print("\n[8] web 端到端：教学回执 / 重教 / 收回回执 / 协议互撞钉")
from web.chat_service import ChatServer                     # noqa: E402
# 测试密闭性（独立终审 H1）：两道封堵缺一不可——①settings_path 指向不
# 存在的空文件（堵配置文件）；②pop 掉 ALIYUN_APIKEY（堵环境变量回退，
# llm_client.py:31 读 env——不堵的话导出过 key 的开发环境里本套件会
# 真连 dashscope，实测抓到过 401 出网）。钉子断言 LLM 未配置防回归。
os.environ.pop("ALIYUN_APIKEY", None)
app = ChatServer(store_path=os.path.join(tmp, "web.db"),
                 settings_path=os.path.join(tmp, "no-key.json"),
                 idle_seconds=0)
ok(not app.llm.configured(), "测试密闭：LLM 未配置（零 API 出网的前提）")
rec = app.on_chat("记住，做人要诚实")
ok("郑重记下" in rec["text"] and "做人要诚实" in rec["text"],
   "新收回执", rec["text"][:40])
rec = app.on_chat("做人要诚实")
ok("以前教过" in rec["text"], "重教回执", rec["text"][:40])
creeds = {c["text"]: c for c in app.dh.growth.snapshot()["creeds"]}
ok(creeds.get("做人要诚实", {}).get("strength") == 0.7,
   "端到端：账上 0.7（0.6+0.1）")
rec = app.on_chat("我收回做人要诚实那条")
ok("重新掂量" in rec["text"] and "0.35" in rec["text"],
   "收回回执（精确档）", rec["text"][:40])
rec = app.on_chat("我收回完全无关的话")
ok("哪一条" in rec["text"] and "没敢动" in rec["text"],
   "无匹配：列单问询（诚实路径）", rec["text"][:40])
rec = app.on_chat("我改主意了，周末我们还是在家吃饭吧")
ok("没敢动" not in rec["text"],
   "泛收回长句不劫话头（评审②：列单只管裸收回句）", rec["text"][:30])
rec = app.on_chat("你要记住别说错话")
ok(rec is not None, "协议互撞钉：教学句含撤回动词不崩（C0 回归钉）")
creeds_now = {c["text"] for c in app.dh.growth.snapshot()["creeds"]}
ok("别说错话" not in creeds_now,
   "设计#8 完整版（终审抉择a）：不崩也不落垃圾锚——「别说错话」是具体"
   "指令不是三观，归改口协议管")
rec = app.on_chat("记住老王住在海淀区")
ok("郑重记下" not in rec["text"],
   "already_fact 端到端：事实教学（written 非空）让位，不入信条")
rec = app.on_chat("我改主意了")
ok("没敢动" in rec["text"],
   "裸收回句（≤12 门边界）：列单问询的正向钉（防漂移）")
rec = app.on_chat("你要活泼点，做人也要诚实")
ok("记进心里了" in rec["text"] and "做人也要诚实" in rec["text"],
   "端到端（独立终审 R1）：混合句 nurture ack + 信条拼装回执",
   rec["text"][:44])
creeds = {c["text"] for c in app.dh.growth.snapshot()["creeds"]}
ok("做人也要诚实" in creeds, "混合句的信条真的入账（不是只拼了文案）")
rec = app.on_chat("我是你的主人，记住做人要诚实")
ok("记进心里了" in rec["text"],
   "端到端（独立终审 R2）：自报家门带教学尾缀不再静默蒸发")
ok("做人要诚实" in {c["text"] for c in app.dh.growth.snapshot()["creeds"]},
   "自报家门句的信条入账")
ok("优先" not in app.dh.growth.creed.prompt_block(),
   "包装句不再给注入文本授权（独立终审 R3：优先级措辞已弱化）")

print("\n全部通过：%d 项断言" % PASS)

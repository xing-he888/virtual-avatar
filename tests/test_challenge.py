# -*- coding: utf-8 -*-
"""独立个体机制（质疑门 / 拒绝的谎言 / 转述降级）的检验。

背景（2026-11-16 用户裁决「不需要无条件相信我，我想要一个单独的个体」）：
被推翻的根深蒂固信念不能无声替换——挂起 challenged 行，等用户说「确定」
才翻转。2026-11-16 审查实测出四处必现缺陷，本文件逐条钉死：

  发现 1  deny 路径遗留 valid_to=NULL → 被拒绝的谎言永久污染时间旅行
  发现 2  force_new/revive 绕过留悬挂 challenged 行 + 脏 pending
  发现 3  前端修正面板 correct() 用 force_new=True（这条路是对的，要保住）
  发现 4  无主语修正绕过 hear 和挑战门，静默直改
  附带    chat 层质疑话术的 % 格式化参数不匹配 → 必现 TypeError
  附带    记忆块（A 路+B 路）把 challenged/rejected 端成事实

纯离线（ChatServer 必须桩掉 llm，绝不真调模型）。
运行：.venv/bin/python tests/test_challenge.py
"""
import os
import sys
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

PASS = 0


def ok(cond, name, extra=""):
    global PASS
    assert cond, "FAIL: %s %s" % (name, extra)
    PASS += 1
    print("  ✓ %s %s" % (name, extra))


from dh.memory.store import MemoryStore                          # noqa: E402
from dh.memory.writer import Writer                              # noqa: E402
from dh.memory import embed as embed_mod                         # noqa: E402

_HASH_FN, _ = embed_mod.make_embed_fn(prefer_model=False)


def obs(store, t, said="说了一句话", entity=None, rel=1):
    return store.add_obs(t, "told", "text", said, entity=entity,
                         source="用户", rel=rel)


def entrenched(store, t0, entity="老王", predicate="电话",
               value="13900005678", times=2):
    """把一条信念弄成根深蒂固：同一说法被提 ≥need 次（mention 按事件聚合
    计数才是强化——直接 write_fact 不产生 mention，挑战门不会触发）。"""
    w = Writer(store, embed_fn=_HASH_FN)
    said = "%s的%s是%s" % (entity, predicate, value)
    for i in range(times):
        w.hear(said, t0 + i * 60.0, "用户")
    store.commit()
    return store.active_values(entity, predicate)[0]["fact_id"]


def rows(store, entity, predicate):
    return [(r["fact_id"], r["value"], r["status"], r["valid_to"])
            for r in store.con.execute(
                "SELECT fact_id,value,status,valid_to FROM fact "
                "WHERE entity=? AND predicate=? ORDER BY fact_id",
                (entity, predicate)).fetchall()]


# ---------------------------------------------------------------- 1 生命周期
print("\n[1] 挑战生命周期：挂起 → 确认翻转 / 否认作废")
s1 = MemoryStore()
t0 = 1700000000.0
fid_o1 = entrenched(s1, t0)
fid, action = s1.write_fact("老王", "电话", "13911112222", t0 + 120,
                            obs(s1, t0 + 120), rel=1, conf=0.95,
                            challenge_ok=True)
s1.commit()
ok(action == "challenged", "根深蒂固的信念被推翻 → 挂起挑战", "(%s)" % action)
ok([x["value"] for x in s1.active_values("老王", "电话")] == ["13900005678"],
   "挂起期间 active 仍只有旧值（新说法不算数）")
pend = s1.challenge_pending()
ok(pend is not None and pend["new"] == fid and pend["old"] != fid,
   "pending_challenge 指向新旧两行", str(pend))

s1.challenge_resolve(True)
s1.commit()
ok([x["value"] for x in s1.active_values("老王", "电话")] == ["13911112222"],
   "确认 → 新说法转正")
ok([v["value"] for v in s1.value_at("老王", "电话", t0 + 121)] == ["13911112222"],
   "时间旅行：确认后该时刻是新值")

# ---------------------------------------------------------------- 发现 1
print("\n[2] 发现 1：被否认的说法必须作废且不污染时间旅行")
s2 = MemoryStore()
entrenched(s2, t0)
fid2, _ = s2.write_fact("老王", "电话", "13911112222", t0 + 120,
                        obs(s2, t0 + 120), rel=1, conf=0.95, challenge_ok=True)
s2.commit()
s2.challenge_resolve(False)
s2.commit()
row = s2.fact_row(fid2)
ok(row["status"] == "rejected",
   "否认 → status=rejected（不是 retracted：改口语义会污染回答层）",
   str(row["status"]))
ok(row["valid_to"] is not None,
   "否认 → valid_to 必须落（旧版留 NULL，谎话在任意时刻都可见）", str(row["valid_to"]))
ok([v["value"] for v in s2.value_at("老王", "电话", t0 + 121)] == ["13900005678"],
   "时间旅行只剩旧值（旧版同时返回旧值+谎话）")
ok(s2.retracted_values("老王", "电话", t0) == [],
   "被拒绝的说法不进 retracted 列表（回答层不许当「你的更正」端出去）")

# ---------------------------------------------------------------- 发现 2
print("\n[3] 发现 2：force_new 不再留悬挂 challenged 行 + 脏 pending")
s3 = MemoryStore()
entrenched(s3, t0)
s3.write_fact("老王", "电话", "13911112222", t0 + 120, obs(s3, t0 + 120),
              rel=1, conf=0.95, challenge_ok=True)
s3.commit()
ok(s3.challenge_pending() is not None, "先挂起一个挑战")
s3.write_fact("老王", "电话", "13922223333", t0 + 130, obs(s3, t0 + 130),
              rel=1, conf=0.95, force_new=True)
s3.commit()
rr = rows(s3, "老王", "电话")
ok(not any(r[2] == "challenged" for r in rr),
   "force_new 后不留悬挂 challenged 行", str(rr))
ok(s3.challenge_pending() is None, "force_new 后 pending 被清（旧版指向已 superseded 行）")
ok([x["value"] for x in s3.active_values("老王", "电话")] == ["13922223333"],
   "单值谓词只有一个 active（旧版留两个）")

print("\n[4] 反复骗：只有最后一个待确认，之前的全部作废")
s4 = MemoryStore()
entrenched(s4, t0)
for i, val in enumerate(("13911110000", "13922220000", "13933330000")):
    s4.write_fact("老王", "电话", val, t0 + 120 + i * 10,
                  obs(s4, t0 + 120 + i * 10), rel=1, conf=0.95,
                  challenge_ok=True)
    s4.commit()
ok([r[2] for r in rows(s4, "老王", "电话")][1:] == ["rejected", "rejected",
                                                   "challenged"],
   "前两次 rejected、最后一次 challenged", str(rows(s4, "老王", "电话")))
ok([v["value"] for v in s4.value_at("老王", "电话", t0 + 200)] == ["13900005678"],
   "时间旅行只有旧值，三个谎话一个都不留")

# ---------------------------------------------------------------- 隔离与旁路
print("\n[5] 多值谓词 / 跨实体 / 非本人来源")
s5 = MemoryStore()
entrenched(s5, t0)
s5.write_fact("老王", "电话", "13911112222", t0 + 120, obs(s5, t0 + 120),
              rel=1, conf=0.95, challenge_ok=True)
s5.write_fact("小李", "电话", "13800000000", t0 + 130, obs(s5, t0 + 130),
              rel=1, conf=0.95, challenge_ok=True)
s5.commit()
ok(s5.challenge_pending()["old"] == 1,
   "跨实体不串（pending 仍指老王那条）", str(s5.challenge_pending()))
s5.write_fact("老王", "电话", "13977778888", t0 + 140, obs(s5, t0 + 140),
              rel=1, conf=0.95, challenge_ok=False)
s5.commit()
ok([x["value"] for x in s5.active_values("老王", "电话")] == ["13977778888"],
   "challenge_ok=False（非本人来源）正确绕过质疑门")

# ---------------------------------------------------------------- 发现 4 + 硬伤
print("\n[6] chat 层：质疑话术不崩 + 确认/否认闭环 + 无主语修正")
from web.chat_service import ChatServer                          # noqa: E402


class _StubLLM:
    """强制离线：不桩掉会真调模型（2026-11-14 烧网关照门的教训）。"""

    def configured(self):
        return False

    def chat(self, *a, **k):
        return ""


tmp = tempfile.mkdtemp()
app = ChatServer(store_path=os.path.join(tmp, "c.db"), idle_seconds=0)
app.llm = _StubLLM()
dh = app.dh
now = time.time()

dh.writer.hear("老王的电话是13900005678", now, "用户")
dh.writer.hear("老王的电话是13900005678", now + 60, "用户")
dh.store.commit()
fid_old = dh.store.active_values("老王", "电话")[0]["fact_id"]
app.history = [dict(role="user", text="老王电话多少", t=0),
               dict(role="xiaoxing", text="13900005678", t=0)]
app.last_cited = [fid_old]
# 发现 4：句子里没有主语，靠锚点补位，仍必须走质疑门
r1 = app.on_chat("不对，是13977778888")
ok(isinstance(r1, dict) and "确定" in r1.get("text", ""),
   "无主语修正 → 质疑话术（旧版静默直改）", (r1 or {}).get("text", "")[:20])
ok(r1.get("doubt") is True, "doubt 标记透出到回复 dict")
ok([x["value"] for x in dh.store.active_values("老王", "电话")] == ["13900005678"],
   "未经确认前旧值不动")
ok(dh.store.challenge_pending() is not None, "pending 已挂起")
r2 = app.on_chat("确定")
ok("13977778888" in r2.get("text", ""), "说「确定」→ 确认话术", r2["text"][:24])
ok([x["value"] for x in dh.store.active_values("老王", "电话")] == ["13977778888"],
   "确认后新值转正")

# 第二次（带主语，走 hear）——真实对话里用户通常会把主体说出来，
# hear 落 obs+mention 才是让新值也变成「根深蒂固」的路径
app.history.append(dict(role="user", text="老王电话多少", t=0))
app.history.append(dict(role="xiaoxing", text="老王电话是13977778888", t=0))
app.last_cited = [dh.store.active_values("老王", "电话")[0]["fact_id"]]
r_ = app.on_chat("不对，老王的电话是13800009999")
ok(dh.store.challenge_pending() is not None, "第二次挑战挂起",
   (r_ or {}).get("text", "")[:24])
r3 = app.on_chat("不改")
ok("我不算了" in r3.get("text", "") or "不动" in r3.get("text", ""),
   "说「不改」→ 否认话术（并报出保留下来的旧值）", r3["text"][:24])
ok([x["value"] for x in dh.store.active_values("老王", "电话")] == ["13977778888"],
   "否认后仍是上一版真值")
ok(dh.store.challenge_pending() is None, "否认后 pending 清空")

print("\n[7] 过期：10 分钟没回应自动作废")
app.history.append(dict(role="user", text="老王电话多少", t=0))
app.history.append(dict(role="xiaoxing", text="老王电话是13977778888", t=0))
app.last_cited = [dh.store.active_values("老王", "电话")[0]["fact_id"]]
app.on_chat("不对，老王的电话是13900001111")
pend = dh.store.challenge_pending()
ok(pend is not None, "先挂起")
dh.store.set_meta("pending_challenge", repr(dict(pend, t=time.time() - 700)))
dead = dh.store.challenge_pending()
app._challenge_confirm("随便聊点别的")
ok(dh.store.challenge_pending() is None, "过期后 pending 被清")
row_exp = dh.store.fact_row(dead["new"])
ok(row_exp["status"] == "rejected" and row_exp["valid_to"] is not None,
   "过期 → rejected + valid_to（与否认同语义）",
   "%s/%s" % (row_exp["status"], row_exp["valid_to"]))

# ---------------------------------------------------------------- 机制二
print("\n[8] 机制二：听来的第三方事实降级 L2")
tmp2 = tempfile.mkdtemp()
app2 = ChatServer(store_path=os.path.join(tmp2, "m.db"), idle_seconds=0)
app2.llm = _StubLLM()
dh2 = app2.dh
dh2.writer.hear("老王的电话是13900005678", now, "用户")
dh2.store.commit()
r = dh2.store.con.execute(
    "SELECT value,status,rel FROM fact WHERE entity='老王' AND predicate='电话'"
).fetchone()
ok(r["rel"] == 2, "第三方转述落 L2「听说」（不是亲历 L1）", str(r["rel"]))
ok(r["status"] == "active", "降级不影响落库")

# ---------------------------------------------------------------- 记忆块
print("\n[9] 记忆块不端未采信的说法（A 路 + B 路）")
from dh.context import collect_context, render_memory_block      # noqa: E402
dh2.writer.hear("老王的电话是13900005678", now + 60, "用户")
dh2.store.commit()
dh2.store.write_fact("老王", "电话", "13911112222", time.time(),
                     dh2.store.add_obs(time.time(), "told", "text",
                                       "老王电话13911112222",
                                       source="用户", rel=1),
                     rel=1, conf=0.95, challenge_ok=True)
dh2.store.commit()
ok(dh2.store.challenge_pending() is not None, "挑战已挂起")
blk = render_memory_block(dh2, collect_context(dh2, "老王电话多少"))
ok("13911112222" not in blk,
   "记忆块不含 challenged 说法（旧版 B 路把谎话端成【已失效】）",
   blk.strip()[:60])
dh2.store.challenge_resolve(False)
dh2.store.commit()
blk2 = render_memory_block(dh2, collect_context(dh2, "老王电话多少"))
ok("13911112222" not in blk2,
   "记忆块不含 rejected 说法（否认后也不许回潮）", blk2.strip()[:60])

print("\n[10] 慢路径提示词的分歧段（模型必须知道这话存疑）")
# 重新挂起一个分歧
app.history.append(dict(role="user", text="老王电话多少", t=0))
app.history.append(dict(role="xiaoxing", text="老王电话是13900002222", t=0))
app.last_cited = [dh.store.active_values("老王", "电话")[0]["fact_id"]]
app.on_chat("不对，老王的电话是13955556666")
ok(dh.store.challenge_pending() is not None, "分歧挂起")
seg = app._divergence_note()
ok("【记忆分歧】" in seg and "13955556666" not in seg and "确定" in seg,
   "分歧段带旧值、带确认要求、不含未采信的新值", seg.strip()[:34])
pend = dh.store.challenge_pending()
dh.store.set_meta("pending_challenge", repr(dict(pend, t=time.time() - 120)))
ok(app._divergence_note() != "",
   "两分钟内分歧仍在提示词里（早先只给 60 秒，空窗期随口一句「是的」"
   "就会把谎话确认成真值——探针 p5 实测）")
dh.store.set_meta("pending_challenge",
                  repr(dict(pend, t=time.time() - app.CHALLENGE_TTL - 10)))
ok(app._divergence_note() == "",
   "超过存续期（CHALLENGE_TTL）不再注入提示词")
dh.store.set_meta("pending_challenge", "")
ok(app._divergence_note() == "", "没有分歧时返回空串（调用方直接 += 不会炸）")

# ---------------------------------------------------------------- 发现 3
print("\n[11] 识海与头栏口径一致 + 缓存跟随状态迁移")
# 挑战的三种收尾全是状态迁移、行数不变——缓存若只看行数会停在旧图上
tmp3 = tempfile.mkdtemp()
app3 = ChatServer(store_path=os.path.join(tmp3, "g.db"), idle_seconds=0)
app3.llm = _StubLLM()


class _StubWithMask(_StubLLM):
    def masked(self):
        return dict(base="", model="", ready=False)


app3.llm = _StubWithMask()
dh3 = app3.dh
w3 = Writer(dh3.store, embed_fn=_HASH_FN)
w3.hear("老王的电话是13900005678", now, "用户")
w3.hear("老王的电话是13900005678", now + 60, "用户")
dh3.store.commit()


def snap():
    st = app3.state()
    g = app3.display_graph()
    return (st["n_facts"], len([x for x in g["nodes"] if x["kind"] == "fact"]),
            g["version"])


a = snap()
dh3.store.write_fact("老王", "电话", "13911112222", time.time(),
                     dh3.store.add_obs(time.time(), "told", "text",
                                       "老王电话13911112222",
                                       source="用户", rel=1),
                     rel=1, conf=0.95, challenge_ok=True)
dh3.store.commit()
b = snap()
ok(a[0] == b[0] and a[1] == b[1],
   "挂起行既不计账也不出星（头栏与星图同口径）", str(a) + "→" + str(b))
ok(a[2] != b[2], "挂起让 version 变（前端知道图要重画）", str(a[2]) + "→" + str(b[2]))
dh3.store.challenge_resolve(True)
dh3.store.commit()
c = snap()
ok(c[0] == c[1] == b[0] + 1,
   "确认后头栏与星图同步 +1（旧值变暗星，总量不减）", str(c))
ok(b[2] != c[2], "确认让 version 变（旧版状态迁移算不出新版本号）",
   str(b[2]) + "→" + str(c[2]))
# 第二次挑战：新值要先被复述两次才轮到「根深蒂固」——直接 write_fact 不产生
# mention，挑战门根本不开（这正是 [6] 里踩过的同一个语义）。走 hear 才是
# 真实路径，顺带验证「听两遍的事实也得过质疑门」。
w3.hear("老王的电话是13900009999", now + 120, "用户")
w3.hear("老王的电话是13900009999", now + 180, "用户")
dh3.store.commit()
dh3.store.write_fact("老王", "电话", "13900009999", now + 200,
                     dh3.store.add_obs(now + 200, "told", "text",
                                       "老王电话13900009999",
                                       source="用户", rel=1),
                     rel=1, conf=0.95, challenge_ok=True)
dh3.store.commit()
ok(dh3.store.challenge_pending() is not None, "第二次挑战已挂起")
d = snap()
dh3.store.challenge_resolve(False)
dh3.store.commit()
e = snap()
ok(c[2] != d[2] != e[2], "挂起/否认两个迁移版本号都不同",
   "%s %s %s" % (c[2], d[2], e[2]))
ok(e[0] == e[1] == c[0], "否认后账与星都回到上一态", str(e))
app3.shutdown()

print("\n[12] 发现 3：修正面板 correct() 必须仍能直接改（用户明说要改）")
app2.last_cited = []
fid_panel = dh2.store.active_values("老王", "电话")[0]["fact_id"]
app2.correct(fid_panel, value="13900002222")
ok([x["value"] for x in dh2.store.active_values("老王", "电话")] == ["13900002222"],
   "面板修正不经挑战、直接生效（这条路是对的，别被质疑门误伤）")
ok(dh2.store.challenge_pending() is None, "面板修正不产生挂起")

print("\n[13] 否认/确认必须整句匹配（转述句里的字面命中不许裁决）")
print("    教训：search(\"不改|不要改|别改\") 命中「他这人就是不改脾气，我劝了")
print("    好几次了」——一条毫不相关的闲聊把挂起的分歧否掉了（探针 p5 实测）")
s13 = MemoryStore()
entrenched(s13, t0)
s13.write_fact("老王", "电话", "13911112222", t0 + 120, obs(s13, t0 + 120),
               rel=1, conf=0.95, challenge_ok=True)
s13.commit()
# 直接用 ChatServer 的裁决函数（纯正则逻辑，不需要真模型）
tmp13 = tempfile.mkdtemp()
app13 = ChatServer(store_path=os.path.join(tmp13, "t.db"), idle_seconds=0)
app13.llm = _StubLLM()
dh13 = app13.dh
dh13.store.con.execute("INSERT INTO fact(entity,predicate,value,valid_from,"
                       "valid_to,status,src_obs,rel,conf,written_t,confirmed_t) "
                       "VALUES('老王','电话','13900005678',?,NULL,'active',?,1,"
                       "0.95,?,?)", (t0, obs(dh13.store, t0), t0, t0))
dh13.store.commit()
dh13.store.write_fact("老王", "电话", "13911112222", time.time(),
                      obs(dh13.store, time.time()), rel=1, conf=0.95,
                      challenge_ok=True)
dh13.store.commit()
ok(app13._challenge_confirm("他这人就是不改脾气，我劝了好几次了") is None,
   "转述句「不改脾气」不触发否认（旧版 search 误杀）")
ok(dh13.store.challenge_pending() is not None, "挂起的分歧还在")
ok(app13._challenge_confirm("我们明天几点见？是的") is None,
   "句中出现「是的」但不是整句确认 → 不裁决")
ok(dh13.store.challenge_pending() is not None, "分歧仍待裁决")
ok(app13._challenge_confirm("确定") is not None, "整句「确定」才裁决")
ok(dh13.store.challenge_pending() is None, "裁决后 pending 清空")
app13.shutdown()

print("\n[14] 多槽 pending：骗了别人不许把上一笔静默判死")
print("    教训（探针 p7）：骗老王电话后再骗小李职务，老王那条 pending 被覆盖、")
print("    谎言直接被 rejected，用户连问都没被问过")
s14 = MemoryStore()
entrenched(s14, t0, "老王", "电话", "13900005678")
s14.write_fact("小李", "职务", "科长", 1.0, obs(s14, 1.0), rel=1, conf=0.95)
s14.commit()
ok(s14.write_fact("老王", "电话", "13911112222", t0 + 120,
                  obs(s14, t0 + 120), rel=1, conf=0.95,
                  challenge_ok=True)[1] == "challenged", "老王电话分歧已挂起")
ok(s14.write_fact("小李", "职务", "处长", t0 + 130,
                  obs(s14, t0 + 130), rel=1, conf=0.95,
                  challenge_ok=True)[1] == "challenged", "小李职务分歧也挂起")
ok(len(s14.challenge_pendings()) == 2, "两条分歧并存（旧版只留一个槽）",
   str(len(s14.challenge_pendings())))
ok(s14.fact_row(3)["status"] == "challenged",
   "老王那条没被跨槽位写入判死", str(s14.fact_row(3)["status"]))
ok(s14.challenge_pending("老王", "电话") is not None, "按槽位查得到老王那条")
old14 = s14.challenge_pending("小李", "职务")["old"]
s14.challenge_resolve(True, new_id=s14.challenge_pending("小李", "职务")["new"])
s14.commit()
ok([x["value"] for x in s14.active_values("小李", "职务")] == ["处长"],
   "裁决小李那条 → 小李转正")
ok(s14.fact_row(old14)["status"] == "superseded", "小李旧值被顶掉")
ok(len(s14.challenge_pendings()) == 1, "老王那条裁决还在原地等",
   str(len(s14.challenge_pendings())))
ok([x["value"] for x in s14.active_values("老王", "电话")] == ["13900005678"],
   "老王仍是旧值（没被顺带确认，也没被作废）")

print("\n[15] 确认名单有上限（O(n) 无界会拖慢每次写入）")
s15 = MemoryStore()
ok(s15._CONFIRMED_CAP == 200, "名单上限 200 条")
for i in range(1, 261):
    s15._mark_confirmed(i)
ok(len(s15._confirmed_facts()) == 200, "超过上限只保留 200 条",
   str(len(s15._confirmed_facts())))
ok(260 in s15._confirmed_facts() and 1 not in s15._confirmed_facts(),
   "保留的是最近的（老的掉出窗口）")
s15._mark_confirmed(260)
ok(s15._confirmed_facts()[-1] == 260 and len(s15._confirmed_facts()) == 200,
   "重复确认不重复入名单")

print("\n[16] 悬空的 challenged 行会被回收（pending 丢了也不能永远悬着）")
s16 = MemoryStore()
entrenched(s16, t0)
fid16, _ = s16.write_fact("老王", "电话", "13911112222", t0 + 120,
                          obs(s16, t0 + 120), rel=1, conf=0.95,
                          challenge_ok=True)
s16.commit()
ok(s16.fact_row(fid16)["status"] == "challenged", "先挂起")
s16.set_meta("pending_challenge", "")       # 模拟 meta 被外部清空/损坏
s16.write_fact("老王", "电话", "13900005678", t0 + 200, obs(s16, t0 + 200),
               rel=1, conf=0.95)
s16.commit()
ok(s16.fact_row(fid16)["status"] == "rejected",
   "挂起记录没了 → 悬空行按「没被采信」回收",
   str(s16.fact_row(fid16)["status"]))
ok(s16.fact_row(fid16)["valid_to"] == s16.fact_row(fid16)["valid_from"],
   "回收后 valid_to=valid_from（从未生效过）")

print("\n[17] 确认话术不许把整句当值（口语里会重复一遍主体和谓词）")
tmp17 = tempfile.mkdtemp()
app17 = ChatServer(store_path=os.path.join(tmp17, "v.db"), idle_seconds=0)
app17.llm = _StubLLM()
dh17 = app17.dh
dh17.store.write_fact("小李", "职务", "科长", 1.0,
                      dh17.store.add_obs(1.0, "told", "text", "小李职务科长",
                                         source="用户", rel=1),
                      rel=1, conf=0.95)
dh17.store.commit()
app17.history = [dict(role="user", text="小李职务", t=0),
                 dict(role="xiaoxing", text="科长", t=0)]
app17.last_cited = [dh17.store.active_values("小李", "职务")[0]["fact_id"]]
app17.on_chat("不对，小李的职务是处长")
r17 = app17.on_chat("确定")
ok("小李的职务是处长" in r17.get("text", "")
   and r17["text"].count("小李的职务") == 1,
   "确认话术只念一次主体谓词（旧版「小李的职务是小李的职务是处长」）",
   r17["text"][:30])
ok([x["value"] for x in dh17.store.active_values("小李", "职务")] == ["处长"],
   "落库的值只留「处长」（不是整句）",
   str([x["value"] for x in dh17.store.active_values("小李", "职务")]))
app17.shutdown()

app.shutdown()
app2.shutdown()
print("\n全部通过：%d 项断言" % PASS)

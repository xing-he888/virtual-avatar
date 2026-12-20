# -*- coding: utf-8 -*-
"""存储层：一个 SQLite 文件 + 一块 numpy 矩阵。

五个区不是「短期/中期/长期」，是按「能不能改、谁改、改多快」划分 [STORE §1]：
    obs        原始观测   物理禁止改（触发器锁死）
    fact       事实       一行 = 一个值的一段有效期（双时态），只加新行不删旧行
    event/mention/slot    同一件事的牌子 + 说法 + 格子
    self_narr  自我叙事   极少，几乎不改
    vec        向量       BLOB，检索时整块读进内存暴力扫
    calib      遗忘常数   会话级一个数，只插不改

性能预期（本机实测口径 [STORE §5]）：点查微秒级、写几十万条/秒、
20 万条向量暴力扫 5-17 ms —— 所以不引入任何向量库/图库/缓存。
"""
import ast
import os
import sqlite3
import struct
import threading
import time

import numpy as np

from .. import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_link(
  obs_id INTEGER NOT NULL REFERENCES obs(obs_id),
  person TEXT NOT NULL, topic TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(obs_id,person,topic,kind,value)
);

CREATE TABLE IF NOT EXISTS obs(
  obs_id   INTEGER PRIMARY KEY,
  t        REAL NOT NULL,
  entity   TEXT,
  kind     TEXT NOT NULL,      -- perceive / told / infer / self
  channel  TEXT NOT NULL,      -- camera / mic / text / api
  source   TEXT,               -- 谁说的 / 哪个摄像头（只是属性，不是图节点 [GRAPH §10.1]）
  rel      INTEGER NOT NULL,   -- 来源分级 L0..L4
  seg_bnd  REAL NOT NULL DEFAULT 0,   -- 是否为一段对话的开头（>30min 空隙）
  valence  REAL,               -- 写入时评价出的效价（情节记忆的情绪标签 [DESIGN §2]）
  payload  TEXT,
  salience REAL NOT NULL DEFAULT 0.15 -- 情绪编码强度 gate∈[0,1]，中性=EMO_SAL_BASE
);
CREATE TRIGGER IF NOT EXISTS obs_no_update BEFORE UPDATE ON obs
BEGIN SELECT RAISE(ABORT, 'obs is append-only'); END;
CREATE TRIGGER IF NOT EXISTS obs_no_delete BEFORE DELETE ON obs
BEGIN SELECT RAISE(ABORT, 'obs is append-only'); END;
CREATE INDEX IF NOT EXISTS ix_obs_t ON obs(t);

CREATE TABLE IF NOT EXISTS pred(
  predicate TEXT PRIMARY KEY,
  multi     INTEGER NOT NULL DEFAULT 0,   -- 1=多值并存, 0=单值互斥
  unit      TEXT
);

CREATE TABLE IF NOT EXISTS fact(
  fact_id   INTEGER PRIMARY KEY,
  entity    TEXT NOT NULL,
  predicate TEXT NOT NULL,
  value     TEXT NOT NULL,
  valid_from REAL NOT NULL,
  valid_to   REAL,              -- NULL = 仍然有效
  status    TEXT NOT NULL,      -- active / superseded / retracted / challenged / rejected
  src_obs   INTEGER NOT NULL REFERENCES obs(obs_id),
  rel       INTEGER NOT NULL,
  conf      REAL NOT NULL,
  written_t REAL NOT NULL,
  confirmed_t REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_fact_ep ON fact(entity, predicate, status);
CREATE INDEX IF NOT EXISTS ix_fact_val ON fact(entity, predicate, value);

CREATE TABLE IF NOT EXISTS event(
  event_id INTEGER PRIMARY KEY,
  label    TEXT NOT NULL,
  key      TEXT,               -- 主体|谓词（自动聚类的键）
  t_start  REAL, t_end REAL,
  created_t REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS mention(
  mention_id INTEGER PRIMARY KEY,
  event_id   INTEGER NOT NULL REFERENCES event(event_id),
  obs_id     INTEGER NOT NULL REFERENCES obs(obs_id),
  text       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS slot(
  mention_id INTEGER NOT NULL REFERENCES mention(mention_id),
  name  TEXT NOT NULL,
  value TEXT NOT NULL,
  PRIMARY KEY(mention_id, name)
);

CREATE TABLE IF NOT EXISTS vec(
  kind   TEXT NOT NULL,     -- fact / mention / obs
  row_id INTEGER NOT NULL,
  dim    INTEGER NOT NULL,
  v      BLOB NOT NULL,
  model  TEXT NOT NULL DEFAULT 'hash256',   -- 是哪个模型算的；不同模型余弦不可比
  PRIMARY KEY(kind, row_id)
);

CREATE TABLE IF NOT EXISTS self_narr(
  id INTEGER PRIMARY KEY,
  claim TEXT NOT NULL,
  weight REAL NOT NULL,
  updated_t REAL NOT NULL,
  gen INTEGER NOT NULL DEFAULT 0   -- 人设卡世代：换卡/撕卡即换代，旧结论一键失效
);

-- 标定表：只插不改，读的时候取 fitted_t 最新的一行 [STORE §6]
CREATE TABLE IF NOT EXISTS calib(
  id INTEGER PRIMARY KEY,
  scope TEXT NOT NULL,
  key   TEXT NOT NULL,
  k     TEXT NOT NULL,
  v     REAL NOT NULL,
  note  TEXT,
  fitted_t REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_calib ON calib(scope, key, k, fitted_t);

-- 三观信条账本（成长层第四本账）：只插不改，读时每 key 取最新行。
-- 为什么不塞 calib：calib.v 是 REAL NOT NULL 装不下信条正文，note 列已被
-- traits 当行类型标签用（traits.py:96-97，test_growth 靠 note='regress'
-- 计数）。信条 = 用户明示教的话（user）/ 转述他人（reported）／自己的
-- 领悟（experience，阶段二才有写入方）。strength∈[0,1] = 信到什么程度；
-- 0 = 死信条（出口过滤、收回跳过、重教即重收）。每次变动插新行 → 信条
-- 也有可回放的曲线。锁 UPDATE/DELETE 用触发器（信条是用户自由文本、还要
-- 做强度扣减，误改破坏面比 calib 大——obs 同款强制，calib 的君子协定不够）。
CREATE TABLE IF NOT EXISTS creed(
  id INTEGER PRIMARY KEY,
  key TEXT NOT NULL,            -- 归一化文本（NFKC+去首尾标点+空白折叠）：去重键
  text TEXT NOT NULL,           -- 信条原文（净化后 ≤60 字单行）
  strength REAL NOT NULL,       -- 信的程度 ∈[0,1]
  source TEXT NOT NULL,         -- user / reported / experience
  note TEXT,                    -- 本次变动说明（new/reteach/retract:档位）
  t REAL NOT NULL
);
CREATE TRIGGER IF NOT EXISTS creed_no_update BEFORE UPDATE ON creed
BEGIN SELECT RAISE(ABORT, 'creed is append-only'); END;
CREATE TRIGGER IF NOT EXISTS creed_no_delete BEFORE DELETE ON creed
BEGIN SELECT RAISE(ABORT, 'creed is append-only'); END;
CREATE INDEX IF NOT EXISTS ix_creed_key ON creed(key, t);

-- 调教账本（成长层第五本账）：只插不改，读时每 key 取最新行。
-- 为什么不塞 calib：calib.v 是 REAL NOT NULL，只能装一个数；一条调教指令
-- 同时携带「五维增量 + 行为面偏置 + 说话风格条目」，必须有个 JSON 载荷列。
-- 为什么不塞 creed：creed.strength 的语义是「信到什么程度」，directive 的
-- strength 是「生效量」且要按面/维度分解，两者出口用法完全不同
-- （creed 进价值观段，directive 进特质层 + 行为面 + 措辞段）。
-- key = 归一化原文 = 去重键（同一句话重说 = restate，强度上调）；
-- (scope,target) = 作用对象，多条不同 key 命中同一对象时叠加而非互顶。
-- state 承载「用户意志」（active/retired/expired/superseded），
-- strength 承载「生效量」——两个正交事实，不能合并成 0：到期≠撤销，
-- 面板分组/回执/能否续期三处都不一样。
-- 每次变动插新行 → 调教也有可回放的曲线（何时改的、改前是什么）。
-- 锁 UPDATE/DELETE 用触发器：本表直接驱动 traits.update 的入参与提示词
-- 注入位，误改破坏面比 creed 更大。
CREATE TABLE IF NOT EXISTS directive(
  id INTEGER PRIMARY KEY,
  key TEXT NOT NULL,            -- 归一化原文（NFKC+去空白+去首尾标点）：去重键
  text TEXT NOT NULL,           -- 用户原话（sanitize 后 ≤80 字单行），回执/面板还原用
  payload TEXT NOT NULL,        -- 结构化载荷 JSON：
                                --   {"deltas":{"E":0.08},"faces":{"talkativeness":0.05},
                                --    "styles":["多用短句"],"creed":"做人要诚实"}
                                -- 解析器输出原样存，读侧不重新解析原文
  scope TEXT NOT NULL,          -- 主导作用域：trait / face / style / creed / mixed
  target TEXT NOT NULL,         -- 归一化作用对象：O|C|E|A|N /
                                --   talkativeness|patience|breadth|directness|focus|mood /
                                --   style / creed / *
  strength REAL NOT NULL,       -- 生效强度 ∈[0,1]；0 = 本条不生效（retired/expired）
  source TEXT NOT NULL,         -- user（手打）/ user_edit（面板改）/ system / expire（到期写入）
  note TEXT,                    -- new/restate/amend/retract:<档位>/expire/supersede:<新key>
  t REAL NOT NULL,              -- 变动时刻（墙钟秒）
  state TEXT NOT NULL,          -- active / retired / expired / superseded（本行声明的处置）
  expires_t REAL                -- 到期墙钟秒；NULL = 永久
);
CREATE TRIGGER IF NOT EXISTS directive_no_update BEFORE UPDATE ON directive
BEGIN SELECT RAISE(ABORT, 'directive is append-only'); END;
CREATE TRIGGER IF NOT EXISTS directive_no_delete BEFORE DELETE ON directive
BEGIN SELECT RAISE(ABORT, 'directive is append-only'); END;
CREATE INDEX IF NOT EXISTS ix_directive_key ON directive(key, t);
CREATE INDEX IF NOT EXISTS ix_directive_scope ON directive(scope, target, t);
CREATE INDEX IF NOT EXISTS ix_directive_live ON directive(state, t);

-- 别名词典：LLM 抽取发现的新实体回写到这里，正则快路下次直接命中
CREATE TABLE IF NOT EXISTS alias(
  name  TEXT PRIMARY KEY,
  canon TEXT NOT NULL
);

-- 值别名：写入侧等价裁决（dh/memory/equiv.py）发现的「同一事实的另一种说法」。
-- 记的是 (实体,谓词,表面形式)->规范值，下次同表面形式直接命中，不再算余弦。
-- 只增不改；事实层的值字段永远是规范值，表面形式只活在这里和 obs 原文里。
CREATE TABLE IF NOT EXISTS value_alias(
  entity    TEXT NOT NULL,
  predicate TEXT NOT NULL,
  surface   TEXT NOT NULL,
  canonical TEXT NOT NULL,
  learned_t REAL NOT NULL,
  PRIMARY KEY(entity, predicate, surface)
);

-- 谓词问法线索：问句路由器（dh/memory/qroute.py）的 L1 教材。
-- source='seed' 是出厂种子（bootstrap），source='llm' 是 L2 解析成功后
-- 回填的自学问法——表自己生长，零人工。向量进 vec 表 kind='pred_hint'。
CREATE TABLE IF NOT EXISTS pred_hint(
  hint_id   INTEGER PRIMARY KEY,
  predicate TEXT NOT NULL,
  question  TEXT NOT NULL,
  source    TEXT NOT NULL DEFAULT 'llm',
  learned_t REAL NOT NULL,
  UNIQUE(predicate, question)
);

-- 元信息：属主（正在对话的那个人）等。属主是代词消解的锚——
-- 说话人句子里的「我」确定性地指属主，不靠 LLM 自觉
CREATE TABLE IF NOT EXISTS meta(
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- 激活图的持久部分 [GRAPH §6]；运行时读成 CSR，不碰 SQLite
CREATE TABLE IF NOT EXISTS node(
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL,          -- entity / fact / obs / event
  label TEXT NOT NULL,
  t REAL,
  salience REAL DEFAULT 0.5,
  ref_table TEXT,
  ref_id INTEGER
);
CREATE TABLE IF NOT EXISTS edge(
  a INTEGER NOT NULL,
  b INTEGER NOT NULL,
  kind TEXT NOT NULL,          -- link / share / sim
  w REAL NOT NULL,
  src TEXT,                    -- 来源只是边上的属性 [GRAPH §10.1]
  PRIMARY KEY(a, b, kind)
);

CREATE TABLE IF NOT EXISTS qa_log(
  qa_id INTEGER PRIMARY KEY,
  q TEXT NOT NULL,
  t REAL NOT NULL,
  outcome TEXT NOT NULL        -- ok / wrong / abstain
);
"""


class MemoryStore:
    """数字人的全部持久状态。一个文件，五个区。"""

    def __init__(self, path=":memory:"):
        # 记住库路径：视图类文件（data/persona.md）要按「这个库是不是真的
        # 落盘库」决定写不写，内存库不能去覆盖磁盘上的真值视图
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        # check_same_thread=False：网页服务是多线程的，访问用 self.lock 串行化
        #（单用户聊天页，粗粒度 RLock 足够）
        self.lock = threading.RLock()
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row      # 允许按列名取，避免位置索引踩坑
        self.con.execute("PRAGMA journal_mode=WAL")
        # WAL 默认攒 4MB 才自动合并——进程被强杀时未合并的帧可能丢。
        # 降到 64 页（256KB）+ commit 后主动 checkpoint，重启零丢失
        self.con.execute("PRAGMA wal_autocheckpoint=64")
        self.con.execute("PRAGMA synchronous=NORMAL")
        self.con.executescript(SCHEMA)
        self._migrate()
        self._fts = True
        try:
            self.con.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS obs_fts USING fts5("
                "payload, content='obs', content_rowid='obs_id')")
        except sqlite3.OperationalError:
            self._fts = False        # 没有 FTS5 就靠全表扫，不挡功能
        # 向量索引（Chroma）。只对落盘库启用——内存库每次都是新的，
        # 建索引的固定开销（HNSW 落盘 + 加载）比暴力扫还贵
        self._vecindex = None
        self._dominant_model = None
        self._vec_rows = {}          # kind -> 行数缓存（写一次就失效）
        # kind -> {row_id: (vec, model)}，待入索引。用 dict 而不是 list：
        # 同一事实会被反复提及（write_fact 返回同一个 fact_id），list 会把
        # 同一行攒成几十份，1800 轮后 pending 有 1679 条但唯一行只有 22 行
        self._pending = {}

    # ------------------------------------------------ 迁移
    def _migrate(self):
        """老库补列。SQLite 没有 ADD COLUMN IF NOT EXISTS，只能先查 pragma。

        vec.model：嵌入模型标识。老库全按 hash256 记（那时候只有哈希嵌入），
        换模型后 load_matrix 会按 model 过滤，混着算余弦等于算噪声。
        obs.salience：情绪编码强度（[DESIGN §4.3] 情节门控）。老库全按中性
        点位 EMO_SAL_BASE=0.15 记——读出侧杠杆以它为中心，老行不受影响。
        """
        cols = {r["name"] for r in self.con.execute("PRAGMA table_info(vec)")}
        if "model" not in cols:
            self.con.execute(
                "ALTER TABLE vec ADD COLUMN model TEXT NOT NULL DEFAULT 'hash256'")
            self.con.commit()
        cols = {r["name"] for r in self.con.execute("PRAGMA table_info(obs)")}
        if "salience" not in cols:
            self.con.execute(
                "ALTER TABLE obs ADD COLUMN salience REAL NOT NULL DEFAULT 0.15")
            self.con.commit()
        # self_narr.gen：人设卡世代号。用户 2026-12-01 裁决——「换人设卡时
        # 自我认知应该清零，然后跟着新卡重新长」。实现方式是**换代而非删除**：
        # 贴卡/撕卡把 meta `self_narr_gen` +1，旧世代的行全部留在库里（成长层
        # 历史不撒谎，可审计），但 self_narrs() 只返回当前世代，于是面板、提示
        # 词「自我认知：」段、persona.md、c3 冲突门同时看不见旧结论。
        # 老库全按 0 记，与 meta 缺省值一致，升级后行为不变。
        cols = {r["name"] for r in self.con.execute("PRAGMA table_info(self_narr)")}
        if "gen" not in cols:
            self.con.execute(
                "ALTER TABLE self_narr ADD COLUMN gen INTEGER NOT NULL DEFAULT 0")
            self.con.commit()

    # ------------------------------------------------ 观测
    def add_obs(self, t, kind, channel, payload, entity=None, source=None,
                rel=2, seg_bnd=0.0, valence=None, salience=None):
        """salience：情绪编码强度 ∈[0,1]（右脑 gate 落点）。

        不传时取中性点位 config.EMO_SAL_BASE（0.15）——所有杠杆以它为
        中心，不传即「中性行为与未接线前一致」。它不决定行存不存在——
        obs 追加锁死，一句经历永远留底；它决定这段情节「记得多深」：
        检索入场增益 + 遗忘减速（retrieve._pool_emo）、塑形权重
        （limbic.persona.shape）、游移回味偏好（core/offline）。"""
        cur = self.con.execute(
            "INSERT INTO obs(t,entity,kind,channel,source,rel,seg_bnd,valence,"
            "payload,salience) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (t, entity, kind, channel, source, int(rel), float(seg_bnd),
             None if valence is None else float(valence), payload,
             float(min(1.0, max(0.0, config.EMO_SAL_BASE if salience is None
                                else salience)))))
        oid = cur.lastrowid
        if self._fts and payload:
            self.con.execute("INSERT INTO obs_fts(rowid,payload) VALUES(?,?)", (oid, payload))
        return oid

    def obs_count(self):
        return self.con.execute("SELECT COUNT(*) FROM obs").fetchone()[0]

    # ------------------------------------------------ 谓词
    def declare_pred(self, predicate, multi=0, unit=None):
        self.con.execute(
            "INSERT INTO pred(predicate,multi,unit) VALUES(?,?,?) "
            "ON CONFLICT(predicate) DO NOTHING", (predicate, int(multi), unit))

    def is_multi(self, predicate):
        row = self.con.execute("SELECT multi FROM pred WHERE predicate=?",
                               (predicate,)).fetchone()
        return bool(row[0]) if row else False

    # ------------------------------------------------ 事实写入
    def write_fact(self, entity, predicate, value, t, obs_id, rel=2, conf=0.9,
                   force_new=False, revive_ok=False, challenge_ok=False):
        """写一条事实。规则 [STORE §2 + 第六阶段传旧话处理]：

        单值谓词：写新的、关掉旧的（status=superseded，不删）。
        多值谓词：写新的、旧的留着（两行同时 active）。
        重复提到同一个值：
          - 该值仍 active      -> 只更新 confirmed_t（告警位，不进权重）
          - 该值已失效         -> 默认只更新旧行的 confirmed_t，**不复活**——
                                  对话里复述旧值十有八九是传旧话（世界 2.7% 的
                                  轮次；φ/back 分析：真实世界不会随便翻回旧值）。
                                  例外：本人亲口宣布变更（revive_ok，如「我换号了」）
                                  且文本带变更信号 -> 复活为新行。
        返回 (fact_id, action)，action ∈ new / confirm / confirm_old / revive /
        challenged（根深蒂固的信念被推翻，落挂起行等用户裁决）。
        """
        multi = self.is_multi(predicate)
        revived = False
        # 孤儿 challenged 行回收：状态是 challenged，但 pending 里已经没有对应
        # 项（meta 被外部清空/损坏）。挂起记录没了就永远裁决不了，这行会卡在
        # 「任何时刻都不是事实」的悬空态，还会让同值重写命中 confirm_old 直接
        # 返回——既不挂起也不转正（2026-11-16 探针 p8 实测）。按「没被采信」
        # 回收成 rejected，valid_to=valid_from 表示从未生效。
        orphan = self.con.execute(
            "SELECT fact_id FROM fact WHERE entity=? AND predicate=? "
            "AND status='challenged'", (entity, predicate)).fetchall()
        if orphan:
            live = {p.get("new") for p in self._pending_list()}
            for r in orphan:
                if r["fact_id"] not in live:
                    self.con.execute(
                        "UPDATE fact SET status='rejected', valid_to=valid_from "
                        "WHERE fact_id=?", (r["fact_id"],))
        same = self.con.execute(
            "SELECT fact_id,status FROM fact WHERE entity=? AND predicate=? AND value=? "
            "ORDER BY fact_id DESC LIMIT 1", (entity, predicate, value)).fetchone()
        if same is not None:
            fid, st = same
            if st == "active":
                # 还生效的值被再提：只动 confirmed_t（告警位），force_new 也不加行
                self.con.execute("UPDATE fact SET confirmed_t=? WHERE fact_id=?", (t, fid))
                return fid, "confirm"
            if force_new and revive_ok:
                revived = True                          # 本人宣布改回来 -> 落到插入
            else:
                # 传旧话：复述失效值不复活
                self.con.execute("UPDATE fact SET confirmed_t=? WHERE fact_id=?", (t, fid))
                return fid, "confirm_old"
        if not multi:
            old = self.con.execute(
                "SELECT fact_id,value,src_obs,conf,written_t FROM fact "
                "WHERE entity=? AND predicate=? AND status='active' LIMIT 1",
                (entity, predicate)).fetchone()
            # 同一槽位上还有未决分歧，而这次写入不再受质疑门约束
            # （force_new / revive_ok / 非本人的话 / 复述同一个值）：
            # 先把那个槽位的分歧封存，绝不留一条悬挂的 challenged 行和脏 pending
            # （2026-11-16 探针 p2-A 实测：force_new 后 rows 出现
            # 1 superseded + 2 challenged 悬挂 + 3 active，pending 还指着
            # 已被 superseded 的 1，确认一次会翻到一条不存在的旧值上）。
            pend = self.challenge_pending(entity, predicate)
            if pend is not None:
                unguarded = (force_new or revive_ok or not challenge_ok
                             or (old is not None and old["value"] == value))
                if unguarded:
                    self.challenge_resolve(False, new_id=pend.get("new"))
            if (old is not None and challenge_ok and not force_new
                    and not revive_ok and old["value"] != value
                    and self._old_entrenched(old, t)):
                # 独立个体机制一（2026-11-15 用户裁决「不需要无条件相信我」）：
                # 根深蒂固的信念不秒改——新值以 challenged 状态落行（查询层
                # status='active' 看不见它），旧值保持 active；用户说「确定」
                # 才翻转（challenge_resolve），否认/过期 → 新值 rejected。
                # force_new（「换成/改成」明确变更动词）与本人复活不走此门。
                # 只管本槽位：别的槽位上还挂着没裁决的分歧，绝不能被这次
                # 无关写入静默判死（2026-11-16 探针 p7 实测：骗老王电话后
                # 再骗小李职务，老王那条 pending 被覆盖、谎言直接被 rejected，
                # 用户连问都没被问过）。
                stale = self.challenge_pending(entity, predicate)
                if stale is not None:
                    self.challenge_resolve(False, new_id=stale.get("new"))
                cur = self.con.execute(
                    "INSERT INTO fact(entity,predicate,value,valid_from,valid_to,"
                    "status,src_obs,rel,conf,written_t,confirmed_t) "
                    "VALUES(?,?,?,?,NULL,'challenged',?,?,?,?,?)",
                    (entity, predicate, value, t, obs_id, int(rel), float(conf), t, t))
                self._set_pending_list(self._pending_list() + [dict(
                    new=cur.lastrowid, old=old["fact_id"], t=t,
                    entity=entity, predicate=predicate)])
                return cur.lastrowid, "challenged"
            self.con.execute(
                "UPDATE fact SET status='superseded', valid_to=? "
                "WHERE entity=? AND predicate=? AND status='active'", (t, entity, predicate))
        cur = self.con.execute(
            "INSERT INTO fact(entity,predicate,value,valid_from,valid_to,status,"
            "src_obs,rel,conf,written_t,confirmed_t) VALUES(?,?,?,?,NULL,'active',?,?,?,?,?)",
            (entity, predicate, value, t, obs_id, int(rel), float(conf), t, t))
        # revive 与 new 落同样的行，但动作名分开——「复活的旧值」和「全新值」
        # 在调用方（确认回复/诊断）不是一个语义（docstring 一直这么写，代码此前没兑现）
        return cur.lastrowid, "revive" if revived else "new"

    # ------------------------------------------------ 事实查询
    # 确认名单上限：超过这个条数只保留最近的一批。名单在 _old_entrenched
    # 里每次单值写入都要查一次，早先版本无上限、每次 ast.literal_eval 全量
    # 解析，300 条后单次 0.24 ms（2026-11-16 探针 p5 实测），是 O(n) 的。
    _CONFIRMED_CAP = 200

    def _confirmed_facts(self):
        """用户明确裁决「确定」过的事实名单（挑战确认的留痕，最近 200 条）。"""
        memo = getattr(self, "_confirmed_memo", None)
        if memo is not None:
            return memo
        raw = self.get_meta("challenge_confirmed")
        out = ()
        if raw:
            try:
                v = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                v = ()
            if isinstance(v, (list, tuple)):
                out = tuple(int(x) for x in v if isinstance(x, int))
        self._confirmed_memo = out
        return out

    def _mark_confirmed(self, fact_id):
        """记下「用户亲自确认过」这条。追加写尾 = 最近确认的排在最后，
        超出上限时掐掉最老的——名单只用来判「这条是不是他拍过板」，
        老到掉出 200 条之外的信念早已被 mention/时间那几路判成根深蒂固。"""
        lst = [x for x in self._confirmed_facts() if x != int(fact_id)]
        lst.append(int(fact_id))
        if len(lst) > self._CONFIRMED_CAP:
            lst = lst[-self._CONFIRMED_CAP:]
        self.set_meta("challenge_confirmed", repr(lst))
        self._confirmed_memo = tuple(lst)   # 写在 set_meta 之后：它会清缓存

    def _old_entrenched(self, old, t):
        """旧信念是否根深蒂固（写入层挑战判定，独立个体机制一）：这条信念
        所在的事件被提及 ≥need 次（重复提起=强化——mention 挂在各次发言的
        obs 上，按事件聚合才是强化次数），或存在 ≥1 天且高置信。
        need 随信任浮动（机制三）：信任低 → 1 次就算；信任极高 → 3 次起。"""
        tr = self.calib_latest("growth", "trust", "toward_user")
        tr = 0.6 if tr is None else float(tr)
        need = 1 if tr < 0.4 else (3 if tr > 0.75 else 2)
        ev = self.con.execute("SELECT event_id FROM mention WHERE obs_id=? LIMIT 1",
                              (old["src_obs"],)).fetchone()
        m = (self.con.execute("SELECT COUNT(*) FROM mention WHERE event_id=?",
                              (ev["event_id"],)).fetchone()[0] if ev else 0)
        if m >= need:
            return True
        age = float(t) - old["written_t"]
        if age >= 86400 and (old["conf"] or 0) >= 0.85:
            return True
        # 用户明确裁决过「确定」的事实（challenge_confirmed 名单）：这是他
        # 亲自拍的板，比任何重复次数都重。确认走的是 challenge_resolve，
        # 那里不产生新的 obs（新行早就落好了），所以只能靠这张名单记住——
        # 否则「确认过的值」会变成最脆弱的一条：下一句话就把它顶掉
        # （2026-11-16 测试 test_challenge [11] 实测）。
        if old["fact_id"] in self._confirmed_facts():
            return True
        # 用户亲口纠正/确认过的事实（obs.channel='correct'）天然根深蒂固：
        # 这条信念是被「明说」立起来的，不能比闲聊两句话还轻。此前只看
        # mention 聚合，而修正落行用的是 channel='correct' 的 obs——它不
        # 产生 mention（hear 抽不到主语就构不成事件），于是「确认过一次的
        # 事实」反而成了最容易被下一句谎话顶掉的那条（2026-11-16 测试
        # test_challenge [6] 实测：确认后再骗，挑战门不开，静默改掉）。
        src = self.con.execute("SELECT channel FROM obs WHERE obs_id=?",
                               (old["src_obs"],)).fetchone()
        return src is not None and src["channel"] == "correct"

    # ------------------------------------------------ 未决分歧（多槽）
    def _pending_list(self):
        """所有挂起的记忆分歧（一个槽位最多一条）。旧格式是单个 dict，
        这里兼容读取——升级后第一次写入会把它规整成列表。"""
        memo = getattr(self, "_pending_memo", None)
        if memo is not None:
            return memo
        raw = self.get_meta("pending_challenge")
        out = []
        if raw:
            try:
                v = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                v = None
            if isinstance(v, dict):
                out = [v]
            elif isinstance(v, (list, tuple)):
                out = [dict(x) for x in v if isinstance(x, dict)]
        self._pending_memo = out
        return out

    def _set_pending_list(self, lst):
        lst = [dict(x) for x in lst if isinstance(x, dict)]
        self.set_meta("pending_challenge", repr(lst))
        self._pending_memo = lst            # 写在 set_meta 之后：它会清缓存

    def _pending_slot(self, p):
        """(entity, predicate) of a pending entry. 旧格式没存槽位，回查 fact。"""
        if p.get("entity") and p.get("predicate"):
            return (p["entity"], p["predicate"])
        row = self.con.execute("SELECT entity,predicate FROM fact WHERE fact_id=?",
                               (p.get("new"),)).fetchone()
        return (row["entity"], row["predicate"]) if row is not None else (None, None)

    def challenge_pendings(self):
        """所有挂起的记忆分歧（列表，按挂起先后）。过期清理在调用方做。"""
        return [dict(p) for p in self._pending_list()]

    def challenge_pending(self, entity=None, predicate=None):
        """挂起的记忆分歧 dict(new,old,t[,entity,predicate]) 或 None。
        不带参数返回**最近**一次挂起（提示词/质疑话术都针对它）；
        带 entity/predicate 则只找那个槽位的未决分歧。"""
        lst = self._pending_list()
        if entity is None and predicate is None:
            return dict(lst[-1]) if lst else None
        for p in reversed(lst):
            e, pr = self._pending_slot(p)
            if e == entity and pr == predicate:
                return dict(p)
        return None

    def challenge_resolve(self, confirm, new_id=None):
        """裁决一条挂起的记忆分歧（独立个体机制一）。
        new_id 指定裁决哪一条；省略则裁决最近挂起的那条。
        确认 → 新值转正（active）、旧值 superseded；
        否认/过期 → 新值 rejected（原话留底、valid_to 落在分歧时刻）、
        旧值保持 active。
        返回 dict(entity,predicate,old,new) 或 None（无此挂起）。"""
        lst = self._pending_list()
        if not lst:
            return None
        idx = len(lst) - 1
        if new_id is not None:
            idx = next((i for i, p in enumerate(lst)
                        if p.get("new") == new_id), -1)
            if idx < 0:
                return None
        ch = lst[idx]
        # 先摘掉这一条再动行：中途失败也不会留下裁决不掉的档
        self._set_pending_list([p for i, p in enumerate(lst) if i != idx])
        new = self.con.execute("SELECT entity,predicate,value FROM fact "
                               "WHERE fact_id=?", (ch["new"],)).fetchone()
        old = self.con.execute("SELECT value FROM fact "
                               "WHERE fact_id=?", (ch["old"],)).fetchone()
        if new is None or old is None:
            return None
        if confirm:
            self.con.execute("UPDATE fact SET status='superseded', valid_to=? "
                             "WHERE fact_id=?", (float(ch["t"]), ch["old"]))
            self.con.execute("UPDATE fact SET status='active', valid_to=NULL "
                             "WHERE fact_id=?", (ch["new"],))
            self._mark_confirmed(ch["new"])
        else:
            # denied/expired：这条说法从未被采信，也从未成为「历史事实」——
            # status 用 rejected（不是 retracted：retracted 是**本人改口**的
            # 语义，回答层会把它当「记着你的更正」端出去，被否认的谎言混进
            # 去就是给用户看错东西）。valid_to 必须落，否则 value_at 的时间
            # 区间永远命中它，一次没被相信的谎话会永远留在任意时刻的历史里
            # （2026-11-16 探针 p1 实测）。
            self.con.execute("UPDATE fact SET status='rejected', valid_to=? "
                             "WHERE fact_id=?", (float(ch["t"]), ch["new"]))
        return dict(entity=new["entity"], predicate=new["predicate"],
                    old=old["value"], new=new["value"])

    def active_values(self, entity, predicate, asof=None):
        """当前生效的值。多值谓词可能多行；单值谓词最多一行。"""
        cond = "AND valid_from<=?" if asof is not None else ""
        args = [entity, predicate] + ([asof] if asof is not None else [])
        return self.con.execute(
            "SELECT fact_id,value,valid_from,valid_to,rel,conf,src_obs,confirmed_t "
            "FROM fact WHERE entity=? AND predicate=? AND status='active' " + cond +
            " ORDER BY valid_from", args).fetchall()

    def value_at(self, entity, predicate, t):
        """时间旅行：t 那一刻是什么 [STORE §2 问3]。"""
        # challenged（还没裁决）与 rejected（否认/过期）都不是任何时刻的
        # 事实：一个是待确认的说法，一个是没被相信的说法，都不能当历史端出来
        return self.con.execute(
            "SELECT fact_id,value,valid_from,valid_to,status,rel,conf,src_obs "
            "FROM fact WHERE entity=? AND predicate=? AND valid_from<=? "
            "AND (valid_to IS NULL OR valid_to>?) "
            "AND status NOT IN ('challenged','rejected') "
            "ORDER BY valid_from",
            (entity, predicate, t, t)).fetchall()

    def history(self, entity, predicate):
        return self.con.execute(
            "SELECT value,valid_from,COALESCE(valid_to,-1) AS valid_to,status,rel "
            "FROM fact WHERE entity=? AND predicate=? ORDER BY valid_from",
            (entity, predicate)).fetchall()

    def superseded_values(self, entity, predicate):
        return self.con.execute(
            "SELECT value,valid_from,valid_to FROM fact "
            "WHERE entity=? AND predicate=? AND status='superseded' "
            "ORDER BY valid_from DESC", (entity, predicate)).fetchall()

    def retracted_values(self, entity, predicate, since=0.0):
        """本人改口协议（回答层）：已撤回行的旧值，按撤回时间倒序。
        since 过滤撤回时刻（valid_to）——太老的改口不再喂回答层。"""
        return self.con.execute(
            "SELECT value,valid_from,valid_to FROM fact "
            "WHERE entity=? AND predicate=? AND status='retracted' "
            "AND valid_to >= ? ORDER BY valid_to DESC",
            (entity, predicate, since)).fetchall()

    def fact_row(self, fact_id):
        return self.con.execute("SELECT * FROM fact WHERE fact_id=?", (fact_id,)).fetchone()

    def obs_row(self, obs_id):
        return self.con.execute("SELECT * FROM obs WHERE obs_id=?", (obs_id,)).fetchone()

    def fact_count(self):
        return self.con.execute("SELECT COUNT(*) FROM fact").fetchone()[0]

    # ------------------------------------------------ 事件
    def open_event(self, label, t, key=None):
        cur = self.con.execute(
            "INSERT INTO event(label,key,t_start,t_end,created_t) VALUES(?,?,?,NULL,?)",
            (label, key, t, t))
        return cur.lastrowid

    def latest_open_event(self, key, t, window):
        """同 (主体|谓词) 在时间窗内的开放事件；没有就 None。"""
        row = self.con.execute(
            "SELECT event_id,t_start FROM event WHERE key=? AND t_end IS NULL "
            "ORDER BY event_id DESC LIMIT 1", (key,)).fetchone()
        if row and t - row[1] <= window:
            return row[0]
        return None

    def close_event(self, event_id, t_end):
        self.con.execute("UPDATE event SET t_end=? WHERE event_id=?", (t_end, event_id))

    def add_mention(self, event_id, obs_id, text):
        cur = self.con.execute(
            "INSERT INTO mention(event_id,obs_id,text) VALUES(?,?,?)",
            (event_id, obs_id, text))
        return cur.lastrowid

    def add_slot(self, mention_id, name, value):
        self.con.execute(
            "INSERT INTO slot(mention_id,name,value) VALUES(?,?,?) "
            "ON CONFLICT(mention_id,name) DO UPDATE SET value=excluded.value",
            (mention_id, name, value))

    def siblings(self, mention_id):
        """同一块牌子下的其他说法 [STORE §2 问5]。"""
        return self.con.execute(
            "SELECT m2.mention_id,m2.text FROM mention m1 "
            "JOIN mention m2 ON m2.event_id=m1.event_id AND m2.mention_id<>m1.mention_id "
            "WHERE m1.mention_id=?", (mention_id,)).fetchall()

    def event_slots(self, event_id):
        return self.con.execute(
            "SELECT name,COUNT(*) FROM slot WHERE mention_id IN "
            "(SELECT mention_id FROM mention WHERE event_id=?) GROUP BY name",
            (event_id,)).fetchall()

    # ------------------------------------------------ 向量
    def put_vec(self, kind, row_id, vec, model=None):
        """写一条向量。model 记来源——不同模型的余弦不可比，
        换模型时必须整表重算（load_matrix 会按 model 过滤）。"""
        v = np.asarray(vec, dtype=np.float32)
        model = model or "hash256"
        self.con.execute(
            "INSERT INTO vec(kind,row_id,dim,v,model) VALUES(?,?,?,?,?) "
            "ON CONFLICT(kind,row_id) DO UPDATE SET dim=excluded.dim,"
            "v=excluded.v, model=excluded.model",
            (kind, row_id, int(v.size), v.tobytes(), model))
        # **不在这里写 Chroma**。单条 upsert 实测 4.1 ms——摄取 1800 轮
        # 就是 7 秒的纯索引开销，而且这些写发生在对话锁里。
        # 索引是派生物：先只落 SQLite（真值），把新行记进 pending，
        # 检索时由 _flush_pending 成批送，或攒到阈值再送。
        self._vec_rows.pop(kind, None)      # 行数变了，缓存失效
        bucket = self._pending.setdefault(kind, {})
        bucket[int(row_id)] = (v, model)
        # 攒够一批就送。阈值以下留在 pending（检索时 numpy 补扫，
        # 保证"刚说过的话立刻能想起来"），超过就成批入 HNSW
        if len(bucket) >= config.VEC_INDEX_FLUSH_AT:
            self.flush_pending(kind, model=model)

    def load_matrix(self, kind, model=None):
        """整块读出成 (ids, matrix)。矩阵常驻内存，检索时暴力扫 [STORE §4]。

        model=None 时取该 kind 下**出现最多的那个模型**，只读那一批——
        混着读会把 256 维哈希和 512 维 bge 拼进一个矩阵（要么维度崩，
        要么维度正好相同但语义空间不同，余弦全是噪声）。
        """
        if model is None:
            row = self.con.execute(
                "SELECT model FROM vec WHERE kind=? GROUP BY model "
                "ORDER BY COUNT(*) DESC LIMIT 1", (kind,)).fetchone()
            if row is None:
                return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)
            model = row[0]
        rows = self.con.execute(
            "SELECT row_id,dim,v FROM vec WHERE kind=? AND model=? ORDER BY row_id",
            (kind, model)).fetchall()
        if not rows:
            return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)
        dim = rows[0][1]
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r[2], dtype=np.float32, count=dim) for r in rows])
        return ids, mat

    def vec_count(self, kind, model=None):
        """该 kind 有多少条向量。带缓存——检索每轮都要问，不能每次 COUNT(*)。"""
        model = model or self.dominant_model()
        key = (kind, model)
        if key in self._vec_rows:
            return self._vec_rows[key]
        row = self.con.execute(
            "SELECT COUNT(*) FROM vec WHERE kind=? AND model=?",
            (kind, model or "")).fetchone()
        n = int(row[0]) if row else 0
        self._vec_rows[key] = n
        return n

    def pending(self, kind):
        """还没进 Chroma 的增量 [(row_id, vec, model)]。检索时 numpy 补扫。"""
        return [(rid, v, m) for rid, (v, m) in self._pending.get(kind, {}).items()]

    def flush_pending(self, kind=None, model=None):
        """把 pending 成批送进索引。返回送出条数。"""
        ix = self.vecindex(model)
        if ix is None:
            # 索引不可用（内存库 / chroma 初始化失败 / 没有嵌入模型）：
            # pending 永远送不出去，若不封顶会随写入条数无界增长
            # （每条 ~2-3KB 向量）。硬上限 + 丢最老：检索照旧走 numpy
            # 暴力扫（pending() 全量在册），丢掉的只是没进 HNSW 的老条目，
            # 真值仍在 vec 表，索引恢复后 _sync_index 会补齐。
            total = sum(len(b) for b in self._pending.values())
            if total > self.PENDING_HARD_CAP:
                self._drop_oldest_pending(total - self.PENDING_HARD_CAP)
            return 0
        kinds = [kind] if kind else list(self._pending)
        n = 0
        for k in kinds:
            bucket = self._pending.get(k, {})
            rows = [(rid, v) for rid, (v, m) in bucket.items() if m == ix.model]
            if not rows:
                continue
            n += ix.upsert(k, rows)
            for rid, _v in rows:
                bucket.pop(rid, None)
        return n

    PENDING_HARD_CAP = 5000    # 索引不可用时 pending 的总条数上限
                               # （≈ 5000 × 512 维 fp32 ≈ 10MB，可忽略）

    def _drop_oldest_pending(self, n):
        """按 kind 轮转丢最老的 pending 条目（dict 保插入序，pop 首元素即最老）。"""
        dropped = 0
        kinds = [k for k in self._pending if self._pending[k]]
        while dropped < n and kinds:
            for k in list(kinds):
                bucket = self._pending[k]
                bucket.pop(next(iter(bucket)), None)
                dropped += 1
                if not bucket:
                    kinds.remove(k)
                if dropped >= n:
                    break

    def vecindex(self, model=None):
        """当前嵌入模型对应的 Chroma 索引。内存库返回 None（走暴力扫）。"""
        if self.path == ":memory:":
            return None
        model = model or self.dominant_model()
        if model is None:
            return None
        if self._dominant_model is None:
            self._dominant_model = model
        ix = getattr(self, "_vecindex", None)
        if ix is not None and ix.model == model:
            return ix
        from .vecindex import VectorIndex, default_dir
        d = default_dir(self.path)
        if d is None:
            return None
        self._vecindex = VectorIndex(d, model=model)
        return self._vecindex

    def dominant_model(self):
        """库里主用哪个嵌入模型。一个库只用一种，混着算余弦等于算噪声。

        结果缓存：put_vec 每次都要问一遍，不缓存就是每条记忆一次 GROUP BY。
        换模型要重开进程（换模型本来就得整表重算）。
        """
        if self._dominant_model is None:
            row = self.con.execute(
                "SELECT model FROM vec GROUP BY model ORDER BY COUNT(*) DESC LIMIT 1"
            ).fetchone()
            if row:
                self._dominant_model = row[0]
        return self._dominant_model

    def sync_vecindex(self):
        """启动时对齐一次。数量不等就整目录重建索引。"""
        ix = self.vecindex()
        if ix is None:
            return {}
        self.flush_pending()
        return ix.sync(self)

    def vec_models(self, kind):
        """该 kind 下每种模型各有多少条——用来判断要不要重算。"""
        return {r[0]: r[1] for r in self.con.execute(
            "SELECT model,COUNT(*) FROM vec WHERE kind=? GROUP BY model",
            (kind,)).fetchall()}

    # ------------------------------------------------ 自我叙事
    def self_narr_gen(self):
        """当前人设卡世代号（缺省 0）。"""
        try:
            return int(self.get_meta("self_narr_gen") or 0)
        except (TypeError, ValueError):
            return 0

    def self_narr_bump(self):
        """换代：贴卡/撕卡后调用。旧世代的叙事不删（append-only 账），
        只是不再被读到；新世代从空开始，等新卡下的反思/里程碑重新长出来。
        返回新世代号。"""
        gen = self.self_narr_gen() + 1
        self.set_meta("self_narr_gen", gen)
        return gen

    def add_self_narr(self, claim, weight, t, gen=None):
        if gen is None:
            gen = self.self_narr_gen()
        cur = self.con.execute(
            "INSERT INTO self_narr(claim,weight,updated_t,gen) VALUES(?,?,?,?)",
            (claim, weight, t, int(gen)))
        return cur.lastrowid

    def self_narrs(self, gen=None):
        """当前世代（或指定世代）的自我叙事。换代前的旧结论读不到。"""
        if gen is None:
            gen = self.self_narr_gen()
        return self.con.execute(
            "SELECT id,claim,weight,updated_t FROM self_narr WHERE gen=? "
            "ORDER BY weight DESC", (int(gen),)).fetchall()

    # ------------------------------------------------ 别名词典
    def alias_learn(self, name, canon):
        self.con.execute(
            "INSERT INTO alias(name,canon) VALUES(?,?) "
            "ON CONFLICT(name) DO NOTHING", (name, canon))

    def alias_all(self):
        return self.con.execute("SELECT name,canon FROM alias").fetchall()

    # ------------------------------------------------ 值别名（写入侧等价裁决）
    def value_alias_learn(self, entity, predicate, surface, canonical, t=0.0):
        """登记「这个表面形式说的是那个规范值」。surface==canonical 不记。"""
        if surface == canonical or not surface or not canonical:
            return False
        self.con.execute(
            "INSERT INTO value_alias(entity,predicate,surface,canonical,learned_t) "
            "VALUES(?,?,?,?,?) ON CONFLICT(entity,predicate,surface) DO NOTHING",
            (entity, predicate, surface, canonical, float(t)))
        return True

    def value_alias_lookup(self, entity, predicate, surface):
        return self.con.execute(
            "SELECT canonical FROM value_alias "
            "WHERE entity=? AND predicate=? AND surface=?",
            (entity, predicate, surface)).fetchone()

    def confirm_fact(self, fact_id, t):
        """等价确认：只动 confirmed_t 告警位。不加行、不 supersede、不动
        valid_from——语义相同的复述不该在双时态历史里留下一次假变更。"""
        self.con.execute(
            "UPDATE fact SET confirmed_t=? WHERE fact_id=?", (float(t), fact_id))

    # ------------------------------------------------ 谓词问法线索（问句路由）
    def pred_hint_learn(self, predicate, question, t=0.0, source="llm"):
        """登记一条问法线索（幂等：同谓词同问法不重复）。返回 hint_id 或 None。"""
        cur = self.con.execute(
            "INSERT INTO pred_hint(predicate,question,source,learned_t) "
            "VALUES(?,?,?,?) ON CONFLICT(predicate,question) DO NOTHING",
            (predicate, question, source, float(t)))
        return cur.lastrowid if cur.rowcount else None

    def pred_hints_all(self):
        return self.con.execute(
            "SELECT hint_id,predicate,question,source,learned_t FROM pred_hint "
            "ORDER BY hint_id").fetchall()

    # ------------------------------------------------ 元信息（属主等）
    def set_owner(self, name, note=""):
        """登记属主（正在对话的那个人）。写入方用它做「我」的确定性消解。"""
        self.con.execute(
            "INSERT INTO meta(key,value) VALUES('owner',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (name,))
        if note:
            self.con.execute(
                "INSERT INTO meta(key,value) VALUES('owner_note',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (note,))

    def get_owner(self):
        row = self.con.execute("SELECT value FROM meta WHERE key='owner'").fetchone()
        return row["value"] if row else None

    # ------------------------------------------------ 通用元信息
    def set_meta(self, key, value):
        # 两个高频读的键带内存缓存（_old_entrenched 每次单值写入都要查确认
        # 名单，pending 每轮对话都要查）。任何写入都让缓存失效，包括测试里
        # 直接改 meta 篡改时间戳的写法——缓存绝不能比库新。
        if key == "pending_challenge":
            self._pending_memo = None
        elif key == "challenge_confirmed":
            self._confirmed_memo = None
        self.con.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)))

    def get_meta(self, key):
        row = self.con.execute("SELECT value FROM meta WHERE key=?",
                               (key,)).fetchone()
        return row["value"] if row else None

    # ------------------------------------------------ 标定（只插不改）
    def calib_set(self, scope, key, k, v, note=None, fitted_t=0.0):
        self.con.execute(
            "INSERT INTO calib(scope,key,k,v,note,fitted_t) VALUES(?,?,?,?,?,?)",
            (scope, key, k, float(v), note, float(fitted_t)))

    def calib_latest(self, scope, key, k):
        row = self.con.execute(
            "SELECT v FROM calib WHERE scope=? AND key=? AND k=? "
            "ORDER BY fitted_t DESC, id DESC LIMIT 1", (scope, key, k)).fetchone()
        return row[0] if row else None

    def calib_latest_t(self, scope, key, k):
        """某键最新行的 fitted_t（没有历史行返回 None）。给写入侧的
        「时间戳只进不退」护栏用：calib_latest 按 fitted_t DESC 取行，
        回拨时间戳写入的行会被旧行遮蔽，读回旧值（子代理审查 P2-1）。"""
        row = self.con.execute(
            "SELECT fitted_t FROM calib WHERE scope=? AND key=? AND k=? "
            "ORDER BY fitted_t DESC, id DESC LIMIT 1", (scope, key, k)).fetchone()
        return row[0] if row else None

    # ------------------------------------------------ 三观信条（成长层第四本账）
    def creed_insert(self, key, text, strength, source, note="", t=0.0):
        """插一行信条变动。时间戳只进不退（照 traits 写入侧同款护栏）：
        「取每 key 最新行」按 t DESC 裁决，回拨写入会被旧行遮蔽、静默丢失。"""
        prev_t = self.con.execute(
            "SELECT MAX(t) FROM creed WHERE key=?", (key,)).fetchone()[0]
        t_eff = max(float(t), float(prev_t)) if prev_t is not None else float(t)
        self.con.execute(
            "INSERT INTO creed(key,text,strength,source,note,t) "
            "VALUES(?,?,?,?,?,?)",
            (key, text, float(strength), source, note, t_eff))

    def creed_all(self):
        """全部信条的当前态：每 key 取最新行（平局裁决 t DESC, id DESC，
        与 calib_latest 同款口径），按 t DESC 返回（近者优先）。含死信条
        （strength<=0）——出口/收回各自过滤，这里不过滤：账本历史要完整。"""
        rows = self.con.execute(
            "SELECT key,id,text,strength,source,note,t FROM creed "
            "ORDER BY t DESC, id DESC").fetchall()
        seen, out = set(), []
        for r in rows:
            if r["key"] not in seen:
                seen.add(r["key"])
                out.append(r)
        return out

    # ------------------------------------------------ 调教指令（成长层第五本账）
    def directive_insert(self, key, text, payload, scope, target, strength,
                         source, note="", t=0.0, state="active", expires_t=None):
        """插一行调教变动。时间戳只进不退（照 creed/traits 同款护栏）：
        「取每 key 最新行」按 t DESC 裁决，回拨写入会被旧行遮蔽、静默丢失。"""
        prev_t = self.con.execute(
            "SELECT MAX(t) FROM directive WHERE key=?", (key,)).fetchone()[0]
        t_eff = max(float(t), float(prev_t)) if prev_t is not None else float(t)
        cur = self.con.execute(
            "INSERT INTO directive(key,text,payload,scope,target,strength,"
            "source,note,t,state,expires_t) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (key, text, payload, scope, target, float(strength), source,
             note, t_eff, state, expires_t))
        return cur.lastrowid

    def directive_rows(self):
        """全部调教行的当前态：每 key 取最新行（平局裁决 t DESC, id DESC，
        与 calib_latest / creed_all 同款口径），按 t DESC 返回（近者优先）。
        含已收回/已到期/已被取代的行——账本历史要完整，过滤在出口做。"""
        rows = self.con.execute(
            "SELECT id,key,text,payload,scope,target,strength,source,note,t,"
            "state,expires_t FROM directive ORDER BY t DESC, id DESC").fetchall()
        seen, out = set(), []
        for r in rows:
            if r["key"] not in seen:
                seen.add(r["key"])
                out.append(r)
        return out

    def directive_live(self, now=None):
        """当前**真正生效**的调教：state='active' 且 strength>0 且未到期。

        key 是归一化原文（同一句话重说 = restate，不是新指令）。
        expires_t 的判定在**读侧**做——不靠定时器：巩固线程可能几小时
        不醒（idle_seconds 才触发），靠它在读路径写库会把只读快路径变成
        写路径。补写终态行由巩固线程 opportunistically 做。"""
        now = time.time() if now is None else float(now)
        out = []
        for r in self.directive_rows():
            if r["state"] != "active" or r["strength"] <= 0:
                continue
            if r["expires_t"] is not None and r["expires_t"] <= now:
                continue
            out.append(r)
        return out

    # ------------------------------------------------ 图持久层
    def add_node(self, kind, label, t=None, salience=0.5, ref_table=None, ref_id=None):
        cur = self.con.execute(
            "INSERT INTO node(kind,label,t,salience,ref_table,ref_id) VALUES(?,?,?,?,?,?)",
            (kind, label, t, salience, ref_table, ref_id))
        return cur.lastrowid

    def find_node(self, kind, label):
        row = self.con.execute("SELECT id FROM node WHERE kind=? AND label=?",
                               (kind, label)).fetchone()
        return row[0] if row else None

    def node_ref(self, node_id):
        return self.con.execute(
            "SELECT kind,label,ref_table,ref_id FROM node WHERE id=?", (node_id,)).fetchone()

    def add_edge(self, a, b, kind, w, src=None):
        self.con.execute(
            "INSERT INTO edge(a,b,kind,w,src) VALUES(?,?,?,?,?) "
            "ON CONFLICT(a,b,kind) DO UPDATE SET w=MAX(w,excluded.w)",
            (a, b, kind, float(w), src))

    def edges_all(self):
        return self.con.execute("SELECT a,b,kind,w FROM edge").fetchall()

    def node_count(self):
        return self.con.execute("SELECT COUNT(*) FROM node").fetchone()[0]

    # ------------------------------------------------ 问答日志（冲突检测器 c5 用）
    def log_qa(self, q, t, outcome):
        self.con.execute("INSERT INTO qa_log(q,t,outcome) VALUES(?,?,?)", (q, t, outcome))

    def last_wrong_qa(self, q, window=None):
        row = self.con.execute(
            "SELECT outcome FROM qa_log WHERE q=? ORDER BY t DESC LIMIT 1", (q,)).fetchone()
        return row[0] if row else None

    # ------------------------------------------------ 杂
    def commit(self):
        self.con.commit()
        self.con.execute("PRAGMA wal_checkpoint(PASSIVE)")

    def retract_fact(self, fact_id, t=None):
        """撤回一条事实（记忆修正的撤回原语）：status=retracted + valid_to=now。

        撤回本身是双时态事件：valid 盖到现在之后，asof 点查自然排除；
        回放撤回之前的历史仍能还原「当时确实知道过」。obs 原话永远在。
        返回是否真的撤了（已撤过/不存在 -> False）。
        """
        import time as _time
        now = float(t) if t is not None else _time.time()
        cur = self.con.execute(
            "UPDATE fact SET status='retracted', valid_to=COALESCE(valid_to,?) "
            "WHERE fact_id=? AND status NOT IN ('retracted','rejected')",
            (now, fact_id))
        return cur.rowcount > 0

    def retracted_count(self):
        return self.con.execute(
            "SELECT COUNT(*) FROM fact WHERE status='retracted'").fetchone()[0]

    def fact_state_signature(self):
        """各状态的行数快照——识海缓存的键（独立个体机制一的连带修正）。

        只数 fact 总数不够：挑战的三种收尾（challenged→active 确认 /
        challenged→rejected 否认 / active→superseded）全都是**状态迁移而不是
        行数变化**，总数一模一样，缓存会拿旧图糊住新库。当年「撤回不改变
        fact 总数、必须单独看撤回数」是同一个坑的半个补丁；这里一次补齐，
        任何一行换状态都会让签名变。"""
        rows = self.con.execute(
            "SELECT status, COUNT(*) AS n FROM fact GROUP BY status").fetchall()
        return tuple(sorted((r["status"], int(r["n"])) for r in rows))

    def close(self):
        if getattr(self, "_closed", False):
            return                      # 幂等：主线程与关闭线程都会来关
        self._closed = True
        # 关库前把 pending 送进索引：不然这次会话新写的话
        # 下次启动要靠 sync 整目录重建才能查到（几十秒）
        try:
            self.flush_pending()
        except Exception:               # noqa: BLE001
            pass
        self.con.commit()
        try:
            self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.OperationalError:
            pass
        self.con.close()


def pack_vec(v):
    return struct.pack("%df" % len(v), *v)

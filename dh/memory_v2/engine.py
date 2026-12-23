# -*- coding: utf-8 -*-
"""Memory v2 沙盒核心引擎：融合人类脑科学动力学与极简单库工程实现。

核心特性：
1. 单文件 SQLite + 内存 numpy 精确向量检索（零 Chroma 依赖，强一致）。
2. 不可变原话账本 turns + 认知边界事件块 episodes + 开放概念 concepts +
   可塑性双极边 links(W+/W-, 带情境条件 context_tag) + 睡眠图式 schemas。
3. 节点三维正交属性：truth_conf（真实度）× retrievability（可提取性）× stability（重要性/稳定度）。
4. 写入即召回 NMPH（强共激活→W+，中等相似冲突/易混→W-）、回溯情绪增强、归因修正。
5. CMR 动态上下文漂移 + 情境门控稀疏扩散 a_{t+1} = clip(s + αW+a_t - βW-a_t - γh_t, 0, 1)。
6. 四层遗忘（时间衰减 + RIF 竞争压制 + 细节风化交由图式/提醒翻档 + 睡眠剪断弱边）。
7. 情绪双向闭环（FAB 负性衰减受神经质 N 调制 + 触景生情有界反馈与习惯化 + 低落正向缓冲）。
"""

import json
import math
import os
import queue
import re
import sqlite3
import threading
import time
from collections import defaultdict

import numpy as np

from . import attribution

try:
    from dh.memory.embed import make_embed_fn as _dh_make_embed_fn
except Exception:
    _dh_make_embed_fn = None

DAY = 86400.0
HOUR = 3600.0

SUMMARY_LIMIT = 384


def _summary(text):
    if len(text) <= SUMMARY_LIMIT:
        return text
    return text[:96] + "…" + text[-(SUMMARY_LIMIT - 97):]


class _Vectors:
    """按行追加，已有 ID 原位覆盖。"""
    def __init__(self):
        self.ids = []
        self.rows = {}
        self.data = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        return self.data[self.rows[key]]

    def get(self, key):
        return self[key] if key in self.rows else None

    def __setitem__(self, key, vec):
        n = len(self)
        if self.data is None:
            self.data = np.empty((64, vec.size), dtype=np.float32)
        if vec.size != self.data.shape[1]:
            raise ValueError("embedding dimension changed")
        if key not in self.rows:
            if n == len(self.data):
                larger = np.empty((2*n, vec.size), dtype=np.float32)
                larger[:n] = self.data
                self.data = larger
            self.rows[key] = n
            self.ids.append(key)
        self.data[self.rows[key]] = vec


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turns (
    turn_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    t         REAL NOT NULL,
    speaker   TEXT NOT NULL,
    text      TEXT NOT NULL,
    valence   REAL NOT NULL DEFAULT 0.0,
    arousal   REAL NOT NULL DEFAULT 0.2,
    surprise  REAL NOT NULL DEFAULT 0.0,
    embedding BLOB NOT NULL
);
CREATE TRIGGER IF NOT EXISTS turns_no_update BEFORE UPDATE ON turns
BEGIN SELECT RAISE(ABORT, 'turns is append-only'); END;
CREATE TRIGGER IF NOT EXISTS turns_no_delete BEFORE DELETE ON turns
BEGIN SELECT RAISE(ABORT, 'turns is append-only'); END;

CREATE TABLE IF NOT EXISTS episodes (
    ep_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    t_start          REAL NOT NULL,
    t_end            REAL NOT NULL,
    summary          TEXT NOT NULL,
    actors           TEXT NOT NULL DEFAULT '',
    context_tag      TEXT NOT NULL DEFAULT '',
    context_vec      BLOB,
    truth_conf       REAL NOT NULL DEFAULT 0.9,
    stability        REAL NOT NULL DEFAULT 0.4,
    salience         REAL NOT NULL DEFAULT 0.3,
    valence          REAL NOT NULL DEFAULT 0.0,
    arousal          REAL NOT NULL DEFAULT 0.2,
    affect_intensity REAL NOT NULL DEFAULT 0.2,
    rif_penalty      REAL NOT NULL DEFAULT 1.0,
    rif_updated_t    REAL NOT NULL DEFAULT 0.0,
    last_recalled_t  REAL NOT NULL,
    recall_count     INTEGER NOT NULL DEFAULT 0,
    status           TEXT NOT NULL DEFAULT 'active',
    source_turn_ids  TEXT NOT NULL DEFAULT '[]',
    embedding        BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS concepts (
    con_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name      TEXT UNIQUE NOT NULL,
    kind      TEXT NOT NULL DEFAULT 'topic',
    proto_vec BLOB NOT NULL,
    created_t REAL NOT NULL,
    last_t    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS links (
    link_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    src_id       TEXT NOT NULL,
    dst_id       TEXT NOT NULL,
    polarity     INTEGER NOT NULL DEFAULT 1,
    rel_type     TEXT NOT NULL,
    context_tag  TEXT NOT NULL DEFAULT '',
    context_vec  BLOB,
    weight       REAL NOT NULL,
    evidence_cnt INTEGER NOT NULL DEFAULT 1,
    valid_from   REAL NOT NULL,
    valid_to     REAL,
    last_t       REAL NOT NULL,
    UNIQUE(src_id, dst_id, rel_type, context_tag)
);
CREATE INDEX IF NOT EXISTS ix_links_src ON links(src_id, valid_to);
CREATE INDEX IF NOT EXISTS ix_links_dst ON links(dst_id, valid_to);

CREATE TABLE IF NOT EXISTS schemas (
    schema_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    topic          TEXT UNIQUE NOT NULL,
    summary        TEXT NOT NULL,
    confidence     REAL NOT NULL DEFAULT 0.5,
    support_ep_ids TEXT NOT NULL DEFAULT '[]',
    counter_ep_ids TEXT NOT NULL DEFAULT '[]',
    valid_from     REAL NOT NULL,
    valid_to       REAL,
    updated_t      REAL NOT NULL,
    embedding      BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS spoken (
    kind TEXT, key TEXT, last_spoken_at REAL NOT NULL, PRIMARY KEY(kind,key)
);
CREATE INDEX IF NOT EXISTS spoken_time ON spoken(last_spoken_at);
CREATE INDEX IF NOT EXISTS outgoing_weight ON links(src_id, weight DESC) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS topic_recent ON links(src_id, last_t DESC) WHERE valid_to IS NULL AND rel_type='about';
CREATE TABLE IF NOT EXISTS pending_links(link_id INTEGER PRIMARY KEY, due REAL NOT NULL);
CREATE INDEX IF NOT EXISTS pending_due ON pending_links(due);
CREATE TABLE IF NOT EXISTS dirty_topics(node TEXT UNIQUE);
CREATE TRIGGER IF NOT EXISTS dirty_episode AFTER UPDATE OF summary,status,salience,context_tag ON episodes
BEGIN
    INSERT OR IGNORE INTO dirty_topics SELECT dst_id FROM links
    WHERE src_id='ep:'||NEW.ep_id AND rel_type='about' AND valid_to IS NULL;
END;

CREATE TRIGGER IF NOT EXISTS schedule_link_INSERT AFTER INSERT ON links
BEGIN
    DELETE FROM pending_links WHERE link_id=NEW.link_id;
    INSERT INTO pending_links SELECT NEW.link_id, -1e99 WHERE NEW.valid_to IS NULL;
    INSERT OR IGNORE INTO dirty_topics SELECT NEW.dst_id
    WHERE NEW.rel_type='about' AND NEW.dst_id LIKE 'con:%';
END;

CREATE TRIGGER IF NOT EXISTS schedule_link_UPDATE AFTER UPDATE ON links
BEGIN
    DELETE FROM pending_links WHERE link_id=NEW.link_id;
    INSERT INTO pending_links SELECT NEW.link_id, -1e99 WHERE NEW.valid_to IS NULL;
    INSERT OR IGNORE INTO dirty_topics SELECT NEW.dst_id
    WHERE NEW.rel_type='about' AND NEW.dst_id LIKE 'con:%';
END;
"""


# ------------------------------------------------------------------ 向量工具
def _fallback_hash_embed(text, dim=256):
    import zlib
    v = np.zeros(dim, dtype=np.float32)
    s = "".join(ch for ch in (text or "") if not ch.isspace())
    for i in range(max(0, len(s) - 1)):
        v[zlib.crc32(f"{s[i]}|{s[i+1]}".encode("utf-8")) % dim] += 1.0
    n = float(np.linalg.norm(v))
    if n > 1e-9:
        v /= n
    return v


def _to_blob(vec):
    arr = np.asarray(vec, dtype=np.float32).ravel()
    return arr.tobytes()


def _from_blob(blob):
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def _norm(v):
    arr = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-9 else arr


def _cos(a, b):
    if a is None or b is None or a.size != b.size or a.size == 0:
        return 0.0
    return float(np.dot(_norm(a), _norm(b)))


# ------------------------------------------------------------------ 轻量中文开放概念/情境提取器
_ROLE_WITH_NAME_RE = re.compile(
    r"(同事|高中同学|大学同学|同学|朋友|邻居|室友|医生|老师)(?:也叫|叫|那个|那位)?([老小大阿][\u4e00-\u9fa5])"
)
_STANDALONE_ROLES = ("奶奶", "爷爷", "妈妈", "爸爸", "甲方", "老板")
_PLAIN_PERSON_RE = re.compile(r"([老小][\u4e00-\u9fa5])")
_STOP_TOKENS = {
    "今天", "昨天", "明天", "现在", "刚才", "以前", "最近", "什么", "怎么", "为什么",
    "那个", "这个", "这里", "那里", "那边", "一下", "一点", "觉得", "知道", "记得",
    "喜欢", "讨厌", "开心", "难过", "不好", "不错", "可以", "没有", "不是", "还是",
    "就是", "因为", "所以", "但是", "不过", "如果", "虽然", "然后", "真的", "非常",
    "特别", "一直", "其实", "已经", "顺便", "准备", "看看", "面前", "时候",
    "我们", "你们", "他们", "自己", "大家", "东西", "事情", "问题", "地方",
    "做一下", "做一下自", "介绍一下", "打声招呼", "你好", "再见", "谢谢", "对不起",
}
_OPEN_NOUN_RE = re.compile(r"[\u4e00-\u9fa5]{2,4}")

# 开放抽象概念词典（离线无 LLM 时的语义跳板；有 LLM 时由 extractor_fn 接管）
_ABSTRACT_CUES = [
    ("下雨", "topic", ("下雨", "暴雨", "雨声", "雨天", "淋雨")),
    ("开车出行", "context", ("开车", "高速", "出门", "路上", "出车祸", "追尾", "堵车")),
    ("在家放松", "context", ("在家", "窗边", "回家", "泡杯热茶", "热茶", "窝着")),
    ("江边吹风", "place", ("江边", "江风", "轮渡", "汽笛", "吹吹风", "吹风", "散步")),
    ("画画", "activity", ("画画", "画完", "找张纸", "画点什么")),
    ("陪伴", "relation", ("陪我", "陪着我", "一直陪", "陪你", "奶奶")),
    ("高压疲惫", "state", ("压力", "加班", "夜班", "累死", "失眠", "熬夜", "打回来", "重做", "嗡嗡", "什么都不想干")),
    ("放松安全感", "state", ("放松", "舒服", "安全感", "踏实", "解压", "开心", "最喜欢", "庆幸")),
    ("喝咖啡", "habit", ("咖啡", "拿铁", "美式")),
    ("喝茶", "habit", ("喝茶", "热茶", "绿茶", "乌龙")),
    ("吃辣", "habit", ("吃辣", "火锅", "川菜", "麻辣")),
    ("离职工作变动", "event", ("离职", "辞职", "跳槽", "换工作")),
]

_POS_WORDS = ("喜欢", "开心", "放松", "舒服", "安全感", "庆幸", "不错", "温暖", "谢谢", "陪着我", "挺好")
_NEG_WORDS = ("讨厌", "烦", "累死", "压力", "崩", "差点出事", "暴雨", "打回来", "失眠", "生气", "难过", "不想干", "冷")
_QUESTION_HINTS = ("吗", "呢", "？", "?", "多少", "哪里", "哪边", "什么", "谁", "记得", "怎么样", "有没有")


def default_extract(text):
    """无 LLM 时的确定性轻量中文概念/情境/情绪提取器。"""
    s = (text or "").strip()
    concepts = []
    actors = []
    context_tags = []

    seen_con = set()
    # 1. 带身份定语的人物（优先保留身份区分，如“同事小陈” vs “高中同学小陈”）
    for m in _ROLE_WITH_NAME_RE.finditer(s):
        full = f"{m.group(1)}{m.group(2)}"
        if full not in seen_con:
            concepts.append((full, "person"))
            actors.append(full)
            seen_con.add(full)
    for role in _STANDALONE_ROLES:
        if role in s and role not in seen_con:
            concepts.append((role, "person"))
            actors.append(role)
            seen_con.add(role)

    # 如果没抓到带身份的人名，再看裸称呼
    if not actors:
        for m in _PLAIN_PERSON_RE.finditer(s):
            p = m.group(1)
            if p not in ("小时", "小心", "小星", "老是") and p not in seen_con:
                concepts.append((p, "person"))
                actors.append(p)
                seen_con.add(p)

    # 2. 抽象主题与情境标签
    for cname, kind, kws in _ABSTRACT_CUES:
        if any(kw in s for kw in kws):
            if cname not in seen_con:
                concepts.append((cname, kind))
                seen_con.add(cname)
            if kind == "context":
                context_tags.append(cname)

    # 3. 离线开放概念兜底：对真实开放对话中未命中词典的短语，提取 1-2 个实词锚点
    if len(concepts) < 2 and len(s) >= 4:
        for tok in _OPEN_NOUN_RE.findall(s):
            if tok in _STOP_TOKENS or tok in seen_con:
                continue
            if any(ch in tok for ch in "你我他的了呢吗吧啊呀哦么是在有不这那"):
                continue
            concepts.append((tok, "open_topic"))
            seen_con.add(tok)
            if len(concepts) >= 3:
                break

    # 3. 如果有“放松/解压”类活动，自动挂接“放松安全感”桥接概念（形成具体→抽象桥梁）
    con_names = {c[0] for c in concepts}
    if ("画画" in con_names or "江边吹风" in con_names or "喝茶" in con_names) and not any(w in s for w in ("太冷", "讨厌", "烦")):
        if "放松安全感" not in seen_con:
            concepts.append(("放松安全感", "state"))
            seen_con.add("放松安全感")

    # 4. 粗估效价与唤醒
    pos = sum(1 for w in _POS_WORDS if w in s)
    neg = sum(1 for w in _NEG_WORDS if w in s)
    valence = 0.0
    if pos or neg:
        valence = max(-1.0, min(1.0, (pos - neg) * 0.45))
    arousal = min(1.0, 0.2 + 0.25 * (pos + neg) + (0.2 if "！" in s or "!" in s else 0.0))

    return {
        "concepts": concepts,
        "actors": actors,
        "context_tag": "/".join(dict.fromkeys(context_tags)),
        "valence": valence,
        "arousal": arousal,
    }


def _shared_person_surname(a, b):
    """检测同名不同身份的易混人物（如 '同事小陈' vs '高中同学小陈'）。"""
    if a == b or len(a) < 3 or len(b) < 3:
        return False
    return a[-2:] == b[-2:] and a[:-2] != b[:-2]


# ------------------------------------------------------------------ 核心引擎
class DynamicMemoryV2:
    """单文件 SQLite + 内存 numpy 向量 + 情境门控动态记忆图（线程安全）。"""

    def __init__(self, db_path=":memory:", prefer_bge=True, embed_fn=None,
                 extractor_fn=None, llm_client=None):
        self.db_path = db_path
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._lock = threading.RLock()
        self.con = sqlite3.connect(db_path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(_SCHEMA_SQL)
        self.con.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('graph_version', '1')")
        if not self.con.execute("SELECT 1 FROM meta WHERE key='sleep_queue_v1'").fetchone():
            self.con.execute("INSERT OR IGNORE INTO pending_links SELECT link_id,-1e99 FROM links WHERE valid_to IS NULL")
            self.con.execute("INSERT OR IGNORE INTO dirty_topics SELECT 'con:'||con_id FROM concepts")
            self.con.execute("UPDATE episodes SET summary=substr(summary,1,96)||'…'||substr(summary,-287) WHERE length(summary)>?", (SUMMARY_LIMIT,))
            self.con.execute("INSERT INTO meta VALUES('sleep_queue_v1','1')")
        self.con.commit()

        if embed_fn is not None:
            self.embed_fn = embed_fn
            self.embed_name = getattr(embed_fn, "model_name", "custom")
        elif _dh_make_embed_fn is not None:
            self.embed_fn, self.embed_name = _dh_make_embed_fn(prefer_model=prefer_bge)
        else:
            self.embed_fn = _fallback_hash_embed
            self.embed_name = "hash256"

        self.extractor_fn = extractor_fn or default_extract
        self.llm_client = llm_client

        # 内存精确向量缓存（无 Chroma，受 self._lock 保护）
        self._ep_vecs = _Vectors()
        self._con_vecs = _Vectors()
        self._schema_vecs = _Vectors()
        self._load_vec_caches()

        # 会话态：CMR 上下文漂移向量 + 近期唤起疲劳表 + 短期情绪习惯化计数
        self._ctx_vec = None
        self._last_turn_t = None
        self._last_ep_id = None
        self._recent_recalls = {}   # node_id -> (last_t, count)
        self._habit_counts = {}     # ep_id -> (last_t, count)

        # 按源节点失效，首次访问时加载最强的 20 条边。
        self._adj = defaultdict(list)  # src_id -> list[dict]

        # 后台异步 LLM 精修队列（按需启动，绝不阻塞在线对话 3ms 热路径）
        self._refine_q = queue.Queue(maxsize=128)
        self._refine_stop = threading.Event()
        self._refine_thread = None

    def close(self):
        self.stop_async_refiner()
        with self._lock:
            self.con.close()

    def start_async_refiner(self):
        """启动后台异步 LLM 精修线程（仅在配置了 llm_client 时消费队列）。"""
        with self._lock:
            if self._refine_thread is not None and self._refine_thread.is_alive():
                return
            self._refine_stop.clear()
            self._refine_thread = threading.Thread(
                target=self._refine_loop, name="memory-v2-refiner", daemon=True
            )
            self._refine_thread.start()

    def stop_async_refiner(self, timeout=2.0):
        self._refine_stop.set()
        th = self._refine_thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout)
        self._refine_thread = None

    def _refine_loop(self):
        while not self._refine_stop.is_set():
            try:
                ep_id, text, t = self._refine_q.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                self._refine_episode_with_llm(ep_id, text, t)
            except Exception:
                # 后台精修失败静默降级，绝不影响主流程
                pass
            finally:
                self._refine_q.task_done()

    def _refine_episode_with_llm(self, ep_id, text, t):
        """用配置好的 LLMClient 异步精修事件的概念、情境标签与情绪（带严格 JSON 校验）。"""
        client = self.llm_client
        if client is None or not getattr(client, "configured", lambda: False)():
            return
        sys_prompt = (
            "你是记忆结构提取器。从用户的中文日常对话中提取结构化要素，只返回严格 JSON："
            '{"concepts":[{"name":"概念名(2-6字)","kind":"person|place|activity|habit|state|topic|context"}],'
            '"context_tag":"情境标签(可为空)","valence":0.0,"arousal":0.3,'
            '"attribution":{"boost":["真正原因","结果"],"weaken":["被排除原因","结果"]}}。'
            "仅当用户明确纠正同一个结果的两个原因时提供 attribution，其他情况省略。"
            "原因和结果均须逐字摘自原话，两个结果完全相同。疑问、假设、转述不得推断。"
            "禁止编造未提及内容，概念最多4个。"
        )
        try:
            raw = client.chat(sys_prompt, text, timeout=20, temperature=0.1, max_tokens=1024)
        except TypeError:
            raw = client.chat([{"role": "user", "content": sys_prompt + "\n对话：" + text}],
                              max_tokens=200, temperature=0.1, timeout=12)
        if not raw:
            return
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return
        data = json.loads(m.group(0))
        if not isinstance(data, dict) or not isinstance(data.get("concepts", []), list):
            return
        concepts = [
            (str(c["name"]).strip()[:10], str(c.get("kind", "topic")).strip())
            for c in (data.get("concepts") or [])
            if isinstance(c, dict) and c.get("name")
        ][:4]
        ctx_tag = str(data.get("context_tag") or "").strip()[:16]
        with self._lock:
            # 模型返回前用户可能已撤回该情景。
            if not self.con.execute(
                    "SELECT 1 FROM episodes WHERE ep_id=? AND status='active'", (ep_id,)).fetchone():
                return
            ep_node = f"ep:{ep_id}"
            if ctx_tag:
                self.con.execute(
                    "UPDATE episodes SET context_tag=?, context_vec=? WHERE ep_id=? AND context_tag=''",
                    (ctx_tag, _to_blob(self._embed(ctx_tag)), ep_id),
                )
            # 归因跨度先沿用图里的概念名，避免先把“舒服”等表面词建成独立节点。
            offline = attribution.parse(text)
            revision = offline or attribution.from_model(text, data.get("attribution"))
            for cname, ckind in concepts:
                if revision and cname in revision:
                    cname = self._revision_name(cname)
                cid = self._ensure_concept(cname, ckind, t)
                self._add_bi_link(ep_node, f"con:{cid}", polarity=+1, rel_type="about",
                                  weight=0.82, t=t, context_tag=ctx_tag)
            # 规则已处理的句子不再二次衰减，模型只补充更自由的措辞。
            if revision and not offline:
                self._apply_revision(revision, t)
            self.con.commit()

    def reset_session(self):
        """开启新会话时完整重置会话态（防止跨会话误合并、串边或延续习惯化）。"""
        with self._lock:
            self._ctx_vec = None
            self._last_turn_t = None
            self._last_ep_id = None
            self._recent_recalls.clear()
            self._habit_counts.clear()

    def _bump_graph_version(self):
        row = self.con.execute("SELECT value FROM meta WHERE key='graph_version'").fetchone()
        ver = int(row["value"]) + 1 if row else 1
        self.con.execute("UPDATE meta SET value=? WHERE key='graph_version'", (str(ver),))
        return ver

    def graph_version(self):
        row = self.con.execute("SELECT value FROM meta WHERE key='graph_version'").fetchone()
        return int(row["value"]) if row else 1

    def _load_vec_caches(self):
        for r in self.con.execute("SELECT ep_id, embedding FROM episodes"):
            self._ep_vecs[int(r["ep_id"])] = _norm(_from_blob(r["embedding"]))
        for r in self.con.execute("SELECT con_id, proto_vec FROM concepts"):
            self._con_vecs[int(r["con_id"])] = _norm(_from_blob(r["proto_vec"]))
        for r in self.con.execute("SELECT schema_id, embedding FROM schemas"):
            self._schema_vecs[int(r["schema_id"])] = _norm(_from_blob(r["embedding"]))

    def _embed(self, text):
        return _norm(self.embed_fn(text or ""))

    def _topk_vecs(self, vec_dict, query_vec, k=15):
        if not vec_dict:
            return []
        ids = vec_dict.ids
        mat = vec_dict.data[:len(ids)]
        q = _norm(query_vec)
        if q.size != mat.shape[1]:
            return []
        with np.errstate(all="ignore"):
            sims = mat @ q
        k = min(len(ids), max(0, k))
        if not k:
            return []
        top = np.argpartition(-sims, k - 1)[:k]
        order = top[np.argsort(-sims[top])]
        return [(ids[int(idx)], float(sims[int(idx)])) for idx in order]

    # ------------------------------------------------------------------ 概念与边操作
    def _ensure_concept(self, name, kind, t):
        row = self.con.execute("SELECT con_id FROM concepts WHERE name=?", (name,)).fetchone()
        if row:
            cid = int(row["con_id"])
            self.con.execute("UPDATE concepts SET last_t=? WHERE con_id=?", (t, cid))
            return cid
        vec = self._embed(name)
        cur = self.con.execute(
            "INSERT INTO concepts(name, kind, proto_vec, created_t, last_t) VALUES(?,?,?,?,?)",
            (name, kind, _to_blob(vec), t, t),
        )
        cid = int(cur.lastrowid)
        self._con_vecs[cid] = vec
        return cid

    def _upsert_link(self, src_id, dst_id, polarity, rel_type, weight, t,
                     context_tag="", eta=0.35, min_independent_gap=1800.0,
                     insert_only=False):
        """插入或以独立证据饱和强化一条有向边；insert_only=True 时已有边绝不重复加权（睡眠幂等）。"""
        if src_id == dst_id:
            return False
        self._adj.pop(src_id, None)
        ctx_vec = _to_blob(self._embed(context_tag)) if context_tag else None
        row = self.con.execute(
            "SELECT link_id, weight, evidence_cnt, last_t, valid_to FROM links "
            "WHERE src_id=? AND dst_id=? AND rel_type=? AND context_tag=?",
            (src_id, dst_id, rel_type, context_tag),
        ).fetchone()
        if row is None:
            self.con.execute(
                "INSERT INTO links(src_id, dst_id, polarity, rel_type, context_tag, context_vec, "
                "weight, evidence_cnt, valid_from, valid_to, last_t) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (src_id, dst_id, int(polarity), rel_type, context_tag, ctx_vec,
                 float(max(0.0, min(1.0, weight))), 1, t, None, t),
            )
            self._bump_graph_version()
            return True
        if insert_only:
            # 睡眠重放幂等保护：已有边（无论活跃或已剪断）不因空睡凭空增权
            return False
        lid = int(row["link_id"])
        old_w = float(row["weight"])
        last_t = float(row["last_t"])
        ev_cnt = int(row["evidence_cnt"])
        hl = 2.0 * DAY if rel_type == "co_occur" else (180.0 * DAY if rel_type == "about" else 60.0 * DAY)
        decayed = old_w * math.pow(2.0, -max(0.0, t - last_t) / hl)
        if row["valid_to"] is not None:
            new_w = max(weight, decayed)
            ev_cnt += 1
        elif t - last_t >= min_independent_gap:
            new_w = decayed + eta * weight * (1.0 - decayed)
            ev_cnt += 1
        else:
            new_w = max(decayed, weight)
        self.con.execute(
            "UPDATE links SET polarity=?, weight=?, evidence_cnt=?, valid_to=NULL, last_t=? "
            "WHERE link_id=?",
            (int(polarity), float(min(1.0, new_w)), ev_cnt, t, lid),
        )
        self._bump_graph_version()
        return True

    def _add_bi_link(self, a, b, polarity, rel_type, weight, t, context_tag="", insert_only=False):
        r1 = self._upsert_link(a, b, polarity, rel_type, weight, t,
                               context_tag=context_tag, insert_only=insert_only)
        r2 = self._upsert_link(b, a, polarity, rel_type, weight, t,
                               context_tag=context_tag, insert_only=insert_only)
        return r1 or r2

    # ------------------------------------------------------------------ 写入与动态连边
    def ingest_turn(self, text, t=None, speaker="用户", valence=None, arousal=None,
                    context_tag="", extract_override=None, force_boundary=False):
        """写入一轮原话，执行认知边界切块、SLIMM 惊讶度评估、NMPH 连边与回溯增强（线程安全）。"""
        with self._lock:
            out = self._ingest_turn_locked(
                text, t=t, speaker=speaker, valence=valence, arousal=arousal,
                context_tag=context_tag, extract_override=extract_override,
                force_boundary=force_boundary,
            )
        # 若开启了后台异步 LLM 精修线程，非阻塞入队（零在线延迟）
        if out.get("ep_id") and self._refine_thread is not None and self._refine_thread.is_alive():
            try:
                self._refine_q.put_nowait((out["ep_id"], text, float(t or time.time())))
            except queue.Full:
                pass
        return out

    def _ingest_turn_locked(self, text, t=None, speaker="用户", valence=None, arousal=None,
                            context_tag="", extract_override=None, force_boundary=False):
        t = float(time.time() if t is None else t)
        vec = self._embed(text)
        ext = dict(extract_override) if extract_override else self.extractor_fn(text)
        v = float(ext.get("valence", 0.0) if valence is None else valence)
        a = float(ext.get("arousal", 0.2) if arousal is None else arousal)
        ctx_tag = context_tag or ext.get("context_tag", "")

        # SLIMM 惊讶度：相对已有图式/近邻事件的新奇/违背程度
        top_eps = self._topk_vecs(self._ep_vecs, vec, k=5)
        max_sim = top_eps[0][1] if top_eps else 0.0
        surprise = float(max(0.0, min(1.0, 1.0 - max_sim)))
        # 如果内容高度相似但情绪完全相反，属于强烈违背预期（高惊讶）
        if top_eps and max_sim >= 0.45:
            prev_row = self.con.execute(
                "SELECT valence FROM episodes WHERE ep_id=?", (top_eps[0][0],)
            ).fetchone()
            if prev_row and prev_row["valence"] * v < -0.15:
                surprise = max(surprise, 0.8)

        # 1. 原始账本只追加（turns）
        cur = self.con.execute(
            "INSERT INTO turns(t, speaker, text, valence, arousal, surprise, embedding) "
            "VALUES(?,?,?,?,?,?,?)",
            (t, speaker, text, v, a, surprise, _to_blob(vec)),
        )
        turn_id = int(cur.lastrowid)

        # 仅用户原话或明确事件才作为独立外部证据建图；助手回话不污染记忆权重
        if speaker not in ("用户", "我", "user"):
            self.con.commit()
            return {"turn_id": turn_id, "ep_id": None, "boundary": False}

        # 2. 认知边界检测（时间空隙 > 30min 或 语义跳变 < 0.48 或 情绪/情境反转）
        is_boundary = True
        if not force_boundary and self._last_ep_id is not None and self._last_turn_t is not None:
            dt = t - self._last_turn_t
            last_vec = self._ep_vecs.get(self._last_ep_id)
            sim_last = _cos(vec, last_vec) if last_vec is not None else 0.0
            last_ep = self.con.execute(
                "SELECT context_tag, valence, status FROM episodes WHERE ep_id=?", (self._last_ep_id,)
            ).fetchone()
            same_ctx = (not ctx_tag) or (last_ep and last_ep["context_tag"] == ctx_tag)
            if last_ep and last_ep["status"] == "active" and 0.0 <= dt <= 1800.0 and sim_last >= 0.56 and same_ctx and (last_ep["valence"] * v >= -0.1):
                is_boundary = False

        if not is_boundary:
            # 并入当前未关闭事件块
            ep_id = self._last_ep_id
            row = self.con.execute(
                "SELECT summary, source_turn_ids, actors, valence, arousal, salience, stability, embedding "
                "FROM episodes WHERE ep_id=?", (ep_id,)
            ).fetchone()
            tids = json.loads(row["source_turn_ids"]) + [turn_id]
            new_sum = _summary(row["summary"] + "；" + text)
            new_vec = _norm(0.65 * _from_blob(row["embedding"]) + 0.35 * vec)
            new_actors = ",".join(dict.fromkeys(
                [x for x in row["actors"].split(",") if x] + list(ext.get("actors", []))
            ))
            new_v = 0.5 * float(row["valence"]) + 0.5 * v
            new_a = max(float(row["arousal"]), a)
            self.con.execute(
                "UPDATE episodes SET t_end=?, summary=?, actors=?, valence=?, arousal=?, "
                "affect_intensity=?, source_turn_ids=?, embedding=? WHERE ep_id=?",
                (t, new_sum, new_actors, new_v, new_a, max(abs(new_v), new_a * 0.8),
                 json.dumps(tids), _to_blob(new_vec), ep_id),
            )
            self._ep_vecs[ep_id] = new_vec
        else:
            # ABC 理论：高唤醒聚焦核心，但极端应激下(a>0.92)细节稳定性略呈倒U折减
            enc_gain = min(1.0, 0.35 + 0.45 * a + 0.30 * surprise)
            if a > 0.92:
                enc_gain *= 0.82
            stability = min(1.0, 0.30 + 0.45 * enc_gain)
            ctx_blob = _to_blob(self._embed(ctx_tag)) if ctx_tag else None
            cur_ep = self.con.execute(
                "INSERT INTO episodes(t_start, t_end, summary, actors, context_tag, context_vec, "
                "truth_conf, stability, salience, valence, arousal, affect_intensity, "
                "last_recalled_t, recall_count, status, source_turn_ids, embedding) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,0,'active',?,?)",
                (t, t, _summary(text), ",".join(ext.get("actors", [])), ctx_tag, ctx_blob,
                 0.92, stability, enc_gain, v, a, max(abs(v), a * 0.7), t,
                 json.dumps([turn_id]), _to_blob(vec)),
            )
            ep_id = int(cur_ep.lastrowid)
            self._ep_vecs[ep_id] = vec

            # 通道 3：同会话时间窗临时边（2小时内相邻事件建立 co_occur，24h后无二次印证将关闭）
            if self._last_ep_id is not None and self._last_turn_t is not None:
                if 0 <= (t - self._last_turn_t) <= 2.0 * HOUR:
                    self._add_bi_link(
                        f"ep:{self._last_ep_id}", f"ep:{ep_id}",
                        polarity=+1, rel_type="co_occur", weight=0.25, t=t,
                    )

        # 通道 1：事件 → 概念锚定（about）
        ep_node = f"ep:{ep_id}"
        new_cids = []
        new_cnames = []
        for cname, ckind in ext.get("concepts", []):
            cid = self._ensure_concept(cname, ckind, t)
            new_cids.append(cid)
            new_cnames.append((cid, cname, ckind))
            self._add_bi_link(ep_node, f"con:{cid}", polarity=+1, rel_type="about",
                              weight=0.80, t=t, context_tag=ctx_tag)

        # 纠正或询问关联时，两个词出现在同一句中不能算作正向证据。
        revision = attribution.parse(text)
        cooccurring = [] if revision or attribution.candidate(text) else new_cnames
        for i in range(len(cooccurring)):
            for j in range(i + 1, len(cooccurring)):
                ci, ni, ki = cooccurring[i]
                cj, nj, kj = cooccurring[j]
                if _shared_person_surname(ni, nj):
                    # 同句出现两个同名不同身份的人 -> 立即建 diff 抑制边
                    self._add_bi_link(f"con:{ci}", f"con:{cj}", polarity=-1,
                                      rel_type="diff", weight=0.85, t=t)
                else:
                    # 普通共现不能重新打开已被用户明确否认的边。
                    if self.con.execute(
                            "SELECT 1 FROM links WHERE src_id=? AND dst_id=? AND rel_type='diff' "
                            "AND polarity=-1 AND valid_to IS NULL", (f"con:{ci}", f"con:{cj}")).fetchone():
                        continue
                    w_cc = 0.48 if (ki == "state" or kj == "state") else 0.36
                    self._add_bi_link(f"con:{ci}", f"con:{cj}", polarity=+1,
                                      rel_type="assoc", weight=w_cc, t=t, context_tag=ctx_tag)

        # 人物同名分化检测（跨历史概念库：同事小陈 vs 高中同学小陈）
        for cid, cname, ckind in new_cnames:
            if ckind == "person":
                others = self.con.execute(
                    "SELECT con_id, name FROM concepts WHERE kind='person' AND con_id!=?", (cid,)
                ).fetchall()
                for o in others:
                    if _shared_person_surname(cname, o["name"]):
                        self._add_bi_link(f"con:{cid}", f"con:{o['con_id']}",
                                          polarity=-1, rel_type="diff", weight=0.85, t=t)

        # 通道 2：写入即召回 + NMPH 三段裁决（Top-15 近邻，绝不 O(N^2)）
        neighbors = self._topk_vecs(self._ep_vecs, vec, k=15)
        new_con_set = {c[0] for c in new_cnames}
        retro_boosted = []
        for old_id, sim in neighbors:
            if old_id == ep_id:
                continue
            old_row = self.con.execute(
                "SELECT ep_id, t_end, valence, arousal, context_tag, stability, salience, status "
                "FROM episodes WHERE ep_id=?", (old_id,)
            ).fetchone()
            if not old_row or old_row["status"] != "active":
                continue
            old_cids = {
                int(r["dst_id"].split(":")[1])
                for r in self.con.execute(
                    "SELECT dst_id FROM links WHERE src_id=? AND rel_type='about' AND valid_to IS NULL",
                    (f"ep:{old_id}",),
                )
                if r["dst_id"].startswith("con:")
            }
            shared = new_con_set & old_cids
            old_v = float(old_row["valence"])
            old_ctx = old_row["context_tag"] or ""
            coact = 0.65 * sim + 0.35 * min(1.0, len(shared) / 2.0)

            # 判定是否情绪/情境冲突（例如：喜欢在家听雨 vs 讨厌暴雨开车）
            polar_conflict = (old_v * v < -0.12) and (len(shared) >= 1 or sim >= 0.42)
            ctx_conflict = bool(ctx_tag and old_ctx and ctx_tag != old_ctx and len(shared) >= 1)

            if polar_conflict or ctx_conflict:
                # NMPH 中等相似/冲突 -> 建带情境条件的 W- 抑制边，保留双方并存
                self._upsert_link(ep_node, f"ep:{old_id}", polarity=-1, rel_type="conflict",
                                  weight=0.75, t=t, context_tag=ctx_tag)
                self._upsert_link(f"ep:{old_id}", ep_node, polarity=-1, rel_type="conflict",
                                  weight=0.75, t=t, context_tag=old_ctx)
            elif coact >= 0.62:
                # 强共激活 -> 建/强化 W+ 边
                self._add_bi_link(ep_node, f"ep:{old_id}", polarity=+1, rel_type="assoc",
                                  weight=min(0.85, 0.35 + 0.4 * coact), t=t, context_tag=ctx_tag)

            # 回溯性情绪增强（Dunsmoor 2015）：强情绪新事件倒追增强近期(7天内)相关平淡旧事件
            if (abs(v) >= 0.50 or a >= 0.65) and (len(shared) >= 1 or sim >= 0.45):
                age_old = t - float(old_row["t_end"])
                if 0 < age_old <= 7.0 * DAY and abs(old_v) < 0.45:
                    new_stab = min(1.0, float(old_row["stability"]) + 0.25)
                    new_sal = min(1.0, float(old_row["salience"]) + 0.22)
                    self.con.execute(
                        "UPDATE episodes SET stability=?, salience=? WHERE ep_id=?",
                        (new_stab, new_sal, old_id),
                    )
                    retro_boosted.append(old_id)

        if revision:
            self._apply_revision(revision, t)

        # 更新 CMR 上下文向量
        self._update_cmr(vec, rho=0.45)
        self._last_turn_t = t
        self._last_ep_id = ep_id
        self.con.commit()
        return {
            "turn_id": turn_id,
            "ep_id": ep_id,
            "boundary": is_boundary,
            "surprise": round(surprise, 3),
            "concepts": [c[0] for c in new_cnames],
            "retro_boosted": retro_boosted,
        }

    def _update_cmr(self, vec, rho=0.55):
        if self._ctx_vec is None:
            self._ctx_vec = _norm(vec)
        else:
            self._ctx_vec = _norm(rho * self._ctx_vec + (1.0 - rho) * _norm(vec))

    # ------------------------------------------------------------------ 归因修正与否认/改口
    def _revision_name(self, phrase):
        """优先沿用已知概念，其次用与离线抽取相同的词表消歧。"""
        if self.con.execute("SELECT 1 FROM concepts WHERE name=?", (phrase,)).fetchone():
            return phrase
        matches = [name for name, _, cues in _ABSTRACT_CUES
                   if name == phrase or any(word in phrase for word in cues)]
        return matches[0] if len(matches) == 1 else phrase

    def _apply_revision(self, revision, t):
        # 调用方持有引擎锁。省略结果时只接受被排除项已有的唯一状态邻居。
        a, b = map(self._revision_name, revision[:2])
        if a == b:
            # 如“加班和失眠无关”，两词同属高压疲惫，但不能生成自环。
            a, b = revision.cause, revision.excluded
        if revision.effect is None:
            self._ensure_concept(a, "topic", t)
            self._ensure_concept(b, "topic", t)
            self.deny_link(a, b, t)
            return
        if revision.effect:
            state = self._revision_name(revision.effect)
        else:
            states = self.con.execute(
                "SELECT DISTINCT d.name FROM concepts c JOIN links l ON l.src_id='con:'||c.con_id "
                "JOIN concepts d ON l.dst_id='con:'||d.con_id WHERE c.name=? AND d.kind='state' "
                "AND l.polarity=1 AND l.valid_to IS NULL AND l.weight>=0.05 LIMIT 2", (b,)).fetchall()
            if len(states) != 1:
                return
            state = states[0][0]
        if state in (a, b):
            a, b, state = revision
            if not state or state in (a, b):
                return
        # 后台旧答复不得覆盖更新的归因或否认。
        if self.con.execute(
                "SELECT 1 FROM concepts c JOIN links l ON l.src_id='con:'||c.con_id "
                "JOIN concepts d ON l.dst_id='con:'||d.con_id WHERE c.name=? AND d.name IN (?,?) "
                "AND (l.last_t>? OR (l.last_t=? AND l.rel_type='causal' AND d.name=?)) LIMIT 1",
                (state, a, b, t, t, a)).fetchone():
            return
        self.revise_attribution((a, state), (b, state), t)

    def revise_attribution(self, boost_concepts, weaken_concepts, t):
        """动态归因修正：如用户说“舒服多了主要是因为你陪我，不是因为画画”（线程安全）。"""
        with self._lock:
            a_id = self._ensure_concept(boost_concepts[0], "topic", t)
            b_id = self._ensure_concept(boost_concepts[1], "state", t)
            # 新的明确归因可推翻此前的否认。
            na, nb = f"con:{a_id}", f"con:{b_id}"
            self.con.execute(
                "UPDATE links SET valid_to=? WHERE rel_type='diff' AND valid_to IS NULL AND "
                "((src_id=? AND dst_id=?) OR (src_id=? AND dst_id=?))", (t, na, nb, nb, na))
            self._add_bi_link(na, nb, polarity=+1,
                              rel_type="causal", weight=0.88, t=t)

            c_row = self.con.execute("SELECT con_id FROM concepts WHERE name=?", (weaken_concepts[0],)).fetchone()
            d_row = self.con.execute("SELECT con_id FROM concepts WHERE name=?", (weaken_concepts[1],)).fetchone()
            if c_row and d_row:
                ca, cb = f"con:{c_row['con_id']}", f"con:{d_row['con_id']}"
                self.con.execute(
                    "UPDATE links SET weight = weight * 0.35, last_t=? "
                    "WHERE ((src_id=? AND dst_id=?) OR (src_id=? AND dst_id=?)) AND polarity=1 AND valid_to IS NULL",
                    (t, ca, cb, cb, ca),
                )
                self._adj.pop(ca, None)
                self._adj.pop(cb, None)
                self._bump_graph_version()
            self.con.commit()

    def deny_link(self, concept_a, concept_b, t):
        """用户否认两件事有关：立刻封存旧正边并挂抑制边（线程安全）。"""
        with self._lock:
            ra = self.con.execute("SELECT con_id FROM concepts WHERE name=?", (concept_a,)).fetchone()
            rb = self.con.execute("SELECT con_id FROM concepts WHERE name=?", (concept_b,)).fetchone()
            if not (ra and rb):
                return False
            na, nb = f"con:{ra['con_id']}", f"con:{rb['con_id']}"
            self.con.execute(
                "UPDATE links SET weight=0.0, valid_to=? "
                "WHERE ((src_id=? AND dst_id=?) OR (src_id=? AND dst_id=?)) AND polarity=1 AND valid_to IS NULL",
                (t, na, nb, nb, na),
            )
            self._add_bi_link(na, nb, polarity=-1, rel_type="diff", weight=0.90, t=t)
            self.con.commit()
            return True

    def retract_by_text(self, snippet, t, *, source_t=None):
        """按原话片段撤回活跃情景。已知来源时只匹配该时刻的完整原话。"""
        if not snippet or not snippet.strip():
            return 0
        with self._lock, self.con:
            if source_t is None:
                match, args = "instr(u.text, ?) > 0", (snippet,)
            else:
                match, args = "u.t=? AND u.text=?", (source_t, snippet)
            # 摘要可能截断，回查不可变原话。一个情景可能合并了多轮。
            ids = [r[0] for r in self.con.execute(
                "SELECT DISTINCT e.ep_id FROM episodes e "
                "JOIN json_each(e.source_turn_ids) j JOIN turns u ON u.turn_id=j.value "
                "WHERE e.status='active' AND " + match, args)]
            if not ids:
                return 0
            for eid in ids:
                self.con.execute(
                    "UPDATE episodes SET status='corrected', truth_conf=0.08, last_recalled_t=? "
                    "WHERE ep_id=?", (t, eid))
                node = f"ep:{eid}"
                edges = self.con.execute(
                    "SELECT link_id,src_id FROM links WHERE (src_id=? OR dst_id=?) "
                    "AND polarity=1 AND valid_to IS NULL", (node, node)).fetchall()
                for lid, src in edges:
                    self.con.execute("UPDATE links SET valid_to=? WHERE link_id=?", (t, lid))
                    self.con.execute("DELETE FROM pending_links WHERE link_id=?", (lid,))
                    self._adj.pop(src, None)
                if self._last_ep_id == eid:
                    self._last_ep_id = None
                    self._last_turn_t = None
            # 图式也可能引用旧证据。先下线，睡眠巩固时按剩余证据重建。
            removed = set(ids)
            for row in self.con.execute(
                    "SELECT topic,support_ep_ids,counter_ep_ids FROM schemas WHERE valid_to IS NULL"
            ).fetchall():
                topic, support, counter = row
                if removed.intersection(json.loads(support) + json.loads(counter)):
                    self.con.execute("UPDATE schemas SET valid_to=? WHERE topic=?", (t, topic))
                    self.con.execute(
                        "INSERT OR IGNORE INTO dirty_topics(node) "
                        "SELECT 'con:'||con_id FROM concepts WHERE name=?", (topic,))
            self._bump_graph_version()
            return len(ids)

    def mark_misunderstanding(self, ep_id, t):
        """标记为已证实的误会：真实度骤降，但保留高重要性/难忘度（线程安全）。"""
        with self._lock:
            self.con.execute(
                "UPDATE episodes SET truth_conf=0.08, status='corrected', last_recalled_t=? WHERE ep_id=?",
                (t, ep_id),
            )
            self._bump_graph_version()
            self.con.commit()

    # ------------------------------------------------------------------ 稀疏图缓存与动态检索
    def _edges(self, src):
        if src not in self._adj:
            rows = self.con.execute(
                "SELECT * FROM links WHERE src_id=? AND valid_to IS NULL AND weight>=0.05 "
                "ORDER BY weight DESC LIMIT 20", (src,))
            self._adj[src] = [
                dict(dst=r["dst_id"], pol=r["polarity"], rel=r["rel_type"],
                     ctx_tag=r["context_tag"], w=r["weight"], last_t=r["last_t"],
                     ctx_vec=_from_blob(r["context_vec"]) if r["context_vec"] else None)
                for r in rows
            ]
        return self._adj[src]

    def _archive_hit(self, source_ids, query):
        for tid in json.loads(source_ids):
            row = self.con.execute("SELECT embedding FROM turns WHERE turn_id=?", (tid,)).fetchone()
            if row and _cos(query, _norm(_from_blob(row[0]))) >= 0.72:
                return True
        return False

    def effective_affect(self, ep_row, t, neuroticism=0.5):
        """FAB 情绪衰减偏差：负性情绪强度消退快于正性，且受神经质 N 调制。"""
        age = max(0.0, t - float(ep_row["t_end"]))
        v = float(ep_row["valence"])
        intensity = float(ep_row["affect_intensity"])
        if v < 0:
            # 健康低 N：负性半衰期 ~20 天；高 N(0.9)：拉长到 ~65 天（难以释怀）
            hl = (18.0 + 52.0 * max(0.0, min(1.0, neuroticism))) * DAY
        else:
            # 正性情绪半衰期 ~75 天
            hl = 75.0 * DAY
        decayed_int = intensity * math.pow(2.0, -age / hl)
        return v * (decayed_int / max(intensity, 1e-6)), decayed_int

    @staticmethod
    def retrievability(ep_row, t):
        """可提取性（区别于 truth_conf 和 stability）：随年龄衰减，RIF 竞争压制随时间指数恢复。"""
        age_days = max(0.0, (t - float(ep_row["last_recalled_t"])) / DAY)
        stab = max(0.15, float(ep_row["stability"]))
        rc = int(ep_row["recall_count"])
        raw_rif = float(ep_row["rif_penalty"])
        rif_t = float(ep_row["rif_updated_t"] or 0.0)
        if raw_rif < 1.0 and rif_t > 0.0:
            rif_age_days = max(0.0, (t - rif_t) / DAY)
            # RIF 压制在 7 天半衰期内自然恢复向 1.0（非永久伤残）
            eff_rif = 1.0 - (1.0 - raw_rif) * math.pow(2.0, -rif_age_days / 7.0)
        else:
            eff_rif = raw_rif
        half_life_days = 10.0 * (0.6 + 2.4 * stab) * (1.0 + 0.35 * math.log1p(rc))
        r = math.pow(2.0, -age_days / half_life_days) * eff_rif
        return float(max(0.02, min(1.0, r)))

    def _make_gist(self, ep_id, ep_row):
        """真正隐藏具体原话的模糊印象（防止下游模型偷看已风化细节）。"""
        cons = [
            r["name"] for r in self.con.execute(
                "SELECT c.name FROM links l JOIN concepts c ON l.dst_id=('con:'||c.con_id) "
                "WHERE l.src_id=? AND l.rel_type='about' AND l.valid_to IS NULL AND c.kind!='open_topic' LIMIT 3",
                (f"ep:{ep_id}",),
            )
        ]
        tone = "偏积极" if float(ep_row["valence"]) > 0.2 else ("偏负向" if float(ep_row["valence"]) < -0.2 else "平淡")
        ctx = f"（情境：{ep_row['context_tag']}）" if ep_row["context_tag"] else ""
        if cons:
            return f"【模糊印象】关于「{'、'.join(cons)}」的一段{tone}旧经历{ctx}，具体原话细节已风化。"
        return f"【模糊印象】一段较早的{tone}旧经历{ctx}，具体原话细节已风化。"

    def recall(self, query, t=None, mode="auto", mood_p=0.0, mood_a=0.0,
               neuroticism=0.5, context_tag="", k=4, update_state=True,
               ablate_neg_links=False, ablate_cmr=False, ablate_pos_buffer=False):
        """动态检索（线程安全）：CMR 上下文漂移 + 情境门控稀疏扩散 + 四层遗忘 + 情绪双向反馈。"""
        with self._lock:
            return self._recall_locked(
                query, t=t, mode=mode, mood_p=mood_p, mood_a=mood_a,
                neuroticism=neuroticism, context_tag=context_tag, k=k,
                update_state=update_state, ablate_neg_links=ablate_neg_links,
                ablate_cmr=ablate_cmr, ablate_pos_buffer=ablate_pos_buffer,
            )

    def _recall_locked(self, query, t=None, mode="auto", mood_p=0.0, mood_a=0.0,
                       neuroticism=0.5, context_tag="", k=4, update_state=True,
                       ablate_neg_links=False, ablate_cmr=False, ablate_pos_buffer=False):
        t = float(time.time() if t is None else t)
        q_vec = self._embed(query)
        q_ext = self.extractor_fn(query)
        active_ctx = context_tag or q_ext.get("context_tag", "")
        active_ctx_vec = self._embed(active_ctx) if active_ctx else None

        # CMR 混合查询向量：短句/代词句更依赖上下文漂移
        has_pronoun = any(w in query for w in ("那边", "那里", "他呢", "她呢", "那次", "后来", "这件事", "那个"))
        if self._ctx_vec is not None and not ablate_cmr:
            rho = 0.65 if has_pronoun else 0.25
            search_vec = _norm(rho * self._ctx_vec + (1.0 - rho) * q_vec)
        else:
            search_vec = q_vec

        # 模式自动判定（收敛 vs 发散）
        if mode == "auto":
            is_q = any(h in query for h in _QUESTION_HINTS)
            mode = "convergent" if (is_q and mood_a < 0.6 and not any(w in query for w in ("压力", "累", "烦", "失眠"))) else "divergent"
        hops = 1 if mode == "convergent" else 3

        # 1. 种子定位（概念 + 仅活跃事件，已纠错事件不进入主激活）
        seeds = defaultdict(float)
        for cname, _ in q_ext.get("concepts", []):
            row = self.con.execute("SELECT con_id FROM concepts WHERE name=?", (cname,)).fetchone()
            if row:
                seeds[f"con:{row['con_id']}"] = max(seeds[f"con:{row['con_id']}"], 0.95)
        for cid, sim in self._topk_vecs(self._con_vecs, search_vec, k=6):
            if sim >= 0.42:
                seeds[f"con:{cid}"] = max(seeds[f"con:{cid}"], sim * 0.85)
        for eid, sim in self._topk_vecs(self._ep_vecs, search_vec, k=8):
            if sim >= 0.45:
                st_row = self.con.execute("SELECT status FROM episodes WHERE ep_id=?", (eid,)).fetchone()
                if st_row and st_row["status"] == "active":
                    seeds[f"ep:{eid}"] = max(seeds[f"ep:{eid}"], sim * 0.90)

        # 2. 情境门控稀疏传播：a_{t+1} = clip(s + αW+_ctx a_t - βW-_ctx a_t - γh_t, 0, 1)
        alpha = 0.55 if mode == "divergent" else 0.45
        beta = 0.0 if ablate_neg_links else 0.85
        gamma = 0.22 if mode == "divergent" else 0.05

        act = dict(seeds)
        for _ in range(hops):
            nxt = defaultdict(float, seeds)
            for src, a_val in act.items():
                if a_val <= 0.02:
                    continue
                edges = self._edges(src)
                if not edges:
                    continue
                deg_norm = 1.0 / math.sqrt(len(edges))
                for e in edges:
                    hl = 2.0 * DAY if e["rel"] == "co_occur" else (180.0 * DAY if e["rel"] == "about" else 60.0 * DAY)
                    w_eff = e["w"] * math.pow(2.0, -max(0.0, t - e["last_t"]) / hl)
                    if w_eff < 0.05:
                        continue
                    ctx_gate = 1.0
                    if active_ctx and e["ctx_tag"]:
                        if active_ctx == e["ctx_tag"] or (active_ctx in e["ctx_tag"]) or (e["ctx_tag"] in active_ctx):
                            ctx_gate = 1.25
                        else:
                            sim_c = _cos(active_ctx_vec, e["ctx_vec"]) if e["ctx_vec"] is not None else 0.0
                            ctx_gate = 0.15 if sim_c < 0.55 else 0.7
                    delta = a_val * w_eff * deg_norm * ctx_gate
                    if e["pol"] > 0:
                        nxt[e["dst"]] += alpha * delta
                    else:
                        nxt[e["dst"]] -= beta * delta
            new_act = {}
            for nid, val in nxt.items():
                h_t = 0.0
                if nid in self._recent_recalls:
                    lt, cnt = self._recent_recalls[nid]
                    if t - lt < 6.0 * HOUR:
                        h_t = min(1.0, 0.35 * cnt)
                v_clip = max(0.0, min(1.0, val - gamma * h_t))
                if v_clip > 0.01:
                    new_act[nid] = v_clip
            act = new_act

        # 3. 汇总候选 Episodes（严格隔离 status='corrected' 到历史纠错通道，绝不污染事实与情绪）
        ep_candidates = []
        corrected_history = []
        for eid, sim_q in self._topk_vecs(self._ep_vecs, search_vec, k=6):
            if sim_q >= 0.55:
                crow = self.con.execute("SELECT * FROM episodes WHERE ep_id=? AND status='corrected'", (eid,)).fetchone()
                if crow:
                    corrected_history.append({
                        "ep_id": eid,
                        "summary": f"【已证实误会/已更正】{crow['summary']}",
                        "truth_conf": round(float(crow["truth_conf"]), 3),
                        "stability": round(float(crow["stability"]), 3),
                        "status": "corrected",
                    })

        for nid, score in act.items():
            if not nid.startswith("ep:"):
                continue
            eid = int(nid.split(":")[1])
            row = self.con.execute("SELECT * FROM episodes WHERE ep_id=?", (eid,)).fetchone()
            if not row or row["status"] != "active":
                continue
            retr = self.retrievability(row, t)
            eff_v, eff_int = self.effective_affect(row, t, neuroticism=neuroticism)
            sim_q = _cos(search_vec, self._ep_vecs[eid])

            # 情境匹配：仅轻度修正，主要区分交由 W- 抑制边完成（便于消融检验）
            ctx_bonus = 0.0
            ep_ctx = row["context_tag"] or ""
            if active_ctx and ep_ctx:
                ctx_bonus = 0.12 if (active_ctx == ep_ctx or active_ctx in ep_ctx) else -0.10

            mood_align = 0.12 * float(mood_p) * eff_v
            final_score = 0.55 * score + 0.25 * sim_q + 0.20 * retr + ctx_bonus + mood_align
            if mode == "convergent":
                final_score *= (0.4 + 0.6 * float(row["truth_conf"]))

            # 细节风化：低可提取性真正隐藏原话细节，强原词命中 turns 才翻档恢复
            detail_level = "full"
            out_summary = row["summary"]
            if retr < 0.38:
                if self._archive_hit(row["source_turn_ids"], q_vec):
                    detail_level = "reminded_from_archive"
                else:
                    detail_level = "gist"
                    out_summary = self._make_gist(eid, row)

            ep_candidates.append({
                "ep_id": eid,
                "summary": out_summary,
                "actors": row["actors"].split(",") if detail_level != "gist" else [],
                "context_tag": ep_ctx,
                "score": round(final_score, 4),
                "graph_act": round(score, 4),
                "truth_conf": round(float(row["truth_conf"]), 3),
                "retrievability": round(retr, 3),
                "stability": round(float(row["stability"]), 3),
                "effective_valence": round(eff_v, 3),
                "effective_affect_intensity": round(eff_int, 3),
                "status": row["status"],
                "detail_level": detail_level,
            })

        ep_candidates.sort(key=lambda x: x["score"], reverse=True)
        selected = ep_candidates[:k]

        # 积极自传体回忆缓冲（Speer et al. 2019）：低落时保留至少 1 条温暖正性回忆（遵守风化规则）
        if not ablate_pos_buffer and mood_p <= -0.35 and not any(x["effective_valence"] > 0.2 for x in selected):
            pos_pool = [x for x in ep_candidates[k:] if x["effective_valence"] > 0.25]
            if not pos_pool:
                pos_rows = self.con.execute(
                    "SELECT * FROM episodes WHERE status='active' AND valence > 0.35 "
                    "ORDER BY stability DESC, salience DESC LIMIT 3"
                ).fetchall()
                for pr in pos_rows:
                    ev, ei = self.effective_affect(pr, t, neuroticism=neuroticism)
                    if ev > 0.2:
                        p_retr = self.retrievability(pr, t)
                        p_lvl = "full" if p_retr >= 0.38 else "gist"
                        p_sum = pr["summary"] if p_lvl == "full" else self._make_gist(int(pr["ep_id"]), pr)
                        pos_pool.append({
                            "ep_id": int(pr["ep_id"]),
                            "summary": p_sum,
                            "context_tag": pr["context_tag"] or "",
                            "score": round(0.35 + 0.3 * float(pr["stability"]), 4),
                            "graph_act": 0.0,
                            "truth_conf": round(float(pr["truth_conf"]), 3),
                            "retrievability": round(p_retr, 3),
                            "stability": round(float(pr["stability"]), 3),
                            "effective_valence": round(ev, 3),
                            "effective_affect_intensity": round(ei, 3),
                            "status": pr["status"],
                            "detail_level": p_lvl,
                            "mood_repair_buffer": True,
                        })
            if pos_pool:
                pos_pool[0]["mood_repair_buffer"] = True
                if len(selected) >= k:
                    selected[-1] = pos_pool[0]
                else:
                    selected.append(pos_pool[0])

        # 4. 命中 Schemas（长期图式）
        schema_hits = []
        for sid, sim in self._topk_vecs(self._schema_vecs, search_vec, k=3):
            if sim >= 0.36:
                sr = self.con.execute("SELECT * FROM schemas WHERE schema_id=? AND valid_to IS NULL", (sid,)).fetchone()
                if sr:
                    schema_hits.append({
                        "schema_id": sid,
                        "topic": sr["topic"],
                        "summary": sr["summary"],
                        "confidence": round(float(sr["confidence"]), 3),
                        "sim": round(sim, 3),
                    })

        # 5. 检测同名/同主题多情境并存
        distinct_contexts = sorted({x["context_tag"] for x in selected if x["context_tag"]})
        disambiguate_hint = len(distinct_contexts) >= 2 and not active_ctx

        # 6. 有界情绪反馈（仅限 active 记忆，含短期重复唤起习惯化）
        delta_p, delta_a = 0.0, 0.0
        if selected:
            top_item = selected[0]
            eid = top_item["ep_id"]
            lt, hcnt = self._habit_counts.get(eid, (0.0, 0))
            if t - lt >= 4.0 * HOUR:
                hcnt = 0
            habit = 1.0 / (1.0 + 0.85 * hcnt)
            delta_p = 0.14 * top_item["effective_valence"] * top_item["effective_affect_intensity"] * habit
            delta_a = 0.10 * top_item["effective_affect_intensity"] * habit
            if update_state:
                self._habit_counts[eid] = (t, hcnt + 1)
        delta_p = round(max(-0.15, min(0.15, delta_p)), 4)
        delta_a = round(max(-0.12, min(0.12, delta_a)), 4)

        # 查询本身可以延续对话上下文，候选不参与强化。
        if update_state and not ablate_cmr:
            self._update_cmr(q_vec, rho=0.55)

        return {
            "mode": mode,
            "active_context": active_ctx,
            "episodes": selected,
            "activated_ids": [x["ep_id"] for x in ep_candidates],
            "corrected_history": corrected_history,
            "schemas": schema_hits,
            "disambiguate_contexts": distinct_contexts if disambiguate_hint else [],
            "mood_feedback": {"delta_p": delta_p, "delta_a": delta_a},
            "graph_version": self.graph_version(),
        }

    def mark_sensitive(self, ep_id):
        with self._lock, self.con:
            self._bump_graph_version()
            self.con.execute("UPDATE episodes SET status='sensitive' WHERE ep_id=?", (ep_id,))
            self.con.execute(
                "UPDATE schemas SET valid_to=? WHERE topic IN (SELECT c.name FROM links l "
                "JOIN concepts c ON c.con_id=CAST(substr(l.dst_id,5) AS INTEGER) "
                "WHERE l.src_id=? AND l.rel_type='about')", (time.time(), f"ep:{ep_id}"))

    def cooldowns(self, keys, cutoff):
        with self._lock, self.con:
            self.con.execute("DELETE FROM spoken WHERE last_spoken_at<=?", (cutoff,))
            return {(kind, key) for kind, key in keys if self.con.execute(
                "SELECT 1 FROM spoken WHERE kind=? AND key=?", (kind, str(key))).fetchone()}

    def confirm_recall(self, ids, t, activated_ids=(), spoken_clusters=None):
        """只强化本轮确认的活跃事件，实际说出时同步写入双冷却。"""
        with self._lock, self.con:
            confirmed = set()
            for eid in dict.fromkeys(ids):
                cur = self.con.execute(
                    "UPDATE episodes SET last_recalled_t=?, recall_count=recall_count+1, "
                    "stability=MIN(1.0, stability+0.04) WHERE ep_id=? AND status='active' AND truth_conf>=0.3",
                    (t, eid))
                if not cur.rowcount:
                    continue
                confirmed.add(eid)
                if spoken_clusters is not None:
                    self.con.executemany("INSERT OR REPLACE INTO spoken VALUES(?,?,?)",
                                         [("ep", str(eid), t), ("cluster", spoken_clusters[eid], t)])
                node = f"ep:{eid}"
                lt, cnt = self._recent_recalls.get(node, (0, 0))
                self._recent_recalls[node] = (t, cnt + 1 if t - lt < 6 * HOUR else 1)

            def topics(eid):
                return {r[0] for r in self.con.execute(
                    "SELECT dst_id FROM links WHERE src_id=? AND rel_type='about' AND valid_to IS NULL",
                    (f"ep:{eid}",))}

            shared = set().union(*(topics(eid) for eid in confirmed))
            if shared:
                for eid in set(activated_ids) - confirmed:
                    if shared & topics(eid):
                        self.con.execute(
                            "UPDATE episodes SET rif_penalty=MAX(0.40,rif_penalty*0.90), rif_updated_t=? "
                            "WHERE ep_id=? AND status='active'", (t, eid))
            return confirmed

    def sleep_consolidate(self, t=None, batch_size=16):
        """每次限量处理到期边和脏主题，每个小批次独立提交并释放锁。"""
        t = float(time.time() if t is None else t)
        totals = dict(closed_temp=0, pruned_weak=0, promoted_long=0, distilled_schemas=0)
        for _ in range(max(1, int(batch_size))):
            with self._lock, self.con:
                rows = self.con.execute(
                    "SELECT l.* FROM pending_links p CROSS JOIN links l ON l.link_id=p.link_id "
                    "WHERE p.due<=? ORDER BY p.due LIMIT 32", (t,)).fetchall()
                for r in rows:
                    temp = r["rel_type"] == "co_occur"
                    hl = DAY * (2 if temp else 180 if r["rel_type"] == "about" else 60)
                    expiry = r["last_t"] + hl * math.log2(max(1, r["weight"] / 0.05))
                    window = r["last_t"] + DAY if temp and r["evidence_cnt"] <= 1 else math.inf
                    due = min(expiry, window)
                    if t <= due and r["weight"] >= 0.05:
                        self.con.execute("UPDATE pending_links SET due=? WHERE link_id=?",
                                         (math.nextafter(due, math.inf), r["link_id"]))
                        continue
                    self.con.execute("UPDATE links SET weight=0, valid_to=? WHERE link_id=?", (t, r["link_id"]))
                    self._adj.pop(r["src_id"], None)
                    totals["closed_temp" if t > window else "pruned_weak"] += 1
                    self._bump_graph_version()

            with self._lock, self.con:
                dirty = self.con.execute("SELECT node FROM dirty_topics ORDER BY rowid LIMIT 1").fetchone()
                if dirty:
                    node = dirty[0]
                    # 先以索引限量读取关联边，高频主题也不扫描全部经历。
                    eps = self.con.execute(
                        "SELECT DISTINCT e.ep_id,e.t_end,e.valence,e.salience,e.context_tag,e.summary "
                        "FROM (SELECT dst_id FROM links WHERE src_id=? AND rel_type='about' "
                        "AND valid_to IS NULL ORDER BY last_t DESC LIMIT 64) l "
                        "CROSS JOIN episodes e ON e.ep_id=CAST(substr(l.dst_id,4) AS INTEGER) "
                        "WHERE e.status='active' ORDER BY e.t_end", (node,)).fetchall()
                    promoted, schema = self._distill_topic(node, eps, t)
                    totals["promoted_long"] += promoted
                    version = self.graph_version()
                    if not schema:
                        self.con.execute("DELETE FROM dirty_topics WHERE node=?", (node,))
                if not dirty and not rows:
                    break
            if dirty and schema:
                topic, summary, sup_ids, cnt_ids, conf = schema
                s_vec = self._embed(f"{topic}：{summary}")
                with self._lock, self.con:
                    # 计算期间发生改图则保留脏标记，下批重新取快照。
                    if version == self.graph_version() and self.con.execute(
                            "DELETE FROM dirty_topics WHERE node=?", (node,)).rowcount:
                        self._save_schema(topic, summary, sup_ids, cnt_ids, conf, s_vec, t)
                        totals["distilled_schemas"] += 1
            time.sleep(0)
        with self._lock:
            return dict(totals, graph_version=self.graph_version())

    def _distill_topic(self, con_node, eps, t):
        promoted_long = 0
        if len(eps) >= 2:
            # 限制每概念最多取前 10 条高显著经历，防止高频概念 O(n²) 爆炸
            top_eps = sorted(eps, key=lambda x: float(x["salience"]), reverse=True)[:10]
            top_eps.sort(key=lambda x: float(x["t_end"]))
            for i in range(len(top_eps)):
                for j in range(i + 1, len(top_eps)):
                    a, b = top_eps[i], top_eps[j]
                    if float(b["t_end"]) - float(a["t_end"]) < 12.0 * HOUR:
                        continue
                    if max(float(a["salience"]), float(b["salience"])) < 0.45:
                        continue
                    if float(a["valence"]) * float(b["valence"]) >= -0.05:
                        # insert_only=True：严格幂等，空睡 30 天绝不凭空增权
                        created = self._add_bi_link(
                            f"ep:{a['ep_id']}", f"ep:{b['ep_id']}",
                            polarity=+1, rel_type="assoc", weight=0.55, t=t,
                            insert_only=True,
                        )
                        if created:
                            promoted_long += 1

            # 4. 情景 -> 图式蒸馏：同一概念下跨天累积 >=2 条事件时生成/更新 Schema
            span = float(eps[-1]["t_end"]) - float(eps[0]["t_end"])
            if span >= 12.0 * HOUR:
                cid = int(con_node.split(":")[1])
                crow = self.con.execute("SELECT name, kind FROM concepts WHERE con_id=?", (cid,)).fetchone()
                if not crow:
                    return promoted_long, None
                topic = crow["name"]
                pos_eps = [e for e in eps if float(e["valence"]) >= 0]
                neg_eps = [e for e in eps if float(e["valence"]) < 0]
                ctxs = sorted({e["context_tag"] for e in eps if e["context_tag"]})
                if pos_eps and neg_eps:
                    summary = (
                        f"关于「{topic}」存在分情境体验（{', '.join(ctxs) or '多情境'}）："
                        f"正向如「{pos_eps[-1]['summary'][:24]}」，负向如「{neg_eps[-1]['summary'][:24]}」。"
                    )
                else:
                    snippets = "；".join(e["summary"][:22] for e in eps[-3:])
                    summary = f"关于「{topic}」的长期稳定印象（跨{len(eps)}次经历）：{snippets}。"
                summary = _summary(summary)
                sup_ids = json.dumps([int(e["ep_id"]) for e in (pos_eps or eps)])
                cnt_ids = json.dumps([int(e["ep_id"]) for e in (neg_eps if pos_eps else [])])
                conf = min(0.95, 0.45 + 0.12 * len(eps))
                return promoted_long, (topic, summary, sup_ids, cnt_ids, conf)
        return promoted_long, None

    def _save_schema(self, topic, summary, sup_ids, cnt_ids, conf, s_vec, t):
        existing = self.con.execute("SELECT schema_id FROM schemas WHERE topic=?", (topic,)).fetchone()
        if existing:
            sid = int(existing["schema_id"])
            self.con.execute(
                "UPDATE schemas SET valid_to=NULL, summary=?, confidence=?, support_ep_ids=?, counter_ep_ids=?, "
                "updated_t=?, embedding=? WHERE schema_id=?",
                (summary, conf, sup_ids, cnt_ids, t, _to_blob(s_vec), sid),
            )
        else:
            cur_s = self.con.execute(
                "INSERT INTO schemas(topic, summary, confidence, support_ep_ids, counter_ep_ids, "
                "valid_from, valid_to, updated_t, embedding) VALUES(?,?,?,?,?,?,NULL,?,?)",
                (topic, summary, conf, sup_ids, cnt_ids, t, t, _to_blob(s_vec)),
            )
            sid = int(cur_s.lastrowid)
        self._schema_vecs[sid] = s_vec

    def stats(self):
        with self._lock:
            return {
                "turns": self.con.execute("SELECT COUNT(*) FROM turns").fetchone()[0],
                "episodes": self.con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0],
                "concepts": self.con.execute("SELECT COUNT(*) FROM concepts").fetchone()[0],
                "active_pos_links": self.con.execute(
                    "SELECT COUNT(*) FROM links WHERE valid_to IS NULL AND polarity=1"
                ).fetchone()[0],
                "active_neg_links": self.con.execute(
                    "SELECT COUNT(*) FROM links WHERE valid_to IS NULL AND polarity=-1"
                ).fetchone()[0],
                "pruned_links": self.con.execute(
                    "SELECT COUNT(*) FROM links WHERE valid_to IS NOT NULL"
                ).fetchone()[0],
                "schemas": self.con.execute("SELECT COUNT(*) FROM schemas WHERE valid_to IS NULL").fetchone()[0],
                "graph_version": self.graph_version(),
                "embed_model": self.embed_name,
            }

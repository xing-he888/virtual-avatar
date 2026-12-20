// 小星聊天页前端。
// 情绪呈现的三条通道（调研结论落地）：
//   1. 色相=效价、辉光=唤醒      Valdez & Mehrabian 1994（亮度/饱和度驱动唤醒感知）
//   2. 状态标签克制、不过度表达   Emerald 2024「golden zone」：过度情绪化适得其反
//   3. 打字节奏=韵律替代通道      Pezenka 2024：情绪表达提升拟人化与温暖
const $ = (id) => document.getElementById(id);
const chatEl = $("chat");
let trail = [];          // PAD 轨迹（dial 用）
let typingTimer = null;

// ---------- 工具 ----------
function moodHue(p) {
  // 效价 -> 色相（2026-11 改版）：平静=琥珀 45°，+1 金橙 30°，-1 冷蓝 215°。
  // hue 主导愉悦响应（Valdez & Mehrabian 1994）；基点从黄绿 130° 改成
  // 琥珀 45°——小星平静时整个界面是暖的，只有真的低落才冷下来。
  return Math.round(p >= 0 ? 45 - 15 * p : 45 - 170 * p);   // p=1→30, p=0→45, p=-1→215
}

// 语音条的播放状态图标（单线/实心 SVG，同页面图标体系）
const ICON_PLAY = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.6v12.8a.8.8 0 0 0 1.22.68l10-6.4a.8.8 0 0 0 0-1.36l-10-6.4A.8.8 0 0 0 8 5.6z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="7" y="5.5" width="3.4" height="13" rx="1.2"/><rect x="13.6" y="5.5" width="3.4" height="13" rx="1.2"/></svg>';
const ICON_MUTE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.5 9.5v5h3.4L13 19V5L7.9 9.5H4.5z"/><path d="M16.5 9.8l4.2 4.4M20.7 9.8l-4.2 4.4"/></svg>';

function applyMood(m) {
  document.documentElement.style.setProperty("--mood-hue", moodHue(m.p));
  // 辉光 = 唤醒 × 增益（ui_config.mood_glow，set_presence 调的是这个幅度；
  // 增益 0.5 → ×1 原样跟随，调大调小是「张扬/内敛」而不是开关情绪）
  const glow = Math.min(1, Math.max(0, m.a) * glowGain * 2).toFixed(2);
  document.documentElement.style.setProperty("--mood-glow", glow);
  // 照片/手绘头像模式：情绪只走色相和辉光（光球的呼吸），不把脸换回 emoji
  if (!$("avatar").querySelector("img,svg")) $("avatar").textContent = m.emoji;
  $("moodLabel").textContent = "心情：" + m.label;
  if ($("moodDynamics") && Number.isFinite(m.slow_p)) {
    const signed = v => (v > 0 ? "+" : "") + v.toFixed(2);
    $("instantP").value = signed(m.p);
    $("slowP").value = signed(m.slow_p);
    $("recallP").value = signed(m.recall_p);
    $("speechMode").value = ({
      defer: "轻声应答", terse: "简短", normal: "自然", elaborate: "展开"
    })[m.mode] || "—";
    $("moodDynamics").hidden = false;
  }
  trail.push({ p: m.p, a: m.a });
  if (trail.length > 90) trail.shift();
  drawDial();
}

function drawDial() {
  const cv = $("dial"), ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#35304a";
  ctx.beginPath(); ctx.moveTo(w / 2, 4); ctx.lineTo(w / 2, h - 12);
  ctx.moveTo(4, (h - 12) / 2); ctx.lineTo(w - 4, (h - 12) / 2); ctx.stroke();
  const hue = moodHue(trail.length ? trail[trail.length - 1].p : 0);
  // 轨迹（越旧越淡）：OU 动力学看得见——被拖低、慢慢回基线
  ctx.strokeStyle = `hsla(${hue},70%,60%,.5)`;
  ctx.beginPath();
  trail.forEach((pt, i) => {
    const x = w / 2 + pt.p * (w / 2 - 6);
    const y = (h - 12) / 2 - pt.a * ((h - 16) / 2);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  if (trail.length) {
    const cur = trail[trail.length - 1];
    const x = w / 2 + cur.p * (w / 2 - 6);
    const y = (h - 12) / 2 - cur.a * ((h - 16) / 2);
    ctx.fillStyle = `hsl(${hue},80%,62%)`;
    ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill();
  }
}

function chip(cls, text) {
  const s = document.createElement("span");
  s.className = "chip " + cls;
  s.textContent = text;
  return s;
}

// ---------- 头像 ----------
// 身份三通道，优先级从高到低：avatar_img（用户装的照片）> avatar_svg
// （小星自己画的，服务端已消毒）> avatar_emoji（字符脸）。
// ui_config.avatar_img 开时，小星的聊天气泡也用照片；
// 用户自己的 🧑 和游移的 💭 是标记不是身份，保持 emoji。
let avatarImgOn = false;
let avatarSvg = "";         // 小星手绘的 SVG 源码（ui_config.avatar_svg 送达）
let glowGain = 0.5;         // 辉光增益（ui_config.mood_glow；唤醒×增益×2 = 实际辉光）
let avatarV = 0;            // 头像图版本：每次换图 +1 拍（?v=），img 才会重新拉
const avatarURL = () => (avatarV ? "/avatar.jpg?v=" + avatarV : "/avatar.jpg");

// 图片头像的统一画法：没有 img 就造，有就只在版本变了时换 src——
// src 没变浏览器不重新请求，「换头像」必须靠 ?v= 抬版本才刷得动
function setAvatarImg(av) {
  let img = av.querySelector("img");
  if (!img) {
    img = document.createElement("img");
    img.alt = "小星";
    av.textContent = "";
    av.appendChild(img);
  }
  const url = avatarURL();
  if (img.getAttribute("src") !== url) img.src = url;
}

// 手绘头像的统一画法：innerHTML 整体替换（换新 SVG 时旧脸/旧 img 一起清掉）；
// 源码在服务端入库前已消毒（剥脚本/事件/外链），前端只管画。
function setAvatarSvg(av, force) {
  if (!force && av.querySelector("svg")) return;
  av.innerHTML = avatarSvg;
}

function paintAvatarEl(av, emoji) {
  av.dataset.emoji = emoji || "🙂";
  if (avatarImgOn) setAvatarImg(av);
  else if (avatarSvg) setAvatarSvg(av, true);
  else av.textContent = av.dataset.emoji;
}

function repaintAvatars() {
  document.querySelectorAll(".msg .avatar").forEach((av) => {
    if (av.dataset.user) return;                       // 用户的头像不动
    if (avatarImgOn) setAvatarImg(av);
    else if (avatarSvg) setAvatarSvg(av, true);
    else av.textContent = av.dataset.emoji || "🙂";
  });
}

// ---------- 回复分段与错字 ----------
// 显示层样式：一条回复按确定性规则拆成 1-3 条短气泡（微信式连发）、
// 小概率打错字。两条纪律：
//   ① styleSegments 是 (text, oid) 的确定性纯函数——同一条消息在活渲染、
//      刷新还原、对账回填三路逐字一致（活路径拿 reply_oid，历史行拿 oid）；
//   ② 记忆账本（told payload）永远是干净原文，obs 又是 append-only——
//      所以样式只活在前端，绝不进库（错字不污染 FTS/记忆）。
function hashSeed(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function mulberry32(a) {                    // 确定性 PRNG：种子同则序列同
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// 账本话豁免：改口确认/信条教学/撤回回复这类严肃流程的话不错字、不拆泡。
// 标记词来自 chat_service 各功能分支的固定模板（含歧义收回「收哪条/我不猜」
// 与确认改口「改了」）——同一文本恒同判定；误豁免（多豁免）无害，
// 漏豁免（信条原文被打错字）才是坏的，所以词表宁滥勿缺。
const LEDGER_RE = /记进心里|记下了|郑重|教过我|收回|改口|改了|掂量|信条|收哪条|我不猜/;

// 轻量负向词表：说丧气话时手指更抖（错字率 ×1.8）。确定性信号——
// 说话那一刻的 PAD 刷新后拿不回来，文本情绪色才是三路一致的调制输入；
// 活 PAD 继续管打字速度与泡间停顿（过程不留痕，不需要一致）。
const NEG_WORDS = ["难过", "烦", "累", "委屈", "对不起", "生气", "讨厌",
                   "心疼", "害怕", "担心", "失落", "沮丧", "焦虑", "辛苦",
                   "无聊", "抱歉", "遗憾", "低落", "不安", "哭"];

// 功能词近音/近形替换表：只换真·同音混淆的字的/得/地、在/再、那/哪。
// 了→啦、么→嘛 那是语气改写不是错字（「了解→啦解」是硬语义损伤），不要。
const TYPO_MAP = [["的", "得"], ["的", "地"], ["得", "的"], ["地", "的"],
                  ["在", "再"], ["再", "在"], ["那", "哪"]];
const TYPO_PUNCT = "。！？…；，、 \n";

function splitSentences(text) {
  const parts = [];
  let cur = "";
  for (const ch of text) {
    cur += ch;
    if (TYPO_PUNCT.includes(ch)) { parts.push(cur); cur = ""; }
  }
  if (cur.trim()) parts.push(cur);
  return parts.filter((s) => s.trim());
}

function splitReply(text, oid) {
  const t = text.trim();
  if (t.length < 40) return [t];
  const sents = splitSentences(t);
  if (sents.length < 2 || sents.length > 60) return [t];   // 超长不拆（枚举护栏）
  // 拆 2 还是 3 段：oid 哈希定——同一条消息永远同拆法
  let n = (hashSeed(String(oid)) & 1) === 1 ? 3 : 2;
  if (sents.length < n) n = sents.length;
  // 枚举切点组合，取「最长段-最短段」字数差最小的方案（句数少，枚举便宜）
  let best = null;
  const tryCuts = (cuts) => {
    const lens = [];
    let start = 0;
    for (const c of cuts) {
      lens.push(sents.slice(start, c).join("").length);
      start = c;
    }
    lens.push(sents.slice(start).join("").length);
    const score = Math.max(...lens) - Math.min(...lens);
    if (!best || score < best.score) best = { cuts, score };
  };
  if (n === 2) {
    for (let i = 1; i < sents.length; i++) tryCuts([i]);
  } else {
    for (let i = 1; i < sents.length - 1; i++)
      for (let j = i + 1; j < sents.length; j++) tryCuts([i, j]);
  }
  const segs = [];
  let start = 0;
  for (const c of best.cuts) { segs.push(sents.slice(start, c).join("")); start = c; }
  segs.push(sents.slice(start).join(""));
  return segs;
}

function applyTypos(text, oid, idx) {
  if (text.length < 8) return text;                  // 太短不折腾
  const rate = 0.01 * (NEG_WORDS.some((w) => text.includes(w)) ? 1.8 : 1);
  const rnd = mulberry32(hashSeed(String(oid) + "#" + idx));
  const spots = [];
  for (let i = 1; i < text.length; i++) {            // 句首字与标点不动
    const ch = text[i];
    if (TYPO_PUNCT.includes(ch)) continue;
    if (!TYPO_MAP.some(([a]) => a === ch)) continue;
    // 叠字守卫：替换后不与邻字成「地地/得得」这类怪形
    const targets = TYPO_MAP.filter(([a]) => a === ch).map(([, b]) => b);
    if (targets.some((b) => text[i - 1] === b || text[i + 1] === b)) continue;
    spots.push(i);
  }
  if (!spots.length) return text;
  // 期望错字数 = 长度×率，封顶 0.85——长段也不必每段必错
  if (rnd() > Math.min(text.length * rate, 0.85)) return text;
  const pos = spots[Math.floor(rnd() * spots.length)];
  const alts = TYPO_MAP.filter(([a]) => a === text[pos]).map(([, b]) => b);
  return text.slice(0, pos) + alts[Math.floor(rnd() * alts.length)] + text.slice(pos + 1);
}

// 总入口：文本 → 分段 → 逐段错字。三路渲染统一从这里取显示文本。
function styleSegments(text, oid) {
  const t = (text || "").trim();
  if (!t) return [t];
  if (LEDGER_RE.test(t)) return [t];
  return splitReply(t, oid).map((s, i) => applyTypos(s, oid, i));
}

// 静态渲染（刷新还原/对账回填）：一条 rec 拆成同行多泡
function addXiaoxingBubbles(text, extra) {
  const oid = (extra && (extra.reply_oid || extra.oid)) || "";
  const segs = styleSegments(text, oid);
  const b0 = addBubble("xiaoxing", segs[0], extra);
  for (let i = 1; i < segs.length; i++) appendSegment(b0, segs[i]);
  return b0;
}

// 同一条消息的第 2..n 段：素泡插在 meta 徽章之前（徽章始终垫底）
function appendSegment(b0, text) {
  const col = b0.parentElement;
  const meta = col ? col.querySelector(".meta") : null;
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  if (meta) col.insertBefore(b, meta); else col.appendChild(b);
  return b;
}

// ---------- 消息 ----------
function addBubble(role, text, extra) {
  const row = document.createElement("div");
  row.className = "msg " + (role === "user" ? "user" : "xiaoxing");
  const av = document.createElement("div");
  av.className = "avatar";
  av.style.width = av.style.height = "34px";
  av.style.fontSize = "18px";
  if (role === "user") {
    av.dataset.user = "1";
    av.textContent = "🧑";
  } else {
    paintAvatarEl(av, extra && extra.mood ? extra.mood.emoji : "🙂");
  }
  const col = document.createElement("div");
  if (extra && extra.image) {                        // 用户发的图片（发送时 dataURI / 历史 /img/）
    const im = document.createElement("img");
    im.className = "msg-img";
    im.src = extra.image;
    im.title = "发过的图片（缩略图留在项目 data/images/）";
    col.appendChild(im);
  }
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  col.appendChild(b);
  if (role === "xiaoxing" && extra) {
    const meta = document.createElement("div");
    meta.className = "meta";
    if (extra.mood) meta.appendChild(chip("", `P ${extra.mood.p > 0 ? "+" : ""}${extra.mood.p} · A ${extra.mood.a > 0 ? "+" : ""}${extra.mood.a}`));
    if (extra.reaction) {
      const {p, a} = extra.reaction;
      const changes = [];
      if (p) changes.push("愉悦度 " + (p > 0 ? "+" : "") + p.toFixed(2));
      if (a) changes.push("唤醒度 " + (a > 0 ? "+" : "") + a.toFixed(2));
      if (changes.length) meta.appendChild(chip("src", "本轮 " + changes.join(" · ")));
    }
    if (extra.think) meta.appendChild(chip("think", "认真想了想"));
    if (extra.stale) meta.appendChild(chip("stale", "引用的是已失效信息"));
    (extra.sources || []).slice(0, 2).forEach(
      s => meta.appendChild(chip("src", "来源：" + s)));
    if (extra.camera_route) meta.appendChild(chip("src", "视觉 · " + extra.camera_route));
    if (extra.used_memory) meta.appendChild(chip("src", "用了记忆"));
    if (extra.offline) meta.appendChild(chip("offline", "离线模式"));
    if (extra.corrected) meta.appendChild(chip(extra.corrected.changed ? "ok" : "src",
        extra.corrected.changed ? "已修正 ✓"
          : (extra.doubt ? "存疑 · 等你确认" : "本来就这么记的")));
    if (extra.cited && extra.cited.length === 1) {
      // 引用了恰好一条记忆：给一个当场修正的入口（点后预填修正句）
      const fix = chip("fix", "记错了？");
      fix.title = "点这里，然后补上正确的值发出去——小星会当场改掉这条记忆";
      fix.onclick = () => {
        const i = $("input");
        i.value = "不对，是";
        i.focus();
      };
      meta.appendChild(fix);
    }
    if (extra.late) meta.appendChild(chip("think", "迟到的话——你插话时它还在想"));
    col.appendChild(meta);
  }
  row.append(av, col);
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
  syncHero();
  return b;
}

// 打字节奏：字间隔 = 38ms / rate（唤醒高 -> 快），标点停顿加倍。
// 页面在后台时 setTimeout 会被浏览器节流成分钟级——那种时候直接整句落地，
// 不然发送按钮永远停在 disabled，界面锁死。
function typeOut(bubble, text, rate, done) {
  let i = 0;
  const startedAt = Date.now();
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  bubble.after(cursor);
  const finish = () => {
    bubble.textContent = text;
    cursor.remove();
    done && done();
  };
  const step = () => {
    if (document.hidden || Date.now() - startedAt > 8000) return finish();
    if (i >= text.length) { cursor.remove(); done && done(); return; }
    const ch = text[i++];
    bubble.textContent += ch;
    chatEl.scrollTop = chatEl.scrollHeight;
    let delay = 38 / Math.max(rate, 0.6);
    if ("，。！？…、".includes(ch)) delay *= 4;
    typingTimer = setTimeout(step, delay);
  };
  step();
}

function thinkingBubble() {
  const row = document.createElement("div");
  row.className = "msg xiaoxing";
  const av = document.createElement("div");
  av.className = "avatar";
  av.style.width = av.style.height = "34px";
  av.style.fontSize = "18px";
  paintAvatarEl(av, "🙂");
  const col = document.createElement("div");
  const b = document.createElement("div");
  b.className = "bubble";
  b.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
  col.appendChild(b);
  row.append(av, col);
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
  return { row, bubble: b };
}

// ---------- 图片发送（他会真的「看到」） ----------
let pendingImage = null;

function compressImage(file, done) {
  const rd = new FileReader();
  rd.onload = () => {
    const img = new Image();
    img.onload = () => {
      const W = 768;                                 // 和 vision/camera.py 同一口径
      const scale = Math.min(1, W / img.width);
      const cv = document.createElement("canvas");
      cv.width = Math.round(img.width * scale);
      cv.height = Math.round(img.height * scale);
      cv.getContext("2d").drawImage(img, 0, 0, cv.width, cv.height);
      done(cv.toDataURL("image/jpeg", 0.8));
    };
    img.src = rd.result;
  };
  rd.readAsDataURL(file);
}

function showPreview(uri) {
  const box = $("picPreview");
  box.querySelector("img").src = uri;
  box.hidden = false;
}

function clearPreview() {
  pendingImage = null;
  const box = $("picPreview");
  box.hidden = true;
  // 必须移除属性而不是置空串：空 src 会被 Safari 当相对 URL 解析成本页，
  // 画一个破图图标
  box.querySelector("img").removeAttribute("src");
}

// ---------- 发送 ----------
// 异步纪律：发送按钮从不锁死——小星"在想"的时候你随时插话，
// 插话立即进入下一轮；被插断的那句想完会带「迟到的话」标记回来。
async function send() {
  const input = $("input");
  const text = input.value.trim();
  if (!text && !pendingImage) return;
  const image = pendingImage;                        // 图片随消息一起走
  input.value = "";
  clearPreview();
  const userRow = addBubble("user", text, { image });
  const th = thinkingBubble();
  sending += 1;                            // 在途标记：对账回填让位给活请求
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(image ? { text, image } : { text }),
    });
    const data = await r.json();
    trackTold(data.user_oid);              // 活请求画的 told 也记账（对账不重不漏）
    trackTold(data.reply_oid);
    trackTold(data.voice_oid);
    if (data.error === "llm-failed") {
      th.row.remove();
      addBubble("xiaoxing", "（调用模型失败：）" + (data.message || "接口异常"),
                { mood: { emoji: "😔", p: 0, a: 0 } });
    } else if (data.voice || data.text_visible === false) {
      if (data.camera_route) showToast("视觉 · " + data.camera_route);
      // 纯语音条回合（模型自己选不配文字，2026-11-15）：文字先不上屏——
      // 语音条由后台合成落库后经对账回填自动补上（微信式体验）。
      // 思考泡不撤（用户反馈：加载泡闪断像卡死）——它转成「语音在路上」
      // 的占位，等回填补画了再撤；60 秒兜底防孤儿。
      if (data.voice) {
        th.row.remove();
        addVoiceBubble(data.voice.seconds, data.voice.data, data.text);
      } else {
        voiceWaitRow = th.row;
        th.bubble.innerHTML =
          '<span class="typing"><i></i><i></i><i></i></span> 🎙 正在说给你听…';
        setTimeout(() => {                 // 兜底：60s 没等到也撤，不留孤儿泡
          if (voiceWaitRow === th.row) { th.row.remove(); voiceWaitRow = null; }
        }, 60000);
      }
      applyMood(data.mood);
    } else {
      th.row.remove();
      // 分段连发：一条回复按 oid 确定性拆 1-3 泡，顺序逐字打出（微信式）。
      // 第一泡带徽章，第 2..n 段是同列素泡；打字链经 done 回调串行，
      // 全局 typingTimer 只做调度不互踩。
      const oid = data.reply_oid || "";
      const segs = styleSegments(data.text || data.reply || "", oid);
      const bubbles = [addBubble("xiaoxing", "", data)];
      for (let i = 1; i < segs.length; i++) {
        // 建空泡——文字全部交给 typeOut 逐字打（appendSegment 的静态路径
        // 才带全文；活路径预渲染全文会剧透，且 typeOut 是追加语义会翻倍）
        bubbles.push(appendSegment(bubbles[0], ""));
      }
      // 回复延迟里带一点"想想"的停顿：唤醒低时更从容（克制的表达）
      const preDelay = 220 + 260 * Math.max(0, 1 - Math.abs(data.mood.a));
      let bi = 0;
      const step = () => {
        typeOut(bubbles[bi], segs[bi], data.mood.rate, () => {
          bi += 1;
          if (bi >= bubbles.length) { input.focus(); return; }
          // 泡间停顿同样随唤醒：低唤醒的连发更慢更从容
          setTimeout(step, 300 + 400 * Math.max(0, 1 - Math.abs(data.mood.a)));
        });
      };
      setTimeout(step, preDelay);
      applyMood(data.mood);
    }
  } catch (e) {
    th.row.remove();
    // 发送失败：把这条消息从界面上收回去，图片放回预览框——
    // 否则图既不在输入框也不在预览里，用户只能重新挑一次文件
    userRow.remove();
    if (image) { pendingImage = image; showPreview(image); }
    addBubble("xiaoxing", "（网络异常：" + e.message + "）", { mood: { emoji: "😔", p: 0, a: 0 } });
  }
  sending -= 1;                            // 请求落幕（成/败都算）：本条对账放行
  refreshState();                          // 顺带对账一次（本条若只有落库没回执也补上）
}

// ---------- 语音条（微信式，CosyVoice）----------
// 发不发语音由后端 agent 自己决定（send_voice 工具）：用户只是正常说话，
// 模型判断此刻发语音更应景时才回一条语音条。前端不提供「把上句话念出来」
// 的入口——那会和 agent 的判断打架。
// 前端只负责播放：音频由服务端合成进内存、base64 直达前端——本地零文件留存，
// 「发过语音」作为经历写进记忆（只有摘要）。
// Safari 只允许「点击手势内」出声——先播 0 字节静音 wav 解锁元素。
let _audioEl = null;
let _activeVoiceBar = null;
const _SILENT_WAV =
  "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";

function unlockAudio() {
  if (!_audioEl) {
    _audioEl = new Audio();
    _audioEl.preload = "auto";
    _audioEl.onended = () => {
      if (_activeVoiceBar) {
        const i = _activeVoiceBar.querySelector(".vicon");
        if (i) i.innerHTML = ICON_PLAY;
        _activeVoiceBar = null;
      }
    };
  }
  _audioEl.src = _SILENT_WAV;
  _audioEl.play().catch(() => {});
}

function addVoiceBubble(seconds, src, tip, voiceId) {
  const row = document.createElement("div");
  row.className = "msg xiaoxing";
  const av = document.createElement("div");
  av.className = "avatar";
  av.style.width = av.style.height = "34px";
  av.style.fontSize = "18px";
  paintAvatarEl(av, "🙂");
  const col = document.createElement("div");
  const b = document.createElement("div");
  b.className = "bubble voice-bar" + (src ? "" : " dead");
  b.innerHTML = '<span class="vicon">' + (src ? ICON_PLAY : ICON_MUTE) + "</span> 语音条 " +
    '<span class="vlen">' + seconds + '″</span>';
  if (tip) b.title = tip;
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.appendChild(chip("", "语音条 · 不落盘 · 近期可回听"));
  col.appendChild(b);
  col.appendChild(meta);
  row.append(av, col);
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
  syncHero();
  if (!src) {
    // 死气泡：音频随旧页面没了，但服务端内存里暂存着最近 24 条——
    // 凭经历层的 id 标记找回，找回失败才真的只剩摘要
    b.title = "语音条不落盘——正在从内存找回…";
    if (voiceId) reviveVoiceBubble(b, voiceId, tip);
    else b.title = "语音条不落盘——这条只剩记忆里的摘要";
    return;
  }
  bindVoicePlay(b, src);
}

function bindVoicePlay(b, src) {
  b.onclick = () => {
    if (!_audioEl) unlockAudio();
    if (_activeVoiceBar === b) {          // 再点 = 暂停
      _audioEl.pause();
      b.querySelector(".vicon").innerHTML = ICON_PLAY;
      _activeVoiceBar = null;
      return;
    }
    _audioEl.src = src;
    _audioEl.play().then(() => {
      if (_activeVoiceBar) _activeVoiceBar.querySelector(".vicon").innerHTML = ICON_PLAY;
      _activeVoiceBar = b;
      b.querySelector(".vicon").innerHTML = ICON_PAUSE;
    }).catch(() => { b.title = "浏览器拦截了播放——再点一次就出声"; });
  };
}

function reviveVoiceBubble(b, voiceId, tip) {
  fetch("/api/voice/cache/" + voiceId).then((r) => r.json()).then((s) => {
    if (!s.voice) {
      b.title = "语音缓存已过期（1 小时自动清除），只剩文字摘要";
      return;
    }
    b.classList.remove("dead");
    b.querySelector(".vicon").innerHTML = ICON_PLAY;
    b.title = tip || "";
    bindVoicePlay(b, s.voice.data);
  }).catch(() => {});
}

// ---------- 状态轮询 ----------
let lastWanderT = null;
let stateFirst = true;       // 首次快照只记基线，不弹旧游移

// 小星可自改的前端外观：/api/state 里的 ui 段 → 直接刷 CSS 变量。
// 白名单预设+钳制在服务端 set_ui 里做，这里 dumb-apply 零判断——
// LLM 改完头像/背景，下一拍全端生效（网页/桌面共用）。
// 主题跟随：背景键是 ink（墨黑）时按钮显示太阳（点它回白），否则显示月亮。
const ICON_SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5 5l1.6 1.6M17.4 17.4 19 19M19 5l-1.6 1.6M6.6 17.4 5 19"/></svg>';
const ICON_MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"/></svg>';

let currentBg = "deepspace";     // 当前背景预设键（applyUI 维护，切换按钮读它）

function setThemeIcon(background) {
  currentBg = background || "deepspace";
  const b = $("btnTheme");
  if (!b) return;
  // 2026-11-29 侧栏化：只换按钮内的 svg——innerHTML 整体覆盖会把 .s-label
  // 文字标签冲掉（实测：换主题行的文字消失）
  const svg = b.querySelector("svg");
  if (svg) svg.outerHTML = currentBg === "ink" ? ICON_SUN : ICON_MOON;
  // 弹层当前项高亮（弹层晚于本函数定义，轮询首拍它可能还没挂上——判空兜底）
  document.querySelectorAll(".bg-menu button").forEach((x) =>
    x.classList.toggle("on", x.dataset.bg === currentBg));
}

function applyUI(ui) {
  if (!ui) return;
  const av = $("avatar");
  const imgOn = !!ui.avatar_img;
  const flipped = imgOn !== avatarImgOn;
  avatarImgOn = imgOn;
  if (ui.mood_glow != null) glowGain = ui.mood_glow;
  const newSvg = ui.avatar_svg || "";
  const svgChanged = newSvg !== avatarSvg;
  avatarSvg = newSvg;
  if (imgOn) {
    // 图片头像：圆框里塞 <img>（情绪辉光/色相环继续作用在框上）。
    // 一次渲染成 img 后，applyMood 的 emoji 轮询就不该再覆盖它；
    // 换了新图时靠 avatarURL() 的 ?v= 版本号让 img 重新拉
    setAvatarImg(av);
  } else if (avatarSvg) {
    // 手绘头像：圆框里塞小星自己画的 SVG（源码服务端已消毒）
    setAvatarSvg(av, true);
  } else if (ui.avatar_emoji) {
    av.textContent = ui.avatar_emoji;
  }
  if (flipped || (svgChanged && !imgOn)) repaintAvatars();   // 已有聊天气泡的头像一起刷
  const r = document.documentElement.style;
  const vars = ui.vars || {};
  for (const k in vars) r.setProperty(k, String(vars[k]));
  setThemeIcon(ui.background);
}

function addWanderBubble(w) {
  const row = document.createElement("div");
  row.className = "msg xiaoxing wander";
  const av = document.createElement("div");
  av.className = "avatar";
  av.style.width = av.style.height = "34px";
  av.style.fontSize = "18px";
  av.textContent = "💭";
  const col = document.createElement("div");
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = "（刚才没人说话，我自己想起了些事）\n" +
    w.thoughts.map(t => "· " + t).join("\n");
  col.appendChild(b);
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.appendChild(chip("", "心智游移·点亮 " + w.touched + " 条"));
  col.appendChild(meta);
  row.append(av, col);
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
  syncHero();
}

// ---------- 空态首页（hero）----------
// 用户裁决（2026-11-29）：只在聊天窗口一条消息都没有时展示，其余时刻
// 永远保持原样。判定基准 = 窗口 DOM 里有没有 .msg（含游移泡——游移也
// 算聊天记录），挂在全部消息写入点之后：addBubble / addWanderBubble /
// backfillTold / restoreHistory / clearChat。
let heroGoneTimer = 0;
function syncHero() {
  const hero = $("hero");
  if (!hero) return;
  const empty = !document.querySelector("#chat .msg");
  if (empty) {
    clearTimeout(heroGoneTimer);
    hero.hidden = false;
    requestAnimationFrame(() => hero.classList.add("on"));
    document.body.classList.add("hero-on");
  } else if (!hero.hidden || document.body.classList.contains("hero-on")) {
    hero.classList.remove("on");
    document.body.classList.remove("hero-on");
    clearTimeout(heroGoneTimer);
    heroGoneTimer = setTimeout(() => { hero.hidden = true; }, 500);
  }
}

// 空态数据渲染（refreshState 每 4s 调）：日期/问候/副标题/统计/游移/话题。
// hero 隐藏时也照常更新——纯 textContent 写入，零成本，省一套显隐分支
let lastTopic = "";
function renderHero(s) {
  const hero = $("hero");
  if (!hero) return;
  const d = new Date();
  const wk = "周" + "日一二三四五六"[d.getDay()];
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  $("heroDate").textContent = `${d.getMonth() + 1}月${d.getDate()}日 ${wk} · ${hh}:${mm}`;
  const h = d.getHours();
  const greet = h < 5 ? "夜深了" : h < 11 ? "早上好" : h < 13 ? "中午好" : h < 18 ? "下午好" : "晚上好";
  $("heroTitle").textContent = `${greet}，小星`;
  const p = s.mood ? s.mood.p : 0;
  const feel = p >= 0.35 ? "今天心情不错" : p <= -0.3 ? "今天心情有点低落" : "今天心情挺平静";
  $("heroSub").textContent = `${feel}，记了 ${s.n_obs_today != null ? s.n_obs_today : 0} 条，想聊聊什么？`;
  $("heroNFact").textContent = s.n_facts != null ? s.n_facts : "–";
  $("heroNObs").textContent = s.n_obs != null ? s.n_obs : "–";
  if (s.mood) {
    $("heroMood").textContent = s.mood.label;
    $("dtMood").textContent = "此刻 · " + s.mood.label;
  }
  // 头像：照片模式跟随侧栏头像的 img；手绘/emoji 模式落情绪表情
  const avImg = $("avatar") && $("avatar").querySelector("img");
  const hImg = $("heroAvaImg"), hEmoji = $("heroAvaEmoji");
  if (avImg && avImg.src) {
    if (hImg.src !== avImg.src) hImg.src = avImg.src;
    hImg.hidden = false; hEmoji.hidden = true;
  } else {
    hImg.hidden = true; hEmoji.hidden = false;
    hEmoji.textContent = s.mood ? s.mood.emoji : "🙂";
  }
  // 游移一行：有存货才亮（数据现成：s.wander.thoughts）
  const hw = $("heroWander");
  if (s.wander && s.wander.thoughts && s.wander.thoughts.length) {
    hw.textContent = "💭 刚才我在想：" + s.wander.thoughts[0];
    hw.hidden = false;
  } else hw.hidden = true;
  // 上次话题 chip：没有够分量的历史就整个藏掉
  lastTopic = s.last_topic || "";
  const cr = $("chipResume");
  if (lastTopic) {
    cr.textContent = "继续上次：" + (lastTopic.length > 14 ? lastTopic.slice(0, 14) + "…" : lastTopic);
    cr.hidden = false;
  } else cr.hidden = true;
}

// 模型是否已配置：refreshState 每 4s 刷新一次，调教台拿它做降级文案
// （没 Key 时解析只能走关键词，这不是用户的错，文案要说明白）
let llmOn = false;

async function refreshState() {
  try {
    const r = await fetch("/api/state");
    const s = await r.json();
    // 对账回填值班：最近的对话 told 超前于已画出的（= 有回复落库但页面
    // 没画过——典型场景：页面刷新杀掉了在途请求），拉增量补画
    if (!sending && s.last_told > lastToldId) backfillTold();
    applyMood(s.mood);
    applyUI(s.ui);
    if (s.wander && s.wander.t) {
      if (stateFirst) {
        lastWanderT = s.wander.t;          // 载入前已发生的游移不重播
        stateFirst = false;
      } else if (s.wander.t !== lastWanderT) {
        lastWanderT = s.wander.t;
        addWanderBubble(s.wander);
      }
    } else if (stateFirst) {
      stateFirst = false;
    }
    // 顶栏副标题只报记忆/经历数（用户裁决 2026-11-14：自我叙事不上顶栏，
    // 它在 🌱 成长面板的「自我认知」栏和给小星的提示词里继续存在）
    $("stateSub").textContent = `记忆 ${s.n_facts} 条 / 经历 ${s.n_obs} 条`;
    renderHero(s);                       // 空态首页数据（hero 隐藏时也照常刷）
    const llm = $("llmState");
    llmOn = !!s.llm.has_key;
    // 状态条元素已从页面删除（2026-11-29 用户裁决：删 foot-note）——
    // llmOn 这个「有没有 Key」标志位还要喂给语音/工具路径，轮询照常跑，
    // 只是 DOM 更新做了空值保护
    if (llm) {
      if (s.llm.has_key) {
        llm.textContent = `模型已配置（…${s.llm.tail} · ${s.llm.model}）`;
      } else {
        llm.textContent = "未配置 API Key —— 离线模式：记忆问答可用";
      }
    }
    const tts = $("ttsState");
    if (llm && tts && s.tts) {
      if (s.tts.state === "ready") {
        tts.textContent = `🔊 语音就绪（${s.tts.device}）`;
      } else if (s.tts.state === "failed") {
        tts.textContent = "🔇 语音不可用";
        tts.title = s.tts.error || "";
      } else if (!s.tts.supported) {
        tts.textContent = "🔇 未配置语音模型（见 voice/）";
      }
      // untried + supported：不写文案——语音由小星自己决定何时发，
      // 页面上没有「点一下念出来」的按钮，提示它反而误导
    }
  } catch (e) { /* 服务没起，忽略 */ }
}

// ---------- 设置弹窗 ----------
async function openSettings() {
  const r = await fetch("/api/settings");
  const s = await r.json();
  $("setKey").value = "";
  $("setKey").placeholder = s.has_key ? `已保存（尾号 ${s.tail}），留空保存=不变` : "粘贴 DashScope / 兼容接口的 Key（留空=清除）";
  $("setUrl").value = s.base_url || "";
  $("setModel").value = s.model || "";
  $("testResult").textContent = "";
  openMask("mask");
  openVoiceRefState();     // 音色区状态（当前用默认还是克隆）
}

async function saveSettings() {
  const payload = {
    base_url: $("setUrl").value.trim(),
    model: $("setModel").value.trim(),
  };
  const key = $("setKey").value.trim();
  if (key) payload.api_key = key;
  await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  $("mask").hidden = true;
  refreshState();
}

async function testConn() {
  $("testResult").textContent = "测试中…";
  $("testResult").className = "test-result";
  const r = await fetch("/api/settings/test", { method: "POST", body: "{}" });
  const s = await r.json();
  $("testResult").textContent = s.ok ? "✓ 连通（模型回了「" + (s.sample || "ok") + "」）"
                                      : "✗ " + (s.error || "失败");
  $("testResult").className = "test-result " + (s.ok ? "ok" : "bad");
}

// ---------- 记忆修正面板 ----------
const REL_LABEL = { 0: "亲眼", 1: "亲口", 2: "听说", 3: "推断", 4: "先验" };

async function openMemories() {
  openMask("memMask");
  const list = $("memList");
  let s;
  try {
    const r = await fetch("/api/memories");
    s = await r.json();
  } catch (e) {
    list.textContent = "（加载失败：" + e.message + "）";
    return;
  }
  list.innerHTML = "";
  if (!s.memories.length) {
    list.innerHTML = '<p class="hint">小星还没记住任何事实。聊几句「老王的电话是…」这样的句子试试。</p>';
    return;
  }
  for (const m of s.memories) {
    list.appendChild(memRow(m));
  }
}

// ---------- 撤回按钮的武装态 ----------
// 全局面板里最多只有一个按钮处于「确定撤回？」，避免连点两行时两处都红着，
// 也避免用户以为已经在撤回。超时 / 点别处 / 面板重绘，一律还原。
let _retractArmed = null;
let _retractTimer = 0;

function disarmRetract(btn) {
  if (!btn || _retractArmed !== btn) return;
  clearTimeout(_retractTimer);
  _retractTimer = 0;
  _retractArmed = null;
  btn.textContent = "撤回";
  btn.classList.remove("danger-armed");
}

function isRetractArmed(btn) { return _retractArmed === btn; }

function armRetract(btn) {
  disarmRetract(_retractArmed);          // 先把上一颗还原
  _retractArmed = btn;
  btn.textContent = "确定撤回？";
  btn.classList.add("danger-armed");
  _retractTimer = setTimeout(() => disarmRetract(btn), 3000);
}

// 点面板里任何别的地方（含遮罩、其他行）都解除武装。冒泡阶段监听 +
// 按钮自己 stopPropagation，才能区分「点它自己」和「点别处」。
document.addEventListener("click", () => {
  if (_retractArmed && document.body.contains(_retractArmed)) disarmRetract(_retractArmed);
});

function memRow(m) {
  const row = document.createElement("div");
  row.className = "mem-row" + (m.status !== "active" ? " dimmed" : "");

  const text = document.createElement("div");
  text.className = "mem-text";
  const ent = document.createElement("b");
  ent.textContent = m.entity;
  const val = document.createElement("span");
  val.className = "mem-val";
  val.textContent = m.value;
  text.append(ent, document.createTextNode("." + m.predicate + " = "), val);
  row.appendChild(text);

  const meta = document.createElement("div");
  meta.className = "mem-meta";
  meta.appendChild(chip("src", REL_LABEL[m.rel] || "来源?"));
  if (m.source) meta.appendChild(chip("", m.source));
  if (m.status !== "active") meta.appendChild(chip("stale", m.status === "superseded" ? "已被新值取代" : "已撤回"));
  row.appendChild(meta);

  const actions = document.createElement("div");
  actions.className = "mem-actions";
  const btnFix = document.createElement("button");
  btnFix.className = "ghost";
  btnFix.textContent = "改值";
  btnFix.onclick = () => editMemValue(row, val, m);
  const btnRetract = document.createElement("button");
  btnRetract.className = "ghost";
  btnRetract.textContent = "撤回";
  // 双击确认，不用 confirm()：2026-11-21 用户实测 + 2026-12-01 复测，原生
  // confirm 在微信内置浏览器/无头/扩展注入页会被静默拒掉返回 false——点了
  // 按钮什么都不发生（不是"点了没反应"的错觉，是服务端一个请求都没发）。
  // 与「清空聊天窗口」同一套武装态：第一击把按钮变成红色「确定撤回？」，
  // 3 秒内再点一次才真的发请求；点别处/超时自动还原。
  const dis = () => disarmRetract(btnRetract);
  btnRetract.onclick = async (e) => {
    e.stopPropagation();        // 别让本次点击冒到 document 上把自己解除武装
    if (!isRetractArmed(btnRetract)) {
      armRetract(btnRetract);
      btnRetract.title = `撤回「${m.entity}.${m.predicate} = ${m.value}」——从此小星不再提起这条（原话仍在经历层留底）`;
      return;
    }
    dis();
    btnRetract.disabled = true;
    btnRetract.textContent = "撤回中…";
    try {
      const r = await fetch("/api/forget", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fact_id: m.fact_id }),
      });
      const s = await r.json();
      // ok=false 只有两种：这条已经被撤过/不存在。都算"目的已达到"，但
      // 说明面板是旧的，重新拉一遍即可——不弹错误打扰。
      if (!s.ok && !s.retracted) showToast("这条已经不在记忆里了，刷新看看");
    } catch (e) {
      showToast("撤回失败：" + (e.message || "网络异常"));
      btnRetract.disabled = false;
      btnRetract.textContent = "撤回";
      btnRetract.classList.remove("danger-armed");
      return;
    }
    openMemories();
    refreshState();
  };
  actions.append(btnFix, btnRetract);
  row.appendChild(actions);
  return row;
}

function editMemValue(row, valSpan, m) {
  const val = row.querySelector(".mem-val");
  const input = document.createElement("input");
  input.className = "mem-input";
  input.value = m.value;
  val.replaceWith(input);
  input.focus(); input.select();
  const done = async (save) => {
    if (save && input.value.trim() && input.value.trim() !== m.value) {
      await fetch("/api/correct", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fact_id: m.fact_id, value: input.value.trim() }),
      });
      openMemories();
      refreshState();
      return;
    }
    input.replaceWith(val);          // 取消：还原显示
  };
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") done(true);
    if (e.key === "Escape") done(false);
  });
  input.addEventListener("blur", () => done(true));
}

// ---------- 绑定与启动 ----------
$("btnSend").addEventListener("click", send);
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
// ---------- 成长面板：性格特质 / 信任 / 自我叙事（/api/persona，只读视图） ----------
const GROW_TRAITS = ["O", "C", "E", "A", "N"];
const GROW_TNAME = { O: "开放", C: "尽责", E: "外向", A: "宜人", N: "神经质" };
const PAD_NAME = ["效价", "唤醒", "支配"];

const f2 = (v) => (v >= 0 ? "+" : "") + Number(v).toFixed(2);

function growSec(title) {
  const sec = document.createElement("div");
  sec.className = "grow-sec";
  const h = document.createElement("h3");
  h.textContent = title;
  sec.appendChild(h);
  return sec;
}

function growBar(v) {                      // v ∈ [-1,1] → 10 格方块条
  const filled = Math.round((v + 1) / 2 * 10);
  let bar = "";
  for (let i = 0; i < 10; i++) bar += i < filled ? "▌" : "░";
  return bar;
}

// App Store 式折叠（HIG 截断铁律的正面解：数据全文保留，折叠只是显示
// 决策——超过 maxLines 才出现底部渐隐 + 「展开」按钮，展开就地动画）。
// 2026-11-29 苹果化：此前 card-now 截 200 字 / 每段截 60 字且无展开口子，
// 用户看到的就是「文字被移除」。
function makeCollapsible(box, maxLines) {
  if (box._foldBtn) { box._foldBtn.remove(); box._foldBtn = null; }   // 重开弹窗别叠旧按钮
  box.classList.remove("folded", "unfolded");
  box.style.maxHeight = "";
  const lh = parseFloat(getComputedStyle(box).lineHeight) || 20;
  const collapsed = Math.round(lh * maxLines);
  if (box.scrollHeight <= collapsed + lh) return;    // 放得下：不装（按钮只在超长时出现）
  box.classList.add("folded");
  box.style.maxHeight = collapsed + "px";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "fold-btn";
  btn.textContent = "展开";
  btn.addEventListener("click", () => {
    const open = box.classList.toggle("unfolded");
    btn.textContent = open ? "收起" : "展开";
    box.style.maxHeight = open ? box.scrollHeight + "px" : collapsed + "px";
  });
  box.after(btn);
  box._foldBtn = btn;
}

// 成长面板分组披露（HIG 渐进披露）：节标题可点，次要节默认收起
function makeSectionCollapsible(sec, collapsed) {
  const h = sec.querySelector("h3");
  const bodyDiv = document.createElement("div");
  bodyDiv.className = "grow-body";
  while (h.nextSibling) bodyDiv.appendChild(h.nextSibling);
  sec.appendChild(bodyDiv);
  sec.classList.add("fold-sec");
  if (!collapsed) sec.classList.add("open");
  h.addEventListener("click", () => sec.classList.toggle("open"));
}

// ---------- 弹窗 sheet 化（iOS sheet 语义，2026-11-29 苹果化）----------
// .open 进出场由 --ease-spring 驱动；补上苹果 sheet 的标配：遮罩点击关
// 闭 + Esc 关最上层（此前两者都没有，只能找 ✕）。
// ⚠ 五个 mask 在 HTML 里天生带 hidden 属性——open/close 必须**同时管
// hidden 位**，否则被安全网 .mask[hidden]{display:none} 压成永远看不见
// （实测踩坑：只切类不动 hidden，按钮「按了没反应」）。closeMask 延迟
// 落 hidden 是给退场过渡留 200ms（dur-fast=.18s），提前重开则跳过。
const MASK_IDS = ["cardMask", "tuneMask", "growMask", "memMask", "mask"];  // 后开在上
function openMask(id) {
  const m = $(id);
  m.hidden = false;
  m.classList.add("open");
}
function closeMask(id) {
  const m = $(id);
  m.classList.remove("open");
  setTimeout(() => { if (!m.classList.contains("open")) m.hidden = true; }, 200);
}
function maskOpen(id) { return $(id).classList.contains("open") && !$(id).hidden; }
for (const id of MASK_IDS) {
  $(id).addEventListener("click", (e) => { if (e.target === $(id)) closeMask(id); });
}
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  for (const id of MASK_IDS) if (maskOpen(id)) { closeMask(id); return; }
});

// grabber（sheet 把手）：桌面用点击代替拖拽，三档高度循环——iOS detent
// 语义（默认 80vh / 全高 90vh / 紧凑 60vh）
const DETENTS = ["", "detent-tall", "detent-half"];
for (const id of ["memMask", "cardMask"]) {
  const modal = $(id).querySelector(".modal");
  const g = document.createElement("div");
  g.className = "grabber";
  g.title = "点一下切换高度（默认 / 全高 / 紧凑）";
  g.addEventListener("click", () => {
    // 无类 = 默认档（findIndex 会给 -1，必须归位到 0——否则 (−1+1)%3=0
    // 永远指回默认档，从默认档永远出不去；深测 2026-11-29 实测抓到）
    const at = modal.classList.contains("detent-half") ? 2
             : modal.classList.contains("detent-tall") ? 1 : 0;
    const next = DETENTS[(at + 1) % DETENTS.length];
    modal.classList.remove(...DETENTS.filter(Boolean));
    if (next) modal.classList.add(next);
  });
  modal.prepend(g);
}

// ---------- 收起态悬停提示（JS 浮层）----------
// 为什么不用 CSS ::before：侧栏有三层 overflow 裁剪（.gear→.side-nav→
// .side），伪元素定位到栏外必被吞（overflow-x:hidden 与 visible 不能共
// 存）。单个浮层元素挂 body，fixed 定位跟随目标行，只在收起态出现。
const sideTip = document.createElement("div");
sideTip.className = "side-tip";
sideTip.hidden = true;
document.body.appendChild(sideTip);
let sideTipFor = null;
// 浮动层统一钳位：fixed 定位的左/上坐标是**布局视口**坐标系，页面一缩放
// （visualViewport.scale > 1 / offset 非 0）布局坐标就可能落在眼前可视矩形
// 之外——菜单、提示条会被推到屏幕外，用户点开看不着（2026-12-01 用户实测：
// 「别的能点开的都是这样，缩放的时候会出现这个情况」）。
// 返回布局坐标系里安全的位置，保证元素整个落在可视矩形内。
function vvBox() {
  const vv = window.visualViewport;
  return vv
    ? { l: vv.offsetLeft, t: vv.offsetTop, w: vv.width, h: vv.height }
    : { l: 0, t: 0, w: window.innerWidth, h: window.innerHeight };
}
function clampFloat(el, left, top, pad = 8) {
  const v = vvBox();
  const w = el.offsetWidth, h = el.offsetHeight;
  const x = Math.max(v.l + pad, Math.min(left, v.l + v.w - w - pad));
  const y = Math.max(v.t + pad, Math.min(top, v.t + v.h - h - pad));
  return { x, y };
}
function sideTipShow(el) {
  if (!sideNav.classList.contains("collapsed")) return;
  const tip = el.dataset.tip;
  if (!tip) return;
  sideTip.textContent = tip;
  sideTip.hidden = false;
  sideTip.style.opacity = "0";
  sideTip.style.transform = "translateY(-50%) translateX(-6px)";
  const r = el.getBoundingClientRect();
  // translateY(-50%)：视觉上下边界是 top∓h/2，钳位要按这个算
  const h = sideTip.offsetHeight;
  const v = vvBox();
  let left = r.right + 14;
  let top = r.top + r.height / 2;
  left = Math.max(v.l + 8, Math.min(left, v.l + v.w - sideTip.offsetWidth - 8));
  top = Math.max(v.t + 8 + h / 2, Math.min(top, v.t + v.h - 8 - h / 2));
  sideTip.style.left = left + "px";
  sideTip.style.top = top + "px";
  requestAnimationFrame(() => {           // 下一帧滑入，过渡才生效
    if (sideTipFor === el) {
      sideTip.style.opacity = "1";
      sideTip.style.transform = "translateY(-50%) translateX(0)";
    }
  });
  sideTipFor = el;
}
function sideTipHide() {
  sideTipFor = null;
  sideTip.hidden = true;
}

// ---------- 缩放让位（2026-11-30 用户裁决：窄窗平滑只留关键信息）----------
// 侧栏和右栏是 fixed 覆盖层，不参与 .main 布局，所以内容列永远按 100vw
// 算尺寸 —— 窗口一窄就直接钻到面板底下（用户实测 880px 时 hero 标题被
// 导航栏裁掉左半）。这里把两条轨道的真实占位写进 --rail-l / --rail-r，
// CSS 在使用点取 max 让位；左右取同一个 max ⇒ 内容盒中心恒为 50vw ⇒
// .composer 的 left:50vw 与 .hero 的居中锚点一个字都不用改。
// 四级判据刻意分开，混用会变成反馈环（自动收栏让可用宽突增、内容撑回来，
// 实测 860↔880 之间来回横跳）：
//   ⓪ 窗口宽 → 两侧都展开时还装得下统计卡吗？装不下就先收两条栏（最高优先）
//   ① 窗口宽 → 决定「右栏让不让位」
//   ② 右栏让完后的可用宽 → 决定「侧栏收不收成图标轨」
//   ③ 两边都让完的可用宽 → 决定内容阶梯 s1~s9
// 手动状态优先：localStorage 有明确记录（"1"=收起 / ""=展开）就按记录来，
// 只有从没动过（null）才自动。唯一的例外是 ⓪——内容连统计卡都装不下时，
// 记录里的「展开」也不采用：这时按钮已经置灰（body.rail-locked），
// 点也点不开，见 railLocked。
const RAIL = { lOpen: 232, lIcon: 80, rOpen: 240, rShrink: 12 };
const TINY_VW = 1180;      // 右栏自动让位阈值（12+216+12 在 1180 以下开始压内容）
const NARROW_AVAIL = 520;  // 右栏让位后可用宽不足此值 → 侧栏收成 56px 图标轨
// 统计卡（记忆 / 经历 / 心情）单行所需的 inner，实测 470 —— 和下面 s1 同源。
// 用户 2026-11-30 裁决：卡被挤到装不下的时候，先把左右两条展开栏收起来，
// 把宽度让给内容，而不是直接把卡隐掉。
const CARD_MIN = 470;
// 两栏都收到底之后还剩的内容宽（= 卡的「保底可用宽」）。
// 判据必须是「两栏收起」，不能是「两栏展开」：卡显不显示看的是收起后的
// 宽度，若用展开宽度判锁定，会留出一整段「卡还在、按钮却被隐了」的死区
// （用户 2026-11-30 21:00 实测反馈：「再出现这个的时候也没有展开的标签」）。
function shutInner(vw) {
  return Math.min(600, vw * 0.94, vw - 2 * Math.max(RAIL.lIcon, RAIL.rShrink) - 24);
}
// 最近一次算出来的「视觉开合状态」。点击要用它而不是 classList —— 自动让位
// 只加 body.tiny / body.narrow，不改 .closed / .collapsed，按 class 判断会
// 出现「看着是收起的，点一下反而更收」。{ side: 已收成图标轨, detail: 已滑出 }
let railShut = { side: false, detail: false };
// 窄到「两条栏都收到底也装不下统计卡」时置真：展开按钮直接隐掉、不响应
//（用户 2026-11-30「缩放到这样了他还是能展开」+「禁用的时候给隐藏掉让人看
// 不到这个字，不需要弹提醒」）。判据只用窗口宽 ⇒ 不会和轨道互相反馈。
let railLocked = false;
function railManual(key) {
  try {
    const v = localStorage.getItem(key);
    return v === "1" ? true : v === "" ? false : null;   // null = 从没手动干预过
  } catch (e) { return null; }                            // 隐私模式按自动处理
}
function updateRails() {
  const vw = window.innerWidth;
  const sideSaved = railManual("sideCollapsed");
  const detailSaved = railManual("detailClosed");
  // ⓪ 最高优先：用户 2026-11-30 裁决「在这个消失的时候关闭左右两边的展开
  //    栏」—— 卡片的消失必须发生在两栏都收起之后，而不是靠隐卡片来解决拥挤。
  //    锁定（隐两侧按钮）的判据是「两栏都收到底还剩多少」，不是「两栏都展开
  //    还剩多少」：用展开宽会在 654~974 把两栏收起来 → 卡刚好装得下 → 卡显示，
  //    但按钮因为是 forced 被隐掉，于是出现「卡在、展开标签没了」的死区
  //    （用户 2026-11-30 21:00 截图反馈，CSS 宽约 672px 正落在死区里）。
  //    用收到底的宽度：卡只要还在（inner≥470）按钮就一定在；卡真装不下
  //    （vw<654）时按钮才隐，语义对齐用户原话。判据只用窗口宽 ⇒ 不和 ①② 结环。
  railLocked = shutInner(vw) < CARD_MIN;
  //    「强制收起」只在锁定带（连收到底都装不下卡）生效。654~974 这段不强制：
  //    交给 ① ② 的正常自动判据（它们本来就会把两栏收起来），用户手动点开就
  //    让他开 —— 卡会按 s1 让位、按钮仍在，随时能点回来，不会有「点了没反应」
  //    的死结。真正无解的那段（<654）才锁。
  const forced = railLocked;
  // ① 右轨：手动记录优先，否则窄窗自动滑出
  const rClosed = forced ? true : (detailSaved === null ? vw < TINY_VW : detailSaved);
  const rRail = rClosed ? RAIL.rShrink : RAIL.rOpen;
  // ② 左轨：判据是「右轨让完后的可用宽」，不是窗口宽
  const rest = vw - 2 * Math.max(RAIL.lOpen, rRail);
  const lIcon = forced ? true : (sideSaved === null ? rest < NARROW_AVAIL : sideSaved);
  const lRail = lIcon ? RAIL.lIcon : RAIL.lOpen;
  const root = document.documentElement.style;
  root.setProperty("--rail-l", lRail + "px");
  root.setProperty("--rail-r", rRail + "px");
  // ③ 内容阶梯：必须用「内容盒实际宽度」判，不能用窗口宽也不能直接用
  //    avail —— inner 还会被 94vw 和 600px 上限夹（CSS 三参 min 同式）。
  //    实测：520px 窗口 avail=360 但 inner=336，副标题在 336 已折两行，
  //    用 avail 判会漏掉这一档。
  const avail = vw - 2 * Math.max(lRail, rRail);
  const inner = Math.min(600, vw * 0.94, avail - 24);
  const b = document.body.classList;
  b.toggle("tiny", rClosed);
  b.toggle("narrow", lIcon);
  b.toggle("rail-locked", railLocked);   // 置灰两侧展开钮，见下
  railShut = { side: lIcon, detail: rClosed };   // 供点击判据用（见声明处注释）
  // 阈值全部来自逐像素实测（380→1440 每 20px 扫一遍，看折行/溢出/重叠）。
  // 每个数字都是「该档位 chip 行实际需要的最小 inner」再加几像素余量：
  //   三颗全称 228+102+102+2gap=456 · 三颗"继续上次"=330 · 三颗"继续"=302
  //   resume 淡出后两颗=216 · 收紧内边距后两颗=176
  //   副标题一行 350（inner≈340 时开始折两行，比 chip 更早折）
  // 每档必须比下一档窄之后仍装得下，否则档位之间的空隙就会折行。
  b.toggle("s1", inner < 470);   // 统计卡让位（3 格挤一排不划算，右栏有同数据）
  b.toggle("s2", inner < 458);   // resume 文案 → "继续上次"
  b.toggle("s3", inner < 356);   // 副标题让位（最先折行的文字，比 chip 早让）
  b.toggle("s4", inner < 336);   // resume → "继续"
  b.toggle("s5", inner < 308);   // resume 整颗淡出
  b.toggle("s6", inner < 236);   // 日期行让位
  b.toggle("s7", inner < 228);   // 余下两颗收紧内边距（102→82：82*2+2gap=188）
  b.toggle("s8", inner < 252);   // 再收（→74）并缩缝到 8；头像改上下排（横排 64+18 加 28px 标题要 246 才不折）
  b.toggle("s9", inner < 164);   // 手机竖屏兜底：两颗粒居中竖排

  // 按钮语义跟「视觉上的开合」走，不跟 class 走：自动让位时 class 没变，
  // 但面板已经滑出视口 / 侧栏已经是图标轨。沿用 class 会出现「看着是收起、
  // 提示却写收起导航」的错位。用 getElementById 而非 btnSide/btnDetail ——
  // 这两个 const 在下面才声明，初始化路径里 updateRails 会先跑到（TDZ）。
  const bs = document.getElementById("btnSide");
  const bd = document.getElementById("btnDetail");
  const sideTipText = railLocked ? "窗口太窄，展开装不下" : lIcon ? "展开导航" : "收起导航";
  const detTipText = railLocked ? "窗口太窄，展开装不下" : rClosed ? "展开情绪详情" : "收起情绪详情";
  if (bs) {
    bs.dataset.tip = sideTipText;
    bs.setAttribute("aria-label", sideTipText);
    bs.setAttribute("aria-disabled", railLocked ? "true" : "false");
  }
  if (bd) {
    bd.setAttribute("aria-label", detTipText);
    bd.setAttribute("aria-disabled", railLocked ? "true" : "false");
  }
}

// ---------- 左侧导航栏收放（2026-11-29 布局重构）----------
// 双相位编排（收起=字先隐→栏变窄；展开=栏先宽→字后现）全部由 CSS 的
// transition-delay 分状态表达，这里只切 .collapsed 一个类。状态记
// localStorage 跨会话。
const sideNav = $("sideNav");
const btnSide = $("btnSide");
function applySide(collapsed) {
  sideNav.classList.toggle("collapsed", collapsed);
  const tip = collapsed ? "展开导航" : "收起导航";
  btnSide.dataset.tip = tip;
  btnSide.setAttribute("aria-label", tip);
  sideTipHide();
  try { localStorage.setItem("sideCollapsed", collapsed ? "1" : ""); } catch (e) { /* 隐私模式忽略 */ }
  updateRails();   // 手动收/展也改写轨道占位（手动态优先，见 updateRails 上方注释）
}
btnSide.addEventListener("click", () => {
  // 窄到两条栏同时展开就装不下统计卡时，展开钮已被 CSS 隐掉并置
  // pointer-events:none，鼠标点不到；这里只兜键盘回车/空格 —— 静默吞掉，
  // 不弹提示（用户 2026-11-30「不需要弹那个提醒」）。
  if (railLocked) return;
  // 判据用 railShut 而不是 .collapsed —— 自动收成图标轨时 .collapsed 没被
  // 置上，按 class 判断会算成「本来就没收」，点一下反而收得更狠。
  applySide(!railShut.side);
});
try { if (localStorage.getItem("sideCollapsed") === "1") applySide(true); } catch (e) { /* 同上 */ }

// ---------- 右侧详情栏（心情 / 记忆计数 / PAD 罗盘）----------
// fixed 覆盖层从右滑入滑出；开关固定右上角（与左侧头像齐平），不随面板
// 滑走。面板状态记 localStorage；首访窄窗默认收起（宽屏默认展开）。
const detailPanel = $("detailPanel");
const btnDetail = $("btnDetail");
function applyDetail(closed) {
  detailPanel.classList.toggle("closed", closed);
  btnDetail.setAttribute("aria-label", closed ? "展开情绪详情" : "收起情绪详情");
  try { localStorage.setItem("detailClosed", closed ? "1" : ""); } catch (e) { /* 隐私模式忽略 */ }
  updateRails();   // 右栏开合改变右轨占位
}
btnDetail.addEventListener("click", () => {
  if (railLocked) return;   // 同上：CSS 已隐掉并禁用指针，这里兜键盘，静默
  // 同 btnSide：自动让位只加 body.tiny，不改 .closed，按 class 判断会反过来。
  applyDetail(!railShut.detail);
});
try {
  const savedDetail = localStorage.getItem("detailClosed");
  if (savedDetail === "1" || (savedDetail === null && window.innerWidth < 960)) applyDetail(true);
} catch (e) { /* 同上 */ }

// 缩放：一帧内多次 resize 只算一次（拖窗口会连发几十个事件，逐次写 CSS
// 变量会触发几十次布局）。两个 apply 已经在初始化时各自调过一次
// updateRails，这里只补首帧之后的持续监听。
let railRaf = 0;
window.addEventListener("resize", () => {
  if (railRaf) return;
  railRaf = requestAnimationFrame(() => { railRaf = 0; updateRails(); });
});
updateRails();   // 首帧兜底：两个 apply 可能都没走（状态全是默认值时）

// 视口同步：把**可视视口**（visualViewport）写进 --vvw/--vvh/--vvx/--vvy，
// 弹窗族拿它算宽高（style.css 的 .mask/.modal/.mem-modal/.tune-modal/
// .card-modal）。为什么不用 vw/vh：那是布局视口，页面缩放（Cmd+/-、
// 手机双指放大、浏览器缩放）或地址栏收放时它都不变，而用户眼前能看见
// 的区域变了——2026-12-01 用户实测：缩放到可视宽 529px 时，弹窗还按
// 布局宽 640px 铺，右边和底部直接被切掉。
// scroll 也要听：放大后可视矩形可能停在非零偏移，遮罩得跟着挪，
// 否则点关闭会落在视口外。
function syncViewport() {
  const vv = window.visualViewport;
  const r = document.documentElement.style;
  if (vv) {
    r.setProperty("--vvw", vv.width + "px");
    r.setProperty("--vvh", vv.height + "px");
    r.setProperty("--vvx", vv.offsetLeft + "px");
    r.setProperty("--vvy", vv.offsetTop + "px");
  } else {                      // 老浏览器：退回布局视口，行为同旧版
    r.setProperty("--vvw", window.innerWidth + "px");
    r.setProperty("--vvh", window.innerHeight + "px");
    r.setProperty("--vvx", "0px");
    r.setProperty("--vvy", "0px");
  }
}
syncViewport();
if (window.visualViewport) {
  // resize 高频（拖动缩放时每帧都发），rAF 合并；scroll 同样
  let vvRaf = 0;
  const onVV = () => {
    if (vvRaf) return;
    vvRaf = requestAnimationFrame(() => { vvRaf = 0; syncViewport(); });
  };
  window.visualViewport.addEventListener("resize", onVV);
  window.visualViewport.addEventListener("scroll", onVV);
} else {
  window.addEventListener("resize", syncViewport);
}

for (const el of document.querySelectorAll(".side .gear, .side .side-toggle")) {
  el.addEventListener("mouseenter", () => sideTipShow(el));
  el.addEventListener("mouseleave", sideTipHide);
}

// 通用 toast（控件层玻璃 + 弹簧滑入）：底部居中、到点自灭、可提前撤下。
// 替代旧 cam-toast 单件与 alert()——同步 alert 会阻塞渲染线程，不苹果。
function showToast(msg, ms = 4200) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  document.body.appendChild(t);
  requestAnimationFrame(() => t.classList.add("in"));   // 下一帧再滑入，过渡才生效
  const kill = () => { t.classList.remove("in"); setTimeout(() => t.remove(), 280); };
  t._timer = setTimeout(kill, ms);
  return t;
}
function dismissToast(t) {
  if (!t) return;
  clearTimeout(t._timer);
  t.classList.remove("in");
  setTimeout(() => t.remove(), 280);
}

async function openGrowth() {
  openMask("growMask");
  const body = $("growBody");
  let p;
  try {
    const r = await fetch("/api/persona");
    p = await r.json();
  } catch (e) {
    body.textContent = "（加载失败：" + e.message + "）";
    return;
  }
  body.innerHTML = "";

  // 特质条：出厂种子 → 现在。动过的标出来——「被经历塑造过」要看得见
  const secT = growSec("性格特质（被经历慢慢塑造）");
  const tlist = document.createElement("div");
  tlist.className = "grow-traits";
  for (const k of GROW_TRAITS) {
    const drift = p.traits[k] - p.seed[k];
    const moved = Math.abs(drift) >= 0.05;
    const row = document.createElement("div");
    row.className = "grow-trait" + (moved ? " moved" : "");
    const name = document.createElement("span");
    name.className = "grow-tname";
    name.textContent = GROW_TNAME[k];
    const bar = document.createElement("code");
    bar.textContent = growBar(p.traits[k]);
    const note = document.createElement("span");
    note.className = "grow-tdrift";
    note.textContent = moved
      ? `出厂 ${f2(p.seed[k])} → 现在 ${f2(p.traits[k])} ${drift > 0 ? "↑" : "↓"}`
      : `出厂设定 ${f2(p.seed[k])}`;
    // 卡带来的份额单独标注（card_trait_sum 来自 directive 账本 source=card）
    // f2 对正数自带「+」，这里别再加一个（曾渲染成「卡 ++0.22」）
    const cs = p.card_trait_sum && p.card_trait_sum[k];
    if (cs) {
      const tag = document.createElement("span");
      tag.className = "grow-tcard";
      tag.textContent = `卡 ${f2(cs)}`;
      tag.title = "人设卡带来的性格份额（撕卡会回收）";
      row.append(name, bar, note, tag);
    } else {
      row.append(name, bar, note);
    }
    tlist.appendChild(row);
  }
  secT.appendChild(tlist);
  body.appendChild(secT);

  // 三观信条：他郑重收下的道理（你教的 / 听人说的）——成长层第四本账
  const secC = growSec("三观信条（你教他的，他带着说话）");
  if (p.creeds && p.creeds.length) {
    const clist = document.createElement("div");
    clist.className = "grow-traits";
    for (const c of p.creeds) {
      const row = document.createElement("div");
      row.className = "grow-trait";
      const name = document.createElement("span");
      name.className = "grow-tname";
      name.textContent = "「" + c.text + "」";
      const note = document.createElement("span");
      note.className = "grow-tdrift";
      const SRC_NAME = { user: "你教的", reported: "听人说的",
                         experience: "他自己悟的" };   // 三分支，防阶段二新来源被错标
      note.textContent = (SRC_NAME[c.source] || "你教的")
        + ` · 信 ${c.strength.toFixed(2)}`;   // 水位不是增量，别用带符号的 f2
      row.append(name, note);
      clist.appendChild(row);
    }
    secC.appendChild(clist);
  } else {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "还没有——对他说「记住，做人要诚实」这样的大白话道理，他郑重收下一条。";
    secC.appendChild(hint);
  }
  body.appendChild(secC);

  // 当前人设卡（第六本账）：面板此前从未展示卡本体（snapshot 一直返回
  // p.card 但前端没读过）——补上苹果式的摘要 + 入口：字数 + 开头摘句，
  // 「查看 / 更换」进人设卡弹窗（全文与分段在那里按渐进披露展开）。
  if (p.card && p.card.n) {
    const secCard = growSec("当前人设卡");
    const excerpt = (p.card.leading
      || (p.card.sections && p.card.sections[0] && p.card.sections[0].text)
      || p.card.text || "").replace(/\s+/g, " ").slice(0, 48);
    const info = document.createElement("div");
    info.className = "grow-line";
    info.textContent = p.card.n + " 字 · "
      + (excerpt ? excerpt + (excerpt.length >= 48 ? "…" : "") : "（空卡）");
    const crow = document.createElement("div");
    crow.className = "modal-actions";
    const cbtn = document.createElement("button");
    cbtn.className = "ghost";
    cbtn.textContent = "查看 / 更换";
    cbtn.addEventListener("click", openCard);
    crow.appendChild(cbtn);
    secCard.append(info, crow);
    body.appendChild(secCard);
  }

  // 情绪底色：出厂基线 → 此刻基线（性格 + 昼夜节律——凌晨和傍晚不一样）
  if (p.mu_now) {
    const secM = growSec("情绪底色（性格定基调，昼夜节律微调）");
    const mlist = document.createElement("div");
    mlist.className = "grow-traits";
    p.mu_now.forEach((now, i) => {
      const row = document.createElement("div");
      row.className = "grow-trait";
      const name = document.createElement("span");
      name.className = "grow-tname";
      name.textContent = PAD_NAME[i];
      const note = document.createElement("span");
      note.className = "grow-tdrift";
      note.textContent = `出厂 ${f2(p.mu[i])} → 此刻 ${f2(now)}（此刻是说话的底色）`;
      row.append(name, note);
      mlist.appendChild(row);
    });
    secM.appendChild(mlist);
    makeSectionCollapsible(secM, true);   // 次要节默认收起（HIG 渐进披露）
    body.appendChild(secM);
  }

  // 信任：数值条 + 关系 stance（和提示词里同一套阈值）
  const secR = growSec("对我们的关系");
  const trow = document.createElement("div");
  trow.className = "grow-trust";
  const bar = document.createElement("div");
  bar.className = "grow-bar";
  const fill = document.createElement("i");
  fill.style.width = Math.round(p.trust * 100) + "%";
  bar.appendChild(fill);
  const stance = p.trust < 0.4 ? "有点戒备" : p.trust > 0.75 ? "很亲近，可以开玩笑" : "当朋友处";
  const tlabel = document.createElement("span");
  tlabel.className = "grow-tdrift";
  tlabel.textContent = `信任 ${f2(p.trust)} · ${stance}`;
  trow.append(bar, tlabel);
  secR.appendChild(trow);
  body.appendChild(secR);

  // 成长阶段 + 距下一阶段
  const secS = growSec("成长阶段");
  const sline = document.createElement("p");
  sline.className = "grow-line";
  let s = `当前：${p.stage}`;
  if (p.next) {
    const gap = [];
    if (p.next.turns) gap.push(`${p.next.turns} 轮对话`);
    if (p.next.days) gap.push(`${p.next.days} 天`);
    if (p.next.topics) gap.push(`${p.next.topics} 个新话题`);
    if (gap.length) s += ` · 距下一阶段还差 ${gap.join("、")}`;
  }
  sline.textContent = s;
  secS.appendChild(sline);
  makeSectionCollapsible(secS, true);     // 次要节默认收起（HIG 渐进披露）
  body.appendChild(secS);

  // 自我叙事：他自己说出口的「我变了」
  const secN = growSec("自我认知（他自己说出口的）");
  if (p.narrs && p.narrs.length) {
    const ul = document.createElement("ul");
    ul.className = "grow-narrs";
    for (const n of p.narrs) {
      const li = document.createElement("li");
      li.textContent = n;
      ul.appendChild(li);
    }
    secN.appendChild(ul);
  } else {
    const hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = "还没有——特质相对出厂变化累计到 0.1 时，他会自己说出「我变了」。";
    secN.appendChild(hint);
  }
  body.appendChild(secN);

  if (p.last_shaped) {
    const ts = parseFloat(p.last_shaped);
    if (ts > 0) {
      const foot = document.createElement("p");
      foot.className = "hint";
      foot.textContent = `上次塑形：${new Date(ts * 1000).toLocaleString()}`;
      body.appendChild(foot);
    }
  }
}

// ---------- 调教台：用大白话教他一个新习惯（第五本账 directive） ----------
// 两段式：先解析成草案（不落库，存进程内存 + 10 分钟 TTL），用户确认后才
// 真的落地。为什么不一键直达——解析可能理解错，性格是慢变量，改错了要
// 花时间去撤；先给用户看一眼成本极低，改错了成本极高。
const TUNE_TNAME = { O: "开放", C: "尽责", E: "外向", A: "宜人", N: "神经质" };
const TUNE_FNAME = { talkativeness: "话多话少", patience: "耐性", breadth: "联想宽窄" };
let tuneDraftId = "";

function openTune(seed) {
  openMask("tuneMask");
  tuneStep(1);
  if (typeof seed === "string") $("tuneText").value = seed;
  tuneGuard();
  $("tuneText").focus();
  tuneList();
}

// 切换步骤：三段都是一个 section，靠 [hidden] 显隐（CSS 有配套 [hidden] 规则）
function tuneStep(n) {
  for (const i of [1, 2, 3]) $("tuneStep" + i).hidden = (i !== n);
  if (n === 1) { $("tuneResult").textContent = ""; }
}

// 输入状态：字符计数 + 「看看他会怎么理解」的可用性 + 无 Key 的降级提示。
// 降级文案纪律：不说「失败/错误/无法解析」，只说「这次只能按关键词拆」——
// 用户没做错事，是这台机器没配 Key。
function tuneGuard() {
  const t = $("tuneText").value;
  $("tuneCount").textContent = t.length + " / 400";
  $("btnTuneTry").disabled = t.trim().length === 0;
  const off = !llmOn;                 // llmState 轮询里已经算好了「有没有 Key」
  $("tuneMode").textContent = off ? "（没配 API Key：这次只能按关键词拆）" : "";
}

async function tuneParse() {
  const text = $("tuneText").value.trim();
  if (!text) return;
  $("btnTuneTry").disabled = true;
  $("tuneResult").textContent = "他在读你这句话…";
  let d;
  try {
    const r = await fetch("/api/tune/parse", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    d = await r.json();
  } catch (e) {
    return tuneFail("（没连上：" + e.message + "）");
  }
  if (d.error === "empty") return tuneFail("先写一句你想让他改的地方。");
  if (d.error === "too-long") return tuneFail("太长了（" + d.got + " 字），一次最多 " + d.limit + " 字。");
  if (d.error) return tuneFail("（没拆开：" + d.error + "）");
  tuneDraftId = d.draft_id;
  $("btnTuneTry").disabled = false;
  $("tuneResult").textContent = "";
  tuneRenderDraft(d);
  tuneStep(2);
}

function tuneFail(msg) {
  $("btnTuneTry").disabled = false;
  const box = $("tuneResult");
  box.textContent = msg;
  box.className = "tune-note warn";
}

// 草案渲染：顺序 = 从确定到不确定。
// ①说话习惯（下一句就用）②性格（会真的移动，但慢）③分寸（只影响措辞）
// ④会记进三观信条 ⑤没听懂的（丢掉但显示——静默丢东西是最坏的失败模式）
function tuneRenderDraft(d) {
  const body = $("tuneDraftBody");
  body.innerHTML = "";

  const sec1 = tuneSec("说话习惯", "下一句起生效");
  if (!d.styles.length) sec1.appendChild(tuneEmpty("这次没拆出说话习惯。"));
  for (const it of d.styles) {
    sec1.appendChild(tuneRow(it.rule || it.text, "", it.why));
  }
  body.appendChild(sec1);

  const sec2 = tuneSec("性格", "会真的移动，慢慢来");
  if (!d.traits.length && !d.faces.length) sec2.appendChild(tuneEmpty("这次没动性格。"));
  for (const t of d.traits) {
    sec2.appendChild(tuneRow(TUNE_TNAME[t.trait] || t.trait,
                             f2(t.delta), t.why));
  }
  for (const f of d.faces) {
    sec2.appendChild(tuneRow(TUNE_FNAME[f.face] || f.face,
                             f2(f.delta), f.why));
  }
  body.appendChild(sec2);

  if (d.creeds.length) {
    const sec3 = tuneSec("会记进三观信条", "说清界限");
    for (const c of d.creeds) sec3.appendChild(tuneRow("「" + c.text + "」", "", c.why));
    body.appendChild(sec3);
  }

  if (d.duplicates && d.duplicates.length) {
    const sec4 = tuneSec("已经教过的", "不重复记");
    for (const x of d.duplicates) {
      const row = tuneRow(x.text || "", "", "");
      row.className += " tune-dup";
      sec4.appendChild(row);
    }
    body.appendChild(sec4);
  }

  if (d.unparsed && d.unparsed.length) {
    const sec5 = tuneSec("没听懂的", "这次先跳过");
    for (const u of d.unparsed) sec5.appendChild(tuneEmpty("「" + u + "」"));
    body.appendChild(sec5);
  }

  const n = d.traits.length + d.faces.length + d.styles.length + d.creeds.length;
  $("btnTuneCommit").disabled = n === 0;
  if (n === 0) {
    $("tuneCommitResult").textContent = "这句话他没拆出能改的地方——换个说法试试？";
  } else {
    $("tuneCommitResult").textContent = "";
  }
}

function tuneSec(title, tag) {
  const sec = document.createElement("div");
  sec.className = "tune-sec";
  const h = document.createElement("h3");
  h.textContent = title;
  if (tag) {
    const tg = document.createElement("span");
    tg.className = "tune-tag";
    tg.textContent = tag;
    h.appendChild(tg);
  }
  sec.appendChild(h);
  return sec;
}

function tuneRow(k, v, why) {
  const row = document.createElement("div");
  row.className = "tune-row";
  const a = document.createElement("span");
  a.className = "tune-k";
  a.textContent = k;
  row.appendChild(a);
  if (v) {
    const b = document.createElement("span");
    b.className = "tune-v";
    b.textContent = v;
    row.appendChild(b);
  }
  if (why) {
    const q = document.createElement("span");
    q.className = "tune-q";
    q.textContent = "「" + why + "」";
    q.title = why;
    row.appendChild(q);
  }
  return row;
}

function tuneEmpty(t) {
  const d = document.createElement("div");
  d.className = "tune-empty";
  d.textContent = t;
  return d;
}

async function tuneCommit() {
  if (!tuneDraftId) return;
  $("btnTuneCommit").disabled = true;
  $("tuneCommitResult").textContent = "在教他…";
  let res;
  try {
    const r = await fetch("/api/tune/commit", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ draft_id: tuneDraftId }),
    });
    res = await r.json();
  } catch (e) {
    $("btnTuneCommit").disabled = false;
    $("tuneCommitResult").textContent = "（没连上：" + e.message + "）";
    return;
  }
  tuneDraftId = "";        // 草案一次性：无论成败都不能再提交
  if (res.error === "no-such-draft") {
    $("tuneCommitResult").textContent = "这份草案过期了（10 分钟），再点一次「看看他会怎么理解」。";
    return;
  }
  if (res.error === "draft-expired") {
    $("tuneCommitResult").textContent = "这份草案过期了（10 分钟），重新解析一次。";
    return;
  }
  if (res.error === "too-many-active") {
    $("tuneCommitResult").textContent = "生效中的调教已经有 " + res.n_active +
      " 条（上限 " + res.limit + "）——先在下面撤掉几条再教。";
    return;
  }
  if (res.error) {
    $("tuneCommitResult").textContent = "（没落地：" + res.error + "）";
    return;
  }
  tuneRenderDone(res);
  tuneStep(3);
  tuneList();
}

// 结果页：说清三件事——哪几条真的生效了、哪几条被钳制顶住了（必须出声）、
// 哪几条这次跳过。
function tuneRenderDone(res) {
  const body = $("tuneDoneBody");
  body.innerHTML = "";
  const sec1 = tuneSec("已经教的", "从现在起");
  const applied = (res.applied || []).filter(a => a.kind !== "clamp");
  if (!applied.length) sec1.appendChild(tuneEmpty("这次没有落地任何改动。"));
  for (const a of applied) {
    const eff = a.effective === "next-reply" ? "下一句起"
      : a.effective === "clamped" ? "到顶了" : "已生效";
    sec1.appendChild(tuneRow(a.text || a.kind, eff, ""));
  }
  body.appendChild(sec1);

  const clamped = (res.applied || []).filter(a => a.kind === "clamp");
  if (clamped.length) {
    const sec2 = tuneSec("到顶了", "改不动更多");
    for (const c of clamped) sec2.appendChild(tuneEmpty(c.text));
    body.appendChild(sec2);
  }

  if (res.skipped && res.skipped.length) {
    const sec3 = tuneSec("这次跳过的", "");
    for (const sk of res.skipped) {
      sec3.appendChild(tuneEmpty((sk.text || sk.kind) + (sk.why ? "（" + sk.why + "）" : "")));
    }
    body.appendChild(sec3);
  }

  if (res.unparsed && res.unparsed.length) {
    const sec4 = tuneSec("没听懂的", "这次先跳过");
    for (const u of res.unparsed) sec4.appendChild(tuneEmpty("「" + u + "」"));
    body.appendChild(sec4);
  }
}

// 生效中列表：每行可撤。已收回/到期的也列（opacity 压暗），因为「为什么
// 他现在不这么说了」和「他从来这么说过」是两件事。
async function tuneList() {
  const box = $("tuneActive");
  let d;
  try {
    d = await (await fetch("/api/tune")).json();
  } catch (e) {
    box.textContent = "（没读到：" + e.message + "）";
    return;
  }
  const rows = d.tunes || [];
  box.innerHTML = "";
  if (!rows.length) {
    box.appendChild(tuneEmpty("还没教过什么。"));
    return;
  }
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "tune-item" + (r.live ? "" : " tune-off");
    const txt = document.createElement("span");
    txt.className = "tune-it-text";
    txt.textContent = r.text || r.key || "（空）";
    txt.title = r.text || "";
    row.appendChild(txt);
    const st = document.createElement("span");
    st.className = "tune-it-state";
    st.textContent = r.live ? "生效中"
      : (r.state === "retired" ? "已收回"
        : (r.state === "expired" ? "已到期" : r.state));
    row.appendChild(st);
    if (r.live) {
      const btn = document.createElement("button");
      btn.className = "ghost";
      btn.textContent = "撤";
      btn.title = "停止继续教这条（已经长出来的部分撤不回来）";
      btn.onclick = () => tuneRevoke(r.id, btn);
      row.appendChild(btn);
    }
    box.appendChild(row);
  }
}

async function tuneRevoke(id, btn) {
  btn.disabled = true;
  try {
    const r = await fetch("/api/tune/revoke", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    await r.json();
  } catch (e) { /* 下一拍刷新兜底 */ }
  tuneList();
}

$("btnSettings").addEventListener("click", openSettings);
$("btnClose").addEventListener("click", () => { $("mask").hidden = true; });
$("btnSave").addEventListener("click", saveSettings);
$("btnTest").addEventListener("click", testConn);
$("btnMem").addEventListener("click", openMemories);
$("btnMemClose").addEventListener("click", () => { closeMask("memMask"); });
$("btnGrowth").addEventListener("click", openGrowth);
$("btnGrowClose").addEventListener("click", () => { closeMask("growMask"); });
// 调教台：入口在成长面板底部（语义归属：结果是他变了，不是界面变了）
$("btnTune").addEventListener("click", () => { openTune(); });
$("btnTuneClose").addEventListener("click", () => { closeMask("tuneMask"); });
$("btnTuneBack").addEventListener("click", () => { tuneStep(1); });
$("btnTuneTry").addEventListener("click", tuneParse);
$("btnTuneCommit").addEventListener("click", tuneCommit);
$("btnTuneDone").addEventListener("click", () => { closeMask("tuneMask"); });
$("tuneText").addEventListener("input", tuneGuard);

// ---------- 人设卡：整段角色扮演底稿（第六本账） ----------
// 与调教台的分工：微调（说话短一点）走调教台；一整张人格设定（姓名/
// 性格/长相/故事梗概，网上的角色扮演模板那种）走这里。覆盖式替换，
// 立即生效（下一轮 LLM 的 system prompt 就带上），随时撕掉恢复出厂。
// 存 meta 键 persona_card——单张卡没有 append-only 诉求，覆盖即替换。
function openCard() {
  openMask("cardMask");
  cardStep(1);
  cardGuard();
  $("cardText").focus();
  cardNow();
}

function cardStep(n) {
  for (const i of [1, 2]) $("cardStep" + i).hidden = (i !== n);
  if (n === 1) { $("cardResult").textContent = ""; }
}

function cardGuard() {
  const t = $("cardText").value;
  $("cardCount").textContent = t.length + " / 2000";
  $("btnCardTry").disabled = t.trim().length === 0;
}

// 当前生效的卡（进面板就刷一次）。2026-11-29 苹果化：全文渲染（后端
// _sections 已不再截 60 字/丢前导），超长时 makeCollapsible 折叠——
// 此前 slice(0,200) + 每段 60 字预览就是「文字移除」的病灶。
async function cardNow() {
  const box = $("cardNow");
  box.textContent = "…";
  try {
    const r = await fetch("/api/persona/card");
    const c = await r.json();
    if (!c) { box.textContent = "（没有生效的人设卡——他现在是出厂人格）"; return; }
    box.innerHTML = "";
    if (c.leading) {
      const lead = document.createElement("span");
      lead.className = "card-sec";
      lead.textContent = c.leading;
      box.appendChild(lead);
    }
    if (c.sections && c.sections.length) {
      for (const s of c.sections) {
        const sec = document.createElement("span");
        sec.className = "card-sec";
        const b = document.createElement("b");
        b.textContent = "【" + s.key + "】";
        sec.appendChild(b);
        sec.appendChild(document.createTextNode(s.text));
        box.appendChild(sec);
      }
    } else if (!c.leading) {
      box.textContent = c.text || "";
    }
    const meta = document.createElement("span");
    meta.className = "hint";
    meta.textContent = " ——" + c.n + " 字，下一轮对话起生效";
    box.appendChild(meta);
    makeCollapsible(box, 8);   // 全文保留，超长才折叠（显示决策 ≠ 数据决策）
  } catch (e) { box.textContent = "（还没连上，稍后再看）"; }
}

async function cardSet() {
  const text = $("cardText").value.trim();
  if (!text) return;
  $("btnCardTry").disabled = true;
  $("cardResult").textContent = "…";
  try {
    const r = await fetch("/api/persona/card", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const res = await r.json();
    if (res.error === "too-long") {
      $("cardResult").textContent =
        "这张卡太长了（" + res.got + " 字，上限 " + res.limit +
        "）——把最要紧的部分留下就行。";
      return;
    }
    if (res.error) { $("cardResult").textContent = "没收下这张卡，再试一次。"; return; }
    // 成功：给确认页（他读懂了哪些字段——2026-11-29 起后端给全文与前导，
    // 这里不再展示 60 字残段；长文用 .card-fread 普通文字色，可读性优先）
    const body = $("cardDraftBody");
    body.innerHTML = "";
    const head = document.createElement("div");
    head.className = "tune-note ok";
    head.textContent = res.replaced
      ? "换好了（替换了旧卡 " + res.prev_n + " 字）。下一轮对话起他就按这张卡来。"
      : "收好了。下一轮对话起他就按这张卡来。";
    body.appendChild(head);
    const addRow = (label, text) => {
      const row = document.createElement("div");
      row.className = "card-fread";
      const k = document.createElement("span");
      k.className = "tune-k"; k.textContent = label;
      const v = document.createElement("span");
      v.className = "card-v"; v.textContent = text;
      row.appendChild(k); row.appendChild(v);
      body.appendChild(row);
    };
    if (res.leading) addRow("开场白", res.leading);
    for (const s of (res.sections || [])) addRow("【" + s.key + "】", s.text);
    if (!(res.sections || []).length && !res.leading) {
      const q = document.createElement("div");
      q.className = "tune-q";
      q.textContent = "原文会整段给他，他照着演（没有【】分段也能用）。";
      body.appendChild(q);
    }
    if (res.hint) {
      const h = document.createElement("div");
      h.className = "hint"; h.textContent = res.hint;
      body.appendChild(h);
    }
    $("cardText").value = "";
    cardGuard();
    cardStep(2);
    cardNow();
  } catch (e) {
    $("cardResult").textContent = "（没连上，稍后再试）";
  } finally {
    $("btnCardTry").disabled = $("cardText").value.trim().length === 0;
  }
}

async function cardClear() {
  try {
    const r = await fetch("/api/persona/card/clear", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const res = await r.json();
    $("cardResult").textContent = res.removed
      ? "撕掉了。他恢复出厂人格，那些「我最近变敏感了」的旧结论也一起清空了——但已经长出来的性格不会回退，那部分是他自己的。"
      : "本来就没有生效的卡。";
    cardNow();
  } catch (e) { $("cardResult").textContent = "（没连上，稍后再试）"; }
}

$("btnCard").addEventListener("click", openCard);
$("btnCardClose").addEventListener("click", () => { closeMask("cardMask"); });
$("btnCardTry").addEventListener("click", cardSet);
$("btnCardClear").addEventListener("click", cardClear);
$("btnCardDone").addEventListener("click", () => { closeMask("cardMask"); });
$("cardText").addEventListener("input", cardGuard);

// 主题选择器：六预设全开（2026-11-28 裁决：背景归用户——模型不再有背景工具；
// 之前 aurora/sunrise/mist/neon 四个预设没有任何入口，纯死 UI）。走小星自己的
// /api/ui 通道，偏好落 meta 全端同步（桌面版下一拍跟随）。
// 响应里就是解析好的全套主题——立即 applyUI，不等 4 秒一轮的状态轮询
// （用户实测：等轮询每次点击要白等好几秒）。
const BG_PRESETS = [
  ["deepspace", "简白"], ["ink", "墨黑"], ["aurora", "极光"],
  ["sunrise", "暖阳"], ["mist", "晨雾"], ["neon", "蔷薇"],
];
const bgMenu = document.createElement("div");
bgMenu.className = "bg-menu";
bgMenu.hidden = true;
BG_PRESETS.forEach(([key, name]) => {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = name;
  b.dataset.bg = key;
  b.addEventListener("click", async () => {
    bgMenu.hidden = true;
    try {
      const cfg = await (await fetch("/api/ui", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ background: key }),
      })).json();
      applyUI(cfg);    // 立即换装；setThemeIcon 同步更新 currentBg 与高亮
    } catch (e) { /* 网络异常：下一拍轮询兜底 */ }
  });
  bgMenu.appendChild(b);
});
// 菜单挂 body（不进侧栏）——.side 的 overflow:hidden 会裁掉栏外 flyout
// （实测：菜单锚在 .nav-wrap 里时，收起态下整层被裁到不可见）。
document.body.appendChild(bgMenu);
$("btnTheme").addEventListener("click", (e) => {
  e.stopPropagation();
  sideTipHide();          // 鼠标还悬在按钮上，别让提示叠在菜单第一项上
  bgMenu.hidden = !bgMenu.hidden;
  if (!bgMenu.hidden) {
    // fixed 定位锚在按钮右侧；贴边/缩放时钳进可视矩形（clampFloat）
    const r = $("btnTheme").getBoundingClientRect();
    let p = clampFloat(bgMenu, r.right + 12, r.top - 6);
    // 右边装不下就往左翻到按钮左侧（手机上按钮可能already贴右缘）
    if (p.x + bgMenu.offsetWidth > vvBox().l + vvBox().w - 8) {
      p = clampFloat(bgMenu, r.left - bgMenu.offsetWidth - 12, r.top - 6);
    }
    bgMenu.style.left = p.x + "px";
    bgMenu.style.top = p.y + "px";
  }
});
document.addEventListener("click", (e) => {
  if (!bgMenu.hidden && !bgMenu.contains(e.target)) bgMenu.hidden = true;
});
// 识海开在聊天窗内的嵌入式面板（2026-11-15 用户裁决：不再开独立窗口）：
// iframe 承载 /nebula——聊天页原地不动，在途请求永远不被掐断，也没有第二
// 个窗口要管。关闭时清掉 iframe src，three.js 的渲染循环随之停掉。
// 2026-12-01：面板从 /sea（fact 层，7 颗星）换成 /nebula（全量经历星云，
// 269 主星 + 122 星尘）。旧页保留在 /sea，直接改地址还能打开做对照。
const SEA_URL = "/nebula";
function closeSea() {
  $("seaOverlay").hidden = true;
  $("seaFrame").src = "about:blank";
}
$("btnSea").addEventListener("click", (e) => {
  e.preventDefault();
  const ov = $("seaOverlay"), fr = $("seaFrame");
  if (ov.hidden) {
    if (!fr.src || fr.src === "about:blank") fr.src = SEA_URL;
    ov.hidden = false;
  } else closeSea();                     // 再点一次 = 收起（开关语义）
});
// 面板里 iframe 的「✕ 收起识海」按钮是唯一退出口（sea.html 嵌入模式
// postMessage 出来）；顶栏不再另设按钮（用户裁决：退出按钮只留一个）
window.addEventListener("message", (e) => {
  if (e.origin === location.origin && e.data === "xiaoxing-close-sea") closeSea();
});

// ---------- 回复对账回填（防复发，2026-11-15） ----------
// 页面刷新会杀掉在途的回复请求；回复在服务端照样生成完并落库。轮询
// /api/state 拿 last_told（最近一条对话 told 的 obs_id），和本地「已画出
// 的最大 told id」对账，超前就拉 ?after= 增量补画——刷新后回复生成完
// 也会自动出现，不再需要手动刷新才找回。
let lastToldId = 0;
const seenTold = new Set();
let sending = 0;                           // 计数器不是布尔：插话时两轮并发在飞
                                           // （审查硬伤 3），谁结束都不能放行回填
let voiceWaitRow = null;                   // 「语音在路上」占位泡（纯语音回合）
function trackTold(oid) {
  if (oid == null) return;
  seenTold.add(oid);
  if (oid > lastToldId) lastToldId = oid;
  if (seenTold.size > 600)                 // 水位剪枝（审查风险 7）：回填只取
    for (const v of seenTold)              // > lastToldId 的行，低位的永不会再
      if (v <= lastToldId) seenTold.delete(v);   // 被拉到，剪掉防长驻膨胀
}
async function backfillTold() {
  try {
    const r = await fetch("/api/history?after=" + lastToldId);
    const s = await r.json();
    let gotXiaoxing = false;
    for (const rec of s.history || []) {
      if (rec.oid != null && seenTold.has(rec.oid)) continue;
      if (rec.channel === "image") {
        addBubble("user", rec.text || "（一张图）", { image: "/img/" + rec.image });
      } else if (rec.role === "user") addBubble("user", rec.text);
      else if (rec.channel === "voice") addVoiceBubble(rec.seconds || 0, null, rec.text, rec.voice_id);
      else addXiaoxingBubbles(rec.text, rec);
      if (rec.role === "xiaoxing") gotXiaoxing = true;
      trackTold(rec.oid);
    }
    syncHero();
    // 小星的行落了（语音条或文字降级）＝等待有了结果：撤「语音在路上」
    // 占位泡。用户自己的新消息不算（别把别人的等待提前结束）
    if (voiceWaitRow && gotXiaoxing) { voiceWaitRow.remove(); voiceWaitRow = null; }
  } catch (e) { /* 服务没起：下一拍轮询再试 */ }
}

// ---------- 入页还原聊天记录 ----------
// 记录以 obs 落盘（用户/小星 told+text），服务器重启也不丢。
// 用户裁决：空窗口不加开场白——不需要任何提示。
async function restoreHistory() {
  try {
    const r = await fetch("/api/history");
    const s = await r.json();
    for (const rec of s.history || []) {
      // seenTold 守卫（审查硬伤 2）：入页时 restore 与 backfill 并发赛跑，
      // 谁先到谁画——已画过的行绝不再画，否则整段历史双画
      if (rec.oid != null && seenTold.has(rec.oid)) continue;
      trackTold(rec.oid);                  // 已画出的 told 记账（对账回填的基准线）
      if (rec.channel === "image") {
        // 用户发过的图：缩略图存档在项目 data/images/
        addBubble("user", rec.text || "（一张图）", { image: "/img/" + rec.image });
      } else if (rec.role === "user") addBubble("user", rec.text);
      else if (rec.channel === "voice") addVoiceBubble(rec.seconds || 0, null, rec.text, rec.voice_id);
      else addXiaoxingBubbles(rec.text, rec);
    }
    syncHero();
  } catch (e) { /* 服务没起，忽略 */ }
}

// ---------- 清空聊天窗口 ----------
// 只清视图 + 记分界时间（持久）；记忆/识海/经历一律不动。
// 不用 confirm()：部分环境（微信内置浏览器/无头/扩展注入页）会把原生
// confirm 静默拒掉返回 false——点了按钮就像没点（2026-11-21 用户实测）。
// 改成双击确认：第一次点变「再点一次确认」，3 秒没点第二下就还原。
let _clearArmed = 0;
async function clearChat() {
  const btn = $("btnClear");
  if (Date.now() - _clearArmed > 3000) {          // 未武装：第一击
    _clearArmed = Date.now();
    btn.title = "再点一次确认清空（记忆不受影响）";
    btn.classList.add("danger-armed");
    setTimeout(() => {
      _clearArmed = 0;
      btn.title = "清空聊天窗口（记忆和识海不动）";
      btn.classList.remove("danger-armed");
    }, 3000);
    return;
  }
  _clearArmed = 0;
  btn.title = "清空聊天窗口（记忆和识海不动）";
  btn.classList.remove("danger-armed");
  try {
    await fetch("/api/clear_chat", { method: "POST", body: "{}" });
  } catch (e) { /* 服务没起也照常清视图 */ }
  chatEl.innerHTML = "";     // 静默清空：不加确认气泡（用户裁决：不需要提醒）
  syncHero();
  refreshState();
}

refreshState();
setInterval(refreshState, 4000);
restoreHistory();
$("btnClear").addEventListener("click", clearChat);

// ---------- 空态首页三个 chip（全部零 API：只预填/开面板，不直接发送） ----------
$("chipResume").addEventListener("click", () => {
  if (!lastTopic) return;
  const i = $("input");
  i.value = `接着上次聊的「${lastTopic}」——`;
  i.focus();
});
$("chipNow").addEventListener("click", () => {
  const i = $("input");
  i.value = "此刻：";
  i.focus();
});
$("chipMem").addEventListener("click", () => openMemories());
$("btnPic").addEventListener("click", () => $("filePic").click());
$("filePic").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) compressImage(f, (uri) => { pendingImage = uri; showPreview(uri); });
  e.target.value = "";
});
$("picPreview").querySelector(".pic-x").addEventListener("click", clearPreview);

// ---------- 换头像（用户动作：本地选图 → canvas 居中裁方重编码 → 上传）----------
// 与聊天发图（compressImage）同一族：服务端只收 canvas 重编码的 JPEG——
// EXIF（含 GPS）在浏览器里就剥掉了，尺寸/体积有界，圆形框裁出来刚好是脸。
// 小星能开关图片模式（set_own_avatar 的 photo 参数），但换图只能是用户——
// 「给 LLM 的参数只收枚举和数值」的红线不破。
function avatarFileToJpeg(file, done) {
  const rd = new FileReader();
  rd.onload = () => {
    const img = new Image();
    img.onload = () => {
      const side = Math.min(img.width, img.height);
      const cv = document.createElement("canvas");
      cv.width = cv.height = 512;
      cv.getContext("2d").drawImage(img,
        (img.width - side) / 2, (img.height - side) / 2, side, side,
        0, 0, 512, 512);
      done(cv.toDataURL("image/jpeg", 0.88));
    };
    img.onerror = () => done(null);        // 浏览器都打不开的图（如 .heic）
    img.src = rd.result;
  };
  rd.readAsDataURL(file);
}

$("btnAvatar").addEventListener("click", () => $("fileAvatar").click());
$("fileAvatar").addEventListener("change", (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  if (f.size > 25 * 1024 * 1024) { showToast("图片太大——选一张 25MB 以内的"); return; }
  avatarFileToJpeg(f, async (uri) => {
    if (!uri) { showToast("这张图浏览器打不开，换一张 JPG / PNG 试试"); return; }
    try {
      const r = await fetch("/api/avatar", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: uri }),
      });
      const s = await r.json();
      if (!s.ok) { showToast("换头像失败：" + (s.error || "未知原因")); return; }
      avatarV = Date.now();                // 抬版本：所有气泡的 img 重拉
      repaintAvatars();
      refreshState();                      // 拉到 avatar_img=1，顶栏跟着换
    } catch (err) {
      showToast("网络异常：" + err.message);
    }
  });
});

// ---------- 摄像头：小星想看时，由页面抓一帧回传 ----------
// 「看」是模型手里的工具（take_a_look）：他决定什么时候看；页面的职责只有
// 抓帧配合。同意关口交给系统/浏览器自己的授权弹窗（首次 getUserMedia 时
// 出现，一次授权长期有效）——页面不再叠加确认（同步 confirm 会阻塞抓帧、
// 吃掉后端的等待窗口）。帧只走内存：抓完立即停轨道（摄像头灯灭），后端
// 不落盘，经历层只存描述。
let camT = null;
function camToast(show) {   // 「正在看一眼」角标：通用 toast 的 9 秒档（自灭兜底）
  if (show) camT = showToast("📷 小星正在看一眼…", 9000);
  else if (camT) { dismissToast(camT); camT = null; }
}

// Worker 定时器：后台/最小化窗口里 setTimeout 会被浏览器节流成分钟级，
// Worker 的计时器不受影响——「看一眼」的超时竞赛必须用它才可靠
function workerSleep(ms) {
  return new Promise((res) => {
    const w = new Worker(URL.createObjectURL(
      new Blob(["setTimeout(()=>postMessage(0)," + ms + ")"])));
    w.onmessage = () => { w.terminate(); res(); };
  });
}

async function grabFrame(pair) {
  // 整个抓帧包一层 7s 死线（Worker 计时不受后台节流）：任何一环悬挂——
  // 授权弹窗没人答、video.play() 在某些内核不起播——都被打断。要么出帧，
  // 要么如实报错，绝不吃掉后端 8s 的等待窗口。
  return Promise.race([
    _grabFrame(pair),
    workerSleep(7000).then(() => ({ err: "抓帧超时" })),
  ]);
}

// 32×16 降采样亮度（0-255）：全黑检测——授权没给/镜头被挡时，模型能拿到
// 准确线索而不是对着黑帧瞎猜「摄像头没开」
function frameLum(cv) {
  const small = document.createElement("canvas");
  small.width = 16; small.height = 16;
  const g = small.getContext("2d", { willReadFrequently: true });
  g.drawImage(cv, 0, 0, 16, 16);
  const d = g.getImageData(0, 0, 16, 16).data;
  let s = 0;
  for (let i = 0; i < d.length; i += 4) s += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
  return Math.round(s / (d.length / 4));
}

async function _grabFrame(pair) {
  let stream;
  try {
    // 授权弹窗被忽略/设备卡死时 getUserMedia 会永远悬挂——6s 竞赛超时
    stream = await Promise.race([
      navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 } } }),
      workerSleep(6000).then(() => { throw new Error("授权/打开超时"); }),
    ]);
  } catch (e) {
    return { err: "摄像头打不开（" + (e.name || e.message || "未授权") + "）" };
  }
  let cv, previous;
  function sample(source, width, height) {
    const small = document.createElement("canvas");
    small.width = Math.min(width, 480);
    small.height = Math.round(small.width * height / width);
    small.getContext("2d").drawImage(source, 0, 0, small.width, small.height);
    return small.toDataURL("image/jpeg", 0.8);
  }
  try {
    const track = stream.getVideoTracks()[0];
    if (window.MediaStreamTrackProcessor) {
      // Chromium/Electron 正道：直接从轨道读原始帧（WebCodecs）。不依赖
      // video 元素渲染——离屏元素不参与合成、play() 在个别内核不起播，
      // 走渲染路径都会画出一帧黑（实测踩过）
      const reader = new MediaStreamTrackProcessor({ track }).readable.getReader();
      await workerSleep(500);                 // 刚开镜头前几帧欠曝，先热一下
      let frame = null;
      for (let i = 0; i < 5; i++) {           // 连读几帧，留最新的一帧
        const r = await Promise.race([reader.read(), workerSleep(2500).then(() => null)]);
        if (!r || r.done || !r.value) break;
        if (frame) frame.close();
        frame = r.value;
        if (pair && i === 1) previous = sample(frame, frame.displayWidth, frame.displayHeight);
      }
      if (!frame) return { err: "摄像头打开了但一帧都没来——最可能是 macOS 没给摄像头"
          + "权限（系统设置→隐私与安全性→摄像头，允许小星），或镜头被挡" };
      cv = document.createElement("canvas");
      cv.width = Math.min(768, frame.displayWidth);
      cv.height = Math.round(cv.width * frame.displayHeight / frame.displayWidth);
      cv.getContext("2d").drawImage(frame, 0, 0, cv.width, cv.height);
      frame.close();
      try { reader.cancel(); } catch (e) { /* 流随手关 */ }
    } else {
      // 兜底（无 WebCodecs 的内核）：video 元素渲染路径
      const video = document.createElement("video");
      video.srcObject = stream;
      video.muted = true;
      video.setAttribute("playsinline", "");
      video.style.cssText = "position:fixed;left:0;bottom:0;width:32px;height:24px;opacity:.01";
      document.body.appendChild(video);
      try {
        await Promise.race([video.play(), workerSleep(2000)]);
        if (video.requestVideoFrameCallback) {
          await Promise.race([
            new Promise((res) => video.requestVideoFrameCallback(() => res())),
            workerSleep(2000),
          ]);
        }
        await workerSleep(500);
        const vw = video.videoWidth || 1280, vh = video.videoHeight || 720;
        if (pair) {
          previous = sample(video, vw, vh);
          await workerSleep(120);
        }
        cv = document.createElement("canvas");
        cv.width = Math.min(768, vw);
        cv.height = Math.round(cv.width * vh / vw);
        cv.getContext("2d").drawImage(video, 0, 0, cv.width, cv.height);
      } finally {
        video.remove();
      }
    }
    return { data: cv.toDataURL("image/jpeg", 0.8), lum: frameLum(cv), previous };
  } finally {
    stream.getTracks().forEach((t) => t.stop());    // 用完即关：摄像头灯灭
  }
}

async function postFrame(id, body) {
  await fetch("/api/camera/frame", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(Object.assign({ id }, body)),
  });
}

async function cameraLoop() {
  try {
    const r = await fetch("/api/camera/poll?wait=10");
    const s = await r.json();
      if (s.pending) {
        let body;
        try {
          camToast(true);                             // 非阻塞提示：灯+角标都让用户知情
          const fr = await grabFrame(s.pair);               // 授权拒绝/没摄像头也如实上报
          body = fr.err ? { err: fr.err } : { data: fr.data, lum: fr.lum, previous: fr.previous };
        } catch (capErr) {
          body = { err: "抓帧失败（" + (capErr.message || capErr) + "）" };
        } finally {
          camToast(false);
        }
        await postFrame(s.id, body);
      }
  } catch (e) { /* 服务没起；歇一下重新挂上 */ }
  workerSleep(300).then(cameraLoop);      // Worker 计时：后台窗口也不节流
}
cameraLoop();

// ---------- 音色克隆（用户动作：录/传参考音 + 逐字文字稿 -> zero-shot 克隆）----------
// 与换头像同一纪律：上传是用户动作，小星没有改音色的工具。前端把录音统一
// 编码成 WAV（16 位 PCM 单声道）再上传——服务端只认 wav（CosyVoice 读盘格式）。
let vRefWav = null;                    // 待保存的 wav dataURL（录/传后暂存）
let vRefRecorder = null, vRefStream = null, vRefTimer = null, vRefChunks = [];

function encodeWav(buffer) {           // AudioBuffer -> 16bit PCM 单声道 wav dataURL
  const n = buffer.length, nCh = buffer.numberOfChannels;
  const mono = new Float32Array(n);
  for (let c = 0; c < nCh; c++) {
    const d = buffer.getChannelData(c);
    for (let i = 0; i < n; i++) mono[i] += d[i] / nCh;
  }
  const sr = buffer.sampleRate;
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); ws(8, "WAVE");
  ws(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, 1, true); v.setUint32(24, sr, true);
  v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  ws(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, mono[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000)
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return "data:audio/wav;base64," + btoa(bin);
}

async function blobToWav(blob) {       // 录音/上传产物解码 -> {data, seconds}
  const ab = await blob.arrayBuffer();
  const ac = new (window.AudioContext || window.webkitAudioContext)();
  try {
    const buf = await ac.decodeAudioData(ab);
    return { data: encodeWav(buf), seconds: Math.round(buf.duration) };
  } finally { ac.close(); }
}

function vRefNote(msg, ok) {
  const el = $("vRefResult");
  el.textContent = msg;
  el.className = "test-result " + (ok ? "ok" : "bad");
}

async function openVoiceRefState() {
  try {
    const s = await (await fetch("/api/state")).json();
    const vr = s.voice_ref || {};
    $("vRefState").textContent = vr.on
      ? "当前音色：自定义克隆（参考：「" + (vr.transcript || "…") + "」）"
      : "当前音色：模型自带";
  } catch (e) { /* 服务没起 */ }
}

$("btnVRefRec").addEventListener("click", async () => {
  if (vRefRecorder && vRefRecorder.state === "recording") { vRefRecorder.stop(); return; }
  try {
    vRefStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) { vRefNote("✗ 麦克风打不开（" + (e.name || "未授权") + "）", false); return; }
  vRefChunks = [];
  vRefRecorder = new MediaRecorder(vRefStream);
  vRefRecorder.ondataavailable = (e) => vRefChunks.push(e.data);
  vRefRecorder.onstop = async () => {
    vRefStream.getTracks().forEach((t) => t.stop());
    clearInterval(vRefTimer);
    $("btnVRefRec").textContent = "🎙 录 5~15 秒参考音";
    try {
      const w = await blobToWav(new Blob(vRefChunks));
      vRefWav = w.data;
      vRefNote("✓ 录了 " + w.seconds + " 秒——逐字填好文字稿，点「保存并启用」", true);
    } catch (e) { vRefNote("✗ 录音解码失败：" + e.message, false); }
  };
  vRefRecorder.start();
  $("btnVRefRec").textContent = "⏹ 停止录音";
  let sec = 0;
  clearInterval(vRefTimer);
  vRefTimer = setInterval(() => {       // 20 秒上限：够录又不许拖成长篇
    if (++sec >= 20 && vRefRecorder && vRefRecorder.state === "recording") vRefRecorder.stop();
  }, 1000);
});

$("fileVRef").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  try {
    const w = await blobToWav(f);
    vRefWav = w.data;
    vRefNote("✓ 读到 " + w.seconds + " 秒音频——逐字填好文字稿，点「保存并启用」", true);
  } catch (err) { vRefNote("✗ 这个音频解不开（" + err.message + "）", false); }
});

$("btnVRefSave").addEventListener("click", async () => {
  const transcript = $("vRefText").value.trim();
  if (!vRefWav) { vRefNote("先录音或上传一段参考音", false); return; }
  if (!transcript) { vRefNote("文字稿要逐字填——克隆得知道这段音频说了什么", false); return; }
  vRefNote("保存中…", true);
  try {
    const s = await (await fetch("/api/voice/ref", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data: vRefWav, transcript }),
    })).json();
    if (!s.ok) {
      const why = { transcript: "文字稿缺了（1~120 字）",
                    "bad-format": "只收 WAV（前端编码出了岔子）",
                    "too-large": "音频太大（上限 8MB）",
                    "bad-audio": "音频解不开",
                    "bad-duration": "时长要在 3~25 秒" }[s.error] || s.error;
      vRefNote("✗ " + why, false);
      return;
    }
    vRefNote("✓ 已启用——小星现在的声音来自你的参考音", true);
    openVoiceRefState();
  } catch (e) { vRefNote("✗ 网络异常：" + e.message, false); }
});

$("btnVRefTry").addEventListener("click", async () => {
  vRefNote("合成中（本地模型要几秒）…", true);
  try {
    const s = await (await fetch("/api/speak", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: "你好，我是小星，这是我现在的声音。" }),
    })).json();
    if (s.error) { vRefNote("✗ " + (s.message || s.error), false); return; }
    if (!_audioEl) unlockAudio();
    _audioEl.src = s.voice.data;
    _audioEl.play().catch(() => vRefNote("浏览器拦了播放——再点一次", false));
    vRefNote("✓ 试听播放中", true);
  } catch (e) { vRefNote("✗ 网络异常：" + e.message, false); }
});

$("btnVRefReset").addEventListener("click", async () => {
  try {
    const s = await (await fetch("/api/voice/ref", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ on: 0 }),
    })).json();
    vRefNote(s.ok ? "✓ 已切回模型自带音色（参考音还留着，可再启用）"
                  : "✗ " + (s.error || "失败"), s.ok);
    openVoiceRefState();
  } catch (e) { vRefNote("✗ 网络异常：" + e.message, false); }
});

// ---------- 诊断：页面卸载信标 ----------
// 「聊天切识海回复丢失」的现场仪（2026-11-15）：回复在库里、活页面丢了，
// 排除法实锤是整页刷新发生在生成中——但触发者不明。pagehide 在刷新/跳转
// /关窗时都会响，sendBeacon 把时刻送进服务器访问日志，下次复现即定罪。
window.addEventListener("pagehide", () => {
  try {
    navigator.sendBeacon("/api/diag/unload",
                         JSON.stringify({ t: Date.now(), from: location.href }));
  } catch (e) { /* 诊断仪不能反过来打扰聊天 */ }
});

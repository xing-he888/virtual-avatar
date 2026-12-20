# 小星 · 架构总览

> 小星不是「会说话的问答框」，是一个每 tick 做同样七件事、其中六件跟你的问题
> 无关的心智循环。这份文档是代码地图：每层做什么、谁依赖谁、数据怎么流。

## 全景图

```
        ┌─────────────── 入口层 ───────────────┐
        │  main.py（语音终端）   web/（网页）   demo_memory_flow.py（离线演示）
        └──────────────┬───────────────────────┘
                       │
        ┌──────────────▼───────────────────────┐
        │  服务层  web/chat_service.py          │  对话编排 / 动态修正 / 游移线程
        │         web/llm_client.py            │  LLM 请求（Key 配置、打码）
        │         web/server.py                │  HTTP 路由（薄层）
        └──────────────┬───────────────────────┘
                       │
        ┌──────────────▼───────────────────────┐
        │  心智层  dh/                          │
        │   core/    七步循环（下述 1-7 步）     │
        │   memory/  存储 / 写回 / 检索 / 激活图 │
        │   extract/ 正则 Tier 0 + LLM Tier 1   │
        │   brain/   主图（大脑）策略/节点/执行器 │
        │   limbic/  右脑  情绪状态机/调制面/塑形 │
        │   llm_bridge.py  记忆→LLM 的桥        │
        │   config.py      全部参数（带出处）    │
        └──────────────┬───────────────────────┘
                       │
        ┌──────────────▼───────────────────────┐
        │  存储层  data/xiaoxing.db（SQLite+WAL）│  obs 追加锁死 / fact 双时态
        └──────────────────────────────────────┘
```

## dh/ 模块地图

| 层 | 模块 | 职责 |
|---|---|---|
| **core/** | `tick.py` | 七步循环：感知→注意→检索→评估→反应→写回→离线。`DigitalHuman.hear()/ask()/idle()` 是全部对外入口 |
| | `working_mem.py` | 工作记忆，4 槽硬上限，挤掉显著性最低的 |
| | `conflict.py` | 六信号冲突检测器 + 慢系统（显式 token 预算，默认不启动） |
| | `offline.py` | 第 7 步：巩固（自我叙事）+ 心智游移（联想写回 rel=3） |
| **limbic/**（右脑） | `modulation.py` | Regulation 参数、冲击增益与表达模式迟滞 |
| | `emotion.py` | 情绪状态机：PAD + OCC/顺序评价 + OU 精确离散化 + 四出口。LLM 只指认评价维度（`<appraisal>`），数学负责结论。基线 mu = 性格 base_mu + 昼夜偏移（每步 refresh_mu）；长间隔回归贴「终点时刻」的基线。不变量「一句话至多一个效价来源」：hear 词典效价≠0 时本句的 apply_appraisal 整体跳过（CLI 离线/已解析问句不再双计，web/CLI 同判据） |
| | `rhythm.py` | 昼夜节律：mu(t) = 基线 + amp·cos(2π(h−peak)/24)，24h 周期、有界、极值可查表（谷在凌晨、峰在午后到傍晚）；基线热更新走 AffectSystem.set_base_mu（塑形后立即生效，不等重启） |
| | `disposition.py` | 右脑→大脑的调制器：mood/focus/talkativeness/directness/patience/breadth 七面进控制流（gate=情节编码门已接 obs.salience）；大脑只从这里拿情绪。**已知保留项（用户裁决 2026-11-14，暂不实现）**：①情绪淹没→缄默腿——骂哭态对有内容的继续谩骂仍走回话腿（只有 defer/terse 约束），缺「说不出话」；②编码强度的唤醒项单调无倒 U——只有「记得更牢」没有「淹没时脑子空白」。两处设计已在会话中评估过，等用户点头再接 |
| | `persona.py` | 兼容 shim → dh/growth（性格系统已升级为成长层） |
| **growth/**（成长层） | `traits.py` | OCEAN 五维特质真值（calib 只插不改）→ Gebhard/ALMA 公式 → PAD 基线喂 OU——情绪底色由特质算出 |
| | `stages.py` | 发展阶段（初生→幼生→成长→成熟，只进不退）：解锁=轮数+天数+话题多样性；调制学习率/游移/话长/信任建立（trust_mult，只放大正面增量） |
| | `persona.py` | 塑形引擎：归因规则表 + salience 加权 + EMA 微移 + 漂移钳制（出厂±0.3）+ 里程碑自我叙事；三个塑造接口（自主 shape / 对话式教养 nurture / 编程 shape_direct）；信任随经历漂移（非对称：破坏快建立慢，独立水位线单条结账）；恢复力按**经过时间**指数结算（τ=585 天：挂机一天≈0.17%、整月≈5%——旧「每次巩固回拉 1%」被空闲线程 120s 一次的节奏在一天内全额回滚）；特质写入时间戳只进不退；证据窗口带上界（未来行不跨巩固重复计费）；行为面系数放大到满漂移跨话语模式阈值（旧系数漂满也感知不到）；提示词「性格现状」把漂移译成第一人称祈使句（漂多少说多少）；前端 🌱 成长面板消费 /api/persona |
| | `creed.py` | 三观信条（成长层第四本账，creed 表只插不改+触发器锁死）：用户明示教学 → 郑重收下（新 0.6/重教+0.1/收回两档 −0.35·−0.2/死信条重收）→ 提示词信条段（top5、来历标注、防指令化包装）。六道守卫防误收（问句/自誓/时间词/数字/事实层让位 already_fact/收回词并集 RETRACT_VERBS）+ 子句级扫描（教化开场不在句首也认）+ 转述标 reported + 重教不翻归属；收回分支前置改口协议、问句不算收回、否定窗变长回看。性格管「怎么反应」，信条管「怎么判断」——分账本同纪律；阶段二预留：经历自动结账进三观、冲突→动摇→明说机制 |
| **memory/** | `store.py` | SQLite 六区：obs（追加锁死）/ fact（双时态 + 五状态：active/superseded/retracted/challenged/rejected）/ event-mention-slot / vec / calib / creed（三观信条，触发器锁死只插不改）。独立个体机制：`write_fact` 的质疑门（旧信念根深蒂固且新值与之冲突 → 落 `challenged` 行挂起，不秒改）、`challenge_pendings/challenge_pending/challenge_resolve`（多槽挂起：一个 entity+predicate 一条，骗了别人不许把上一笔静默判死；确认翻转 / 否认或过期 → `rejected` + valid_to）、`fact_state_signature`（状态迁移也要换缓存键） |
| | `writer.py` | 写回步：来源分级、传旧话不复活、关系互斥撤回、代词防护 |
| | `retrieve.py` | 三条检索路：点查（微秒）/ 语义 top-k / 激活扩散；幻觉治理措辞在这里落地。情绪与性格都加权在「存取」上：存=编码强度 gate（唤醒/惊讶/注意 × C 尽责增益），取=情节池遗忘减速（强编码老化慢 × N 神经质只弯负性记忆的曲线）+ 情绪一致召回（mood×valence） |
| | `kernel.py` | 遗忘的时间核：对数正态（50,465 条真实消息拟合，推翻指数） |
| | `graph_layer.py` | 激活图：share/link/sim 三类边、3 跳扩散、联想循环（ρ/K/抽样） |
| | `embed.py` | 文本→向量：bge-small-zh-v1.5（CLS pooling，512 维），缺模型降级回 hash256 |
| | `vecindex.py` | 向量索引：Chroma/HNSW，**派生**。SQLite 的 vec 表是唯一真值，整目录可删 |
| | `scoring.py` | 三路混合打分：候选集内 z 标准化 + 两条断言 |
| | `calib.py` | 遗忘常数标定：phi/back 回归 → 标定即冻结 |
| | `qroute.py` | 问句路由器（semantic router）：L0 属主消解/线索子串 + L1 问句嵌入 vs 自学线索 ≥0.6 → 点查；L2 LLM 解析兜底在 llm_bridge，解析成功回填线索——表自生长，零人工 |
| | `equiv.py` | 写入侧值等价裁决：词典归一 → 别名表 → 豁免（数字/关系）→ 前缀否决 → value-only 余弦（0.85）；confirm_equiv 不动 valid_from |
| **extract/** | `rules.py` | Tier 0 抽取：正则 + 别名表 + 关系检测（零成本确定性）；`normalize_value` 是 Tier 0/1 共用的值归一口 |
| | `llm.py` | Tier 1 抽取：五道闸门（schema/时态/值落地/谓词白名单/置信），宁可漏记不可编造 |
| **brain/** | `policy.py` | 主图的路由策略（大脑）：ack/defer/fast/offline/llm 五条腿，分支条件全部读记忆/心智状态，纯函数可单测 |
| | `nodes.py` | 主图节点实现（原 turn.py）：plan 调 policy.decide 定路由，compose 直接应答或请求评价，affect 更新情绪并组装提示词，generate 出锁生成正文 |
| | `graph.py` | 主图执行器：节点表/锁边界/epoch 协议/begin-run 拆分；`describe()` 可打印 |
| 平级 | `config.py` | 通用参数，情绪调控的独立参数见 limbic/modulation.py |
| | `context.py` | 检索上下文的唯一收集点：一次收集（A 精确/B 语义/C 图）多处消费，与排版分离 |
| | `llm_bridge.py` | 记忆上下文 → 系统提示词；情绪 → 语气指令；`respond()` 薄封装指向 dh/brain；`LateExtractor` 后台补记 |
| | `turn.py` | 兼容 shim：begin/run/_trust 原样可用，实现已搬进 dh/brain/ |
| | `world.py` | 合成 30 天对话世界（1800 轮 + 金标），评测协议载体 |

## 一次对话的数据流（web 版）

```
用户说话
  └→ ChatServer.on_chat()
       ├→ dh.hear(text)            # 用户原话先落盘，准备走模型时推迟效价评价
       ├→ 分歧裁决                  # 有挂起的分歧时：「确定」→ 翻转 / 「不改」→ 作废；
       │                            # 确认与否认都是整句匹配（fullmatch），
       │                            # search 会被「电话是…」「不改脾气」误伤
       ├→ 动态修正检查              # 「不对，其实是…」→ 过质疑门 → 改记忆或反问确认
       ├→ 快路径：parse_question    # 事实问句 → SQLite 点查，微秒级，0 token
       ├→ 在线生成：assess_event(text, vision_desc) → apply_appraisal
       │     └→ build_system_prompt（记忆、更新后的情绪和语气）→ 正文或工具循环
       ├→ dh.hear(reply, speaker="小星")   # 6 步：自己说的话也记
       ├→ store.commit()           # 消息即落盘（WAL + PASSIVE checkpoint）
       └→ 后台 LateExtractor       # 正则没吃下的句子 → LLM 五道闸门 → 补记

🔊 发语音（由模型自己决定，前端没有按钮）：
  慢路径 langgraph 工具循环 → 模型调 send_voice{content}
       └→ ChatServer.speak() → voice/__init__.py get_tts_class()
            → voice/tts_mac.py（非 Windows）或 voice/tts.py（Windows）
            → 内存合成 → base64 data:URI 直达前端（音频零落盘）
       └→ on_chat 写一条 obs(channel='voice')，只存「语音条 N″：内容摘要」
  降级：网关不支持 function calling 时，VOICE_REQ_RE 命中才走 _voice_reply
```

发语音是**模型的决定**，不是用户的遥控器：页面上没有「把上一句念出来」的
按钮，用户正常说话即可，模型判断此刻发语音更应景时才调用 send_voice。
前端只负责播放语音条（点开听，刷新后退化成无音频的摘要条）。

🎙 音色定制（用户动作，LLM 无此工具）：
  设置弹窗录/传 5~25s 参考音 + 逐字文字稿 → POST /api/voice/ref
       └→ data/voice_ref.wav（本地不进 git）+ 文字稿进 meta
            → tts_mac.use_reference()：add_zero_shot_spk 注册 custom 槽，
              九个语气槽从它派生（ctone_*）——热切换，不重载模型
  参考音不删就无法「彻底忘掉」这个音色；切回默认走 {on:0}，槽留内存零成本再启用。

👁 看一眼（take_a_look，同样是模型的决定）：
  慢路径 langgraph 工具循环 → 模型调 take_a_look{question}
       └→ 挂出看请求（内存槽 + Event）→ 页面常驻的 /api/camera/poll
            长轮询立刻取走 → getUserMedia 按需抓两帧（抓完立即停轨道，摄像头灯灭）
            → POST /api/camera/frame → vision/local.py 判断能否本地回答
            → 本地无法确认时，vision/look.py describe_image 只接收最新一帧
            → 描述写 obs(perceive/rel=0)，本地或远程评价择一，结果交回聊天模型
  帧只在内存过一道、不落盘（摄像头≠聊天发图，用户没选择让这张图留盘）；
  页面没开 / 没授权 / 坏帧 → 模型得到诚实的「看不到」，绝不编造。
  终端入口 main.py 仍依赖 vision/camera.py，网页通过浏览器获取画面。

### 摄像头本地分流

网页和桌面端每次取景先在本机检测全部支持的类别，再判断能否回答。明确的摄像头短问句直接拍摄，其他问句由聊天模型决定是否使用 `take_a_look`。文字回复下方显示视觉路径，按回复编号写入 meta 供历史回放。该标签只表示看图路径，不包括文字对话和情绪评价。本地可处理画面概览、简单的存在和画面位置问句，例如“有没有人”“手机在哪里”。类别清单见 `vision/local.py`。两帧检测分数都至少 0.65，中心点在归一化画面中的距离小于 0.10 才确认。询问位置还要求两帧都只有一个候选。阈值是初始经验值。没有检出不能证明不存在。本地能直接回答就不再请求视觉服务。对于其余问法，`vision/grounding.py` 将原话、工具问题和稳定事实列表交给文字模型，模型只能选已有事实的编号或明确要求图片。单次独立观察直接返回模型选中的事实，不再自由改写，也不上传图片。无稳定结果或模型明确需要细节时才发最新帧。文字判断超时或输出无效时只报告已确认事实，不自动发图。未开启常驻拍摄或跨轮跟踪。

模型使用 OpenCV DNN 加载 YOLOX Nano。权重不进 Git，新机器可在项目根目录执行以下命令。缺少权重时自动沿用原流程。

```sh
mkdir -p models/vision
curl -fL https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx -o models/vision/yolox_nano.onnx
echo "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d  models/vision/yolox_nano.onnx" | shasum -a 256 -c -
.venv/bin/python tests/test_local_vision.py
```

### 摄像头的本地情绪反应

本地直接回答和只发文字两条路径共用 `vision/affect.py`，文字判断失败但有本地事实时也照常感知。输入是两帧稳定确认的类别集合，包含未被文字模型选入答案的类别。仅对新鲜程度作出轻微唤醒反应，不按外貌判断身份、好恶、亲密程度或危险。开放性影响新奇反应，外向性调节对人的关注。看到多个类别时只取最强的一次。视觉大模型路径沿用原评价，本地只更新时间，不重复施加刺激。

`meta.camera_last_seen_v1` 保存各类别最近一次出现的时间。相隔一分钟以内不再刺激，随后强度逐渐恢复，低于 0.02 的关注强度忽略，半小时后恢复到初始强度。类别的顺序或画面位置变化不重置习惯。与摄像头观察共用事务，独立记录 `visual_appraisal`，不纳入用户表扬或责备统计。回复下方的视觉唤醒值是视觉造成的实际 A 变化，和文字情绪分开显示。用 `tests/test_visual_affect.py` 和 `tests/test_local_vision.py` 复测。

## 情绪调控与验证

`dh/limbic/modulation.py` 的 `Regulation` 保存可替换的工程初值。每个 `AffectSystem` 可单独指定配置。

| 环节 | 当前行为 | 调整入口 |
|---|---|---|
| 事件冲击 | 同向刺激逐渐饱和。反向刺激随已有情绪强度减弱，意外程度影响增益 | `reversal`、`ordinary_gain` |
| 自然恢复 | 对话间隙限制每维随机偏移，间隔达到 60 秒后走确定性均值回归 | `noise_limit`、`config.EMO_STEP_MS` |
| 记忆检索 | 慢状态按指数平滑，检索时混合即时与慢状态，影响语义召回偏向和宽度 | `memory_seconds`、`memory_weight` |
| 说话模式 | 进入和退出使用不同阈值，减少临界点附近反复切换 | `mode_margin` |

模型评价失败时由词典兜底。已由词典计入的句子跳过重复评价，小星复述情绪词也不会再次触发词典。
日志中的评价值描述事件本身，气泡显示本轮初次评价实际造成的变化，侧栏显示当前状态。
回复写回、时间流逝或后续摄像头观察都可能使两处读数不同。

`dh/core/tick.py` 在既有 `meta.affect_state` 中增加 `slow` 和 `mode`。
旧记录缺少这两项时，从已保存的 PAD 初始化慢状态，首次计算模式时不使用历史迟滞。
终端在评价前已收集检索上下文，网页普通生成路径在评价后组装上下文，两端的检索时点仍有差异。

### 如何复核

- `tests/test_brain_graph.py` 检查先评价、后生成，以及直接点查时跳过生成。
- `tests/test_perception.py` 用临时库和模拟模型检查画面评价、旧标签去重和摄像头返回顺序。
- `tests/test_regulation.py` 检查反向冲击、三组话语阈值、自然波动和重启恢复。
  固定输入 P = −0.60、冲击 +1、意外程度 0.20 时，默认配置得到 P = −0.292。
  这是函数级对照样例，真实对话的输入由模型评价决定。

## 前端两条硬约定（踩过坑，别回退）

1. **作者写 `display` 的元素，必须自带 `[hidden]` 规则**。UA 的
   `[hidden] { display: none }` 优先级低于任何作者样式，所以
   `.mask`、`.pic-preview` 这类写了 `display: flex/inline-block` 的盒子，
   `el.hidden = true` 完全不生效。项目里的写法：
   `.mask[hidden] { display: none; }`、`.pic-preview[hidden] { display: none; }`。
   （2026-11-29 苹果化后：五个弹窗的**开合走 `.open` 类**——mask 恒在
   DOM，`opacity + pointer-events` 控显隐，`.mask .modal` 弹簧进出；
   `openMask/closeMask` 是唯一入口，别再写 `.hidden = true`。遮罩点击
   与 Esc 可关闭。`.mask[hidden]` 规则保留作安全网，未删。）
2. **`.composer` 是纵向 flex**。图片预览（`#picPreview`）与输入行
   （`.composer-row`）是兄弟节点，靠 `flex-direction: column` 上下堆叠；
   漏掉它就是左右并排，预览跑到输入框左边。清预览时用
   `img.removeAttribute("src")`，不要写 `img.src = ""`（Safari 会把空串
   当相对 URL 解析回本页，画破图）。

## 设计纪律（改代码前先读）

1. **obs 追加锁死**（触发器物理禁止改/删）——改记忆是加新版本，不是回头改旧记录。
2. **fact 双时态**：一行 = 一个值的一段有效期；「现在」只是 `valid_to IS NULL` 的特例。
   五种状态各管一段语义，改一处查询先想清楚该收哪几种：
   `active` 现行；`superseded` 被新值顶掉的旧值（措辞降级「曾是」，仍进上下文）
   `retracted` **本人改口**（回答层要认，端成【已改口】——「记着你的更正」）
   `challenged` 挂起的分歧（等用户说「确定」；**任何时刻都不是事实**）
   `rejected` 被否认/过期作废的说法（没被采信，**任何时刻都不是事实**，
     且绝不能混进 retracted 语义端给用户）
   「活的行走廊」一律 `status NOT IN ('retracted','rejected')`；时间旅行与记忆块
   再排除 `challenged`。识海星图与头栏还要再排除 `challenged`（挂起行既不是星
   也不是账，否则又是「记忆 6 条 vs 识海 8 颗星」）。
   `challenged` 行必须有对应的 pending 记录才能被裁决——挂起表丢了，这行就永久
   悬空（既不是事实也裁决不掉），下次写同槽位时按「没被采信」回收成 `rejected`。
3. **事实记忆一律全写**，唤醒度门控只管情节记忆（E3/E5/E7 三次实验否证）。
   门控的落点是**编码强度**：写入时 gate(A,惊讶,注意) 存进 obs.salience，
   读出侧三根杠杆消费——想起更快（EMO_SAL_GAIN）/ 忘得更慢（SAL_AGE_SCALE，
   闪光灯记忆效应）/ 塑形更重（persona.shape 加权）+ 游移偏爱（offline 种子）。
   不写、不删任何经历行。
4. **来源分级 L0-L4 → 措辞**（我看到 / 你告诉过我 / 听X说 / 我猜）；过期 → 降级措辞；弃权放最后。
5. **本地检索与模型评价分开**。点查、语义检索、图扩散在本地执行。LLM 抽取值必须逐字落地于原文。
6. **同种子同结果**：连情绪噪声都进 seed；昼夜节律的时刻进可注入的
   `affect.clock`（测试传固定 epoch）；确定性哈希嵌入（不用内置 hash()）。
7. 通用参数见 `config.py`，调控参数见 `limbic/modulation.py`。调整默认值时同步验证边界行为。
8. **一句问话只落一条 obs**：问句被 tick 跳过写回（问句不断言），原话由
   `_ensure_heard()` 补底；此后调用 `dh.ask(text, record=False)`，
   否则同一秒会写两条一模一样的经历。
9. **索引是派生物，真值只有一个**：`data/xiaoxing.db` 的 vec 表存向量，
   `data/chroma/` 只是它的 HNSW 索引。索引删了/坏了/没装 chromadb，
   检索自动退回 numpy 暴力扫（`semantic_topk` 里的兜底），库一行不丢。
   换嵌入模型 = 换 collection 名，两种模型的余弦绝不混算。
10. **视图跟着库走**：`data/persona.md` 由 `Persona.md_path()` 推导——
    内存库（demo/测试）`md_path() is None`、不写文件；落盘库写在
    `<库同目录>/persona.md`。绝不用空 calib 去覆盖真实库的快照。
11. **写入侧值等价三段裁决**（dh/memory/equiv.py）：语义相同 ≠ 字面相同——
    词典归一（确定性）→ 别名表（历史裁决）→ value-only 余弦（开放集，0.85），
    变更信号词（搬到/换号…）一票否决，数字/关系谓词豁免，前缀包含且差
    ≥2 字确定性否决。confirm_equiv 只动 confirmed_t：**不加行、不 supersede、
    不改 valid_from、不改写 value**（先到为规范值，新表面形式进 value_alias）。
    字面完全相同的复述不进裁决，归 write_fact 的 confirm 分支。标定流
    （StreamStats）只吃规范值——表面形式的搅动不得计入翻转率。

## 入口

| 入口 | 启动 | 说明 |
|---|---|---|
| 网页 | `python web/server.py [端口] [游移秒]` | 聊天 + 识海 3D 星图 + 记忆面板 + 语音条（模型自主发） |
| 语音终端 | `python main.py` | 开口即语音（CosyVoice，播放中可打断）+ 摄像头视觉 |
| 离线演示 | `python demo_memory_flow.py` | 六个场景把调研结论跑给你看，不调 API |

语音（可选）：CosyVoice3 源码与模型收在 `third_party/`（gitignore），
依赖见 `requirements-voice.txt`；Mac/便携版封装在 `voice/tts_mac.py`
（零硬编码路径，设备自适应 cuda→mps→cpu），Windows 版 `voice/tts.py`
原样保留，`voice/__init__.py` 按平台自动分派。

### 用户原话关联（第一版）

`dh/memory/associations.py` 在 Writer 写入新原话时，为明确的中文偏好、评价、风险判断、情境动作建立一跳关联。每条证据保留 obs_id，使用独立的 memory_link 表。打开数据库时自动建表，不回填旧对话，也不改变原始记录。当前仅区分用户和泛称的朋友，不对多个朋友做身份推断。

聊天上下文在原有检索之外补充最多四条关联。按人和话题筛选，较具体的条件优先；相反偏好以最近陈述为准。单条初始权重 0.45，半衰期暂定 90 天，同一关联间隔不足 30 分钟只计一次。低于 0.05 时退出关联补充，原话仍可被普通语义检索找到。权重只影响关联召回，不表示事实概率。整句撤回会停用该句的关联。联想、助手发言和检索本身不产生学习证据。

运行 `.venv/bin/python tests/test_associations.py` 可验证人物区分、改口、衰减、重启和撤回。此版本没有训练模型，未接入离线游移或识海图形展示。

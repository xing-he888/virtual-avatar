# Memory v2 改造进度与交接清单

更新时间：2026-12-23
开发分支：`feat/memory-v2`，基线为 `main` 的 `8ec0083`。

---

## 一、Git 基线与提交记录

- 改造前基线：`8ec0083`
- `16332b6`：存档 Memory v2 沙盒原型（`memory_v2_sandbox/`）与调研笔记（`MEMORY_PLASTICITY_RESEARCH.md`）
- `ac5de3f`：正式封装 `dh/memory_v2/` 并接入主链路，全仓 18 项离线/UI/语音测试（含 190 项 UI 断言与 `tests/test_memory_v2.py`）全部通过

---

## 二、已完成并生效的工作

### 1. 正式模块 `dh/memory_v2/`
- `dh/memory_v2/engine.py`：
  - 单文件 SQLite（随主库路径自动落盘为 `data/xiaoxing_v2.db` / `data/walle_sim/walle_sim_v2.db`，内存库不落盘，零 Chroma 依赖）
  - 线程安全 `RLock`、预分配/增量 numpy 向量矩阵、归档 `turns` 向量按需读 BLOB、边变更局部更新邻接表、脏数据分批幂等睡眠巩固
  - 认知边界切块、$W^+/W^-$ 情境门控稀疏扩散、CMR 上下文漂移、三维正交属性（`truth_conf / retrievability / stability`）、RIF 精准压制与 7 天指数恢复、FAB 情绪衰减（受神经质 `N` 调制）、回溯性情绪增强、持久化冷却与敏感/禁提事件标记、后台异步 LLM 精修队列
- `dh/memory_v2/gate.py`：
  - 前额叶表达克制门控：`silent_hints` 严格隔离（绝不传未放行事件原文）、双重冷却（同事件/簇 24h + 全局主动联想 ≥ 6 轮，每轮最多 1 条）、按实际说出记账（`mark_spoken`）、明确追问绕过冷却、“别再提”禁提指令、输入字符/历史硬预算

### 2. 主链路已接入点
- `dh/config.py`：新增 `MEMORY_V2_ON = True`、`MEMORY_V2_MOOD_FB_CAP = 0.12`
- `dh/core/tick.py`：
  - `DigitalHuman.__init__` 挂载 `memory_v2` 与 `memory_v2_gate`（复用已有 `embed_fn`，不重复加载 BGE）
  - `hear()` 同步写入用户原话，并在 `speaker="小星"` 时自动调用 `memory_v2_gate.mark_spoken()` 记账
  - `idle()` 同步触发 `memory_v2.sleep_consolidate()`
  - 新增 `apply_v2_mood_feedback()`（有界 `±0.12`，不计入用户信任账本）
- `dh/context.py`：保留原有 `fact` 双时态精确点查；D 路接入 `memory_v2.recall() + gate.filter()`，尊重旧关联层 `hidden_obs` 人物隔离与 `revoked` 撤回屏蔽，并将克制后的记忆段拼入 `render_memory_block()`
- `dh/brain/nodes.py`：`node_affect` 接入有界触景生情情绪脉冲
- `web/chat_service.py` & `web/server.py`：挂接 `self.llm`，仅在 `web/server.py` 真实启动时拉起后台异步 LLM 精修线程并在退出时优雅关闭（离线单测不触发外联）
- `tests/test_memory_v2.py`：新增端到端集成测试

---

### 3. 网页普通聊天的触景生情反馈（第 1 项已完成）
- `web/chat_service.py` 在事件评价后取一次上下文，叠加有界的回忆情绪反馈，再复用上下文生成提示词。`reaction` 只统计事件本身的冲击。
- `tests/test_memory_v2.py` 新增网页聊天回归测试，验证单次召回和提示词生成前的情绪变化。

### 4. 改口、整句撤回和面板遗忘（第 2 项已完成）
- `DynamicMemoryV2.retract_by_text` 通过原始 turns 定位活跃情景。业务入口用原话和来源时间匹配，保留原始记录，情景改为 corrected，真实度降到 0.08。封存双向正边，清理相关缓存和待处理边，更新图版本，引用旧证据的图式下线等待重新巩固。
- 接入网页动态改口、关系冲突、确认与否认、两阶段撤回、面板修正和遗忘。只在 v2 中有情景的原话也可整句撤回。延迟到达的模型精修不能恢复已撤回的边。
- 粒度为整个情景，同一情景内合并的多轮原话一起退出活跃召回。网页改口单独分段。两库独立提交，未回填历史撤回。
- 离线回归见 `tests/test_v2_retraction.py`。

### 5. 对话自动修正归因与否认关联（第 3 项已完成）
- `dh/memory_v2/attribution.py` 识别正反两种因果纠正语序及明确的无关声明。参考[汉语否定焦点识别研究](https://aclanthology.org/2020.ccl-1.51/)和[汉语否定线索识别](https://aclanthology.org/W17-1809/)，分别检查否定线索和被否定的对象。采用项目本地规则，未引入额外模型。疑问、假设、转述、双重否定有保守过滤。省略结果时需要被排除项已有唯一状态邻居。
- `engine.py` 沿用已有参数，明确归因建立权重 0.88 的双向因果边，旧原因正边乘 0.35。明确无关封存正边，建立权重 0.90 的双向抑制边。普通共现不重开已否认的边，明确的新归因可更新否认。
- 后台精修可选返回 attribution，检查原文、共同结果与方向，避免规则和模型重复衰减。规则集中于单句表达，复杂跨句指代暂不推断。撤回情景不会自动回滚历史概念权重。
- `tests/test_v2_attribution.py` 覆盖离线、重启、歧义、模型校验、后台队列和过期结果。测试使用模拟模型。

### 6. 记忆海视觉与数据层重构（第 4 项已完成）

- 打开 [记忆海](http://127.0.0.1:8787/nebula)。星河底图为程序生成的本地纹理 `web/static/tide.webp`，Canvas 绘制带光照的行星、轨道、星点和关联。星尘为装饰，记忆星来自只读快照。
- 默认展示概览，悬停或点击点亮一跳关联，蓝色实线与暖红虚线区分正负关系。支持搜索、图层筛选、拖动旋转、缩放、双指手势、巡航和复位。窄屏详情从下方展开。聊天页的嵌入与退出消息保留。
- `dh/memory_v2/nebula.py` 是 API 和 `tools/nebula_build.py` 共用的只读构建器。打开和刷新均读取双库，不再依赖旧 JSON 缓存。视图读取最近 2000 条活跃情景与最近 2000 条用户原话、关联概念、有效图式和活跃事实，按时间与原文去重。历史话题用关键词归组，无旧记录回填。无图式时筛选项置灰。
- 命令行可用 `.venv/bin/python tools/nebula_build.py --out /tmp/nebula.json` 导出新版格式。旧的谱布局、向量回写及相关参数已移除。
- 验证包括 `tests/test_nebula.py` 临时双库、`tests/test_ui.py` 190 项断言，以及 Chrome 1280×800、390×844、320×600 的交互检查。真实库当前尚无 v2 情景，图式和抑制边在临时库验证。

## 三、交接状态

四项改造已分别提交。运行 `.venv/bin/python web/server.py 8787 0` 可在关闭空闲游移的情况下预览。

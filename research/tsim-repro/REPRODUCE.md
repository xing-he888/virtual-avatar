# SCALE-QA 复现记录

本地目录为 research/tsim-repro，运行时资源位于 ../../data/tsim。只复现基础检索与证据覆盖。仓库代码没有修改。Gemini 用 agy 的 gemini-helium-xhigh 模型核查资料，实际运行使用本地 Python 和 Torch，未调用远程生成、嵌入或裁判。Gemini 本身的调用消耗账号额度。

## 数据来源与版本

- [SCALE-QA](https://github.com/LordTARN1SHED/SCALE-QA/tree/932193c2dcc1d4091783cb3ad7cea8cf578681fa)，Feng 等，题目及说明依 CC BY 4.0 使用。将发布的样本按官方生成器混入背景，未改题。tsim_reference 单独采用 Apache-2.0。原始提交见 commit。
- 干扰材料包含 [WildChat](https://huggingface.co/datasets/allenai/WildChat) 的数据，Zhao et al., [WildChat: 1M ChatGPT Interaction Logs in the Wild](https://arxiv.org/abs/2405.01470)，依 [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) 使用。通过 hf-mirror.com 取得上游 f66566ceaaeb619dd98ffb0f3bf3ce1f86775ac4 的第一个分片，按官方脚本提取和规范化。上游分片及两个输出的 SHA-256 由脚本核验，见 noise.log。未把原始对话或个人数据放进汇总表。
- 本地 [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) 通过 hf-mirror.com 获取，1024 维，最大长度 512，CLS 池化，归一化。权重及源码压缩包校验摘要见 hashes.txt。初步环境排查曾用本机小模型，正式结果只取 large 版。
- 依赖通过 uv pip install --target 安装到专用 packages，覆盖项目解释器导入路径而不替换项目的包。见 versions.txt。Standard RAG 的 SentenceTransformer 自动使用 Apple MPS，TSIM 上游实现无 CUDA 时指定 CPU。二者编码设备不同，且运行有重叠，耗时只能描述这次部署，不能用于公平硬件测速。

## 本机复现命令

从本目录启动。已构建好的 exact 可以直接使用，无需重建。若重新构建，确保新输出目录为空并先阅读上游条款。仓库的三轮样例仅用于检查接口。

```sh
source env.sh
(cd "$D/src" && "$P" -B build_eval_dataset.py --context-budget 128k --noise-module "$D/pinned/processed_noise.py" --output-dir "$D/exact")
mkdir -p exact-batches
"$P" -B worker.py standard
"$P" -B worker.py tsim
"$P" -B summarize.py
```

已有逐题结果可用 python3 -B gemini-analysis/analysis.py 离线复核。此脚本只改了读取目录以共用同一份 CSV。hashes.txt 中的路径相对于 data/tsim。

worker.py 对已满且行数正确的批次跳过；重算可选新输出目录或另存原结果后再启动。两个 worker 可分别运行。每批新建独立进程及临时数据库，避免重复导入历史。中断时若一批只有部分输出，需重建该批索引。本轮先前被中断的首条记录已另存，未重复计数。

## 评测路径

- 官方 build_eval_dataset.py，128000 估计 token，paper-exact，3000 题，truth_cap_ratio 0.82，默认抽样与干扰种子 20260420。与主实验一样，按长度分成四批，每批混合种子 2024。不同批次没有共享历史。生成器按块打乱混排，并非每句话都被插入干扰。
- retrieve.py 是外层评测脚本。调用 [主运行器](https://github.com/LordTARN1SHED/SCALE-QA/blob/932193c2dcc1d4091783cb3ad7cea8cf578681fa/tsim_reference/src/eval/original_main_runner.py) 的 load_runtime_package、build_mixed_history、method_config、inject_history_for_method 与 PromptManager.build_eval_prompt，然后调用原始类 retrieve_context。逐项断言 TSIM 配置等于冻结配置。没有改分段、权重、模型结构或搜索逻辑。未使用会直接提供标注的 run_eval.py 样例。真实检索小样例见 bge-smoke.log。
- 题面和选项按主运行器格式传入，不传正确答案或证据；仅在返回后读取 expected_doc 计分。主运行器的 expected_hit_rank 忽略大小写与空白，按包含关系判定；源码还允许长证据反向包含整个返回项。任一命中及首个命中位置直接沿用该函数。全部命中为在五个返回单元中逐条检查该题每条标注。按论文附录 E.1 定义汇总；未发现专门生成表 22 的完整独立脚本，不能保证诊断提示和匹配细节逐项等同。
- Standard 返回五条消息，TSIM 返回五个重建事件，长度不相等。上下文大小沿用运行器的单元空白分词数乘1.3向下取整后求和，非生成器精确分词。多证据子集列出至少两条标注的题。全部命中不要求同一事件包含所有证据，不是论文 Co-containment。
- 不生成答案、不把模型问答写回，不能用来复现主表的答题正确率、闭环 CL Hit 或回答延迟。无连续真实用户验证。二者命中差包括返回上下文量差异，不归因为单一模块。

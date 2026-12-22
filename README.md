# 小星 · Virtual Avatar

小星是一个带长期记忆的中文虚拟人。你可以在网页里和它聊天、查看记忆之间的联系，也可以让它在 MuJoCo 里驾驶瓦力。

<p align="center">
  <img src="robot/portrait.png" width="42%" alt="瓦力正面，抬手打招呼">
  <img src="robot/side.png" width="42%" alt="瓦力侧面，展示履带和机械臂">
</p>

<p align="center">瓦力仿真模型 · <a href="robot/README.md">操作说明</a> · <a href="robot/WALL-E.blend">Blender 源文件</a></p>

## 可以试什么

| 试一试 | 观察什么 |
| --- | --- |
| 先说「我喜欢喝咖啡」，再说「最近改喝茶了」 | 在记忆星图里查看两次对话的关联，看看小星怎样处理新旧偏好 |
| 在网页里打开摄像头，问「桌上有杯子吗」 | 回复下方会标出这次用了本地识别还是远程模型 |
| 在瓦力语音驾驶里说「往前走半米，左转」 | 看它执行动作，途中说「停下」或按空格急停 |

## 快速开始

在项目根目录创建 Python 虚拟环境。以下命令适用于 macOS。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**体验记忆与情绪**　运行 `python demo_memory_flow.py`，无需 API Key。

**打开网页**　运行 `python web/server.py`，访问 [本机聊天页](http://127.0.0.1:8787)。可在设置里配置对话模型。不开启摄像头也能聊天。

**驾驶瓦力**　先试键盘控制，用方向键或 WASD 移动，空格制动。

```bash
python -m pip install mujoco glfw
python robot/sim.py
```

需要语音驾驶时，按[本地语音配置](GUIDE.md#本地语音配置)准备模型，再运行下面的命令。请允许麦克风访问，推荐安装[本地中文识别](robot/README.md#本地中文识别)。未安装时回退 Whisper，首次使用需下载权重。

```bash
python -m pip install openai-whisper
python robot/sim.py --voice
```

## 平原湖校区漫游 · campus-voice 分支

校园网页加载由 [Blender 原模型](robot/WALL-E.blend) 导出的瓦力，MuJoCo 负责移动和碰撞。可在南门广场、行政楼前和图书馆前切换起点。安装上面的仿真依赖后，任选一种方式启动。

```bash
python robot/campus_voice.py --no-voice  # 键盘驾驶，不使用麦克风
python robot/campus_voice.py             # 需要先完成本地语音配置
```

浏览器会自动打开校园。使用 WASD 或方向键驾驶（速度为原 1.5 倍），空格急停，R 回到当前起点。语音模式聚焦**机器人本体 Agent 控制**：不限单步距离（说多少米走多少米），支持单步/实时调速与默认速度（0.2–3×）、转头与环顾（同步 MuJoCo 与 3D 模型）、边走边聊和实测状态查询，撞障后汇报已走/剩余距离并等待回复。按 H 切换监听模式，终端按 Ctrl+C 关闭服务。

[校园操作和模型导出说明](robot/README.md#校园物理仿真) · [进度与限制](GUIDE.md#校园仿真进度)

## 最近更新 · 2026 年 12 月 22 日

瓦力语音默认优先使用 SenseVoice Small 和 Silero VAD。已加入上下文纠错，机器人与语音情绪共 76 项离线测试通过。合成中文指令已验证识别和急停分类，待真人麦克风复测。

校园已接入建筑、树干、路灯和边界碰撞，并将语音控制收口为机器人本体 Agent 模式。当前物理地面为平面，尚不支持按地点名称自主导航。

瓦力在大模型流式生成时通过本地 **CosyVoice3** 预合成首句，保留原参考音色和情绪。三条联网问句从模拟输入结束到预计首音为 4.22–5.34 秒。详见[测试及加速设置](robot/README.md#本地-cosyvoice3-语音加速)。

语音合成在本机完成。对话、动作决策和部分看图请求可能使用远程模型。瓦力目前只在仿真中运行，记忆与日常聊天分开保存，尚未接入摄像头。

[使用指南与测试记录](GUIDE.md) · [瓦力按键与语音指令](robot/README.md) · [记忆和情绪系统架构](ARCHITECTURE.md)

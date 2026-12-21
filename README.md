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

需要语音驾驶时，按[本地语音配置](GUIDE.md#本地语音配置)准备模型，再运行下面的命令。首次使用需下载 Whisper 权重，并允许麦克风访问。

```bash
python -m pip install openai-whisper
python robot/sim.py --voice
```

## 最近更新 · 2026 年 12 月 21 日

瓦力默认用本地 **CosyVoice3** 合成语音。平常语气保持原样，其他语气也保留参考录音和文字稿。首次加载较慢，模型不可用时自动切回 macOS 婷婷。想直接使用系统语音，可运行 `WALLE_TTS=say python robot/sim.py --voice`。

语音合成在本机完成。对话、动作决策和部分看图请求可能使用远程模型。瓦力目前只在仿真中运行，记忆与日常聊天分开保存，尚未接入摄像头。

[使用指南与测试记录](GUIDE.md) · [瓦力按键与语音指令](robot/README.md) · [记忆和情绪系统架构](ARCHITECTURE.md)

# 瓦力外壳展示

在项目根目录运行 `./robot/查看瓦力.command`。鼠标左键拖动旋转，滚轮缩放。XML 与同目录四张材质 PNG 需一起保留。内置相机 portrait 与 side。

当前为静态外观模型，按用户提供的单张照片估算比例、厚度和非正面细节。履带、手臂均为固定姿势，无驱动和接触响应。不会读写小星的记忆库或调用摄像头。

开发环境为 Python 3.13、MuJoCo 4.2.0、NumPy、Pillow。运行 `.venv/bin/python robot/build.py` 会重新生成 MJCF、材质与预览图。建模单位毫米，导出时换算为米。

## MuJoCo 动态演示

在项目根目录运行 `./robot/启动瓦力仿真.command`。依赖项目 .venv 中的 mujoco==4.2.0、numpy 和 glfw。自动循环约 12 秒，每轮重置。按住方向键或 WASD 手动驾驶，松开即制动。空格停止，R 回原点，P 重新演示，Esc 退出。

sim.py 在内存中为静态 XML 加入自由底盘、两只隐藏差速驱动轮、前后低摩擦支点和颈部伺服。履带板固定，不模拟逐节啮合。独立运行，无需 Blender 或小星服务。运行 `.venv/bin/python robot/sim.py --check` 可无窗口测试位移、转向和回程误差。

## 小星语音驾驶 · Xiaoxing AI

双击「小星语音驾驶.command」，等待 Ready 后默认进入常驻唤醒模式（`WAKE: SLEEP`）：直接喊「小星」或「瓦力」即可唤醒并进入 15 秒连续对话窗口（`WAKE: ACTIVE`），也可连说「小星，往前走半米」。播报或运动期间说「停 / 停下 / 停停停 / 别动」或喊唤醒词可触发语音急停与打断。按 `H` 在 `WAKE → DIRECT → OFF` 三种模式间切换；按住或轻按 `V` 手动说话；空格立即急停并作废当前轮（保留监听模式）；`T` 播放合成语音演示，`R` 重置，`Esc` 退出。多个窗口时请使用 Xiaoxing AI。

本机 Whisper base 使用中性中文提示识别语音，优先 MacBook 内置麦克风，ASR 与大脑分为独立线程池运行。对话已接入完整 `dh.brain` 主图（`begin`/`run` + `epoch` 打断安全 + 后台 `affect_clock`/`idle` + `LateExtractor`），并使用独立持久化目录 `data/walle_sim/walle_sim.db`（与日常聊天库 `data/xiaoxing.db` 及其 `chroma/`、`persona.md` 隔离）。默认采用单次前台大模型调用以降低语音延迟，并将主图计算的 `prosody`（情绪语速/语气）映射到本机 Tingting 播报（设 `WALLE_TTS=cosyvoice` 可切换可选 CosyVoice3 后端，合成与播放已解耦防打断复活）。

启动就绪（非 `OFF` 模式）后会按历史间隔主动打招呼；空闲游移（`IDLE_WANDER_S`）产生的联想会回注下一轮对话，并在冷却（默认 180 秒）且非静默时段（23:00–08:00）主动以「说起来… / 让我想起…」轻声搭话并打开 15 秒连续回复窗口。

模型决定是否运动，程序仅校验动作类型、数值和长度。最多四步，前后每步最多 2 米、左右转每步最多 360 度。无摄像头或路径规划。识别和模型可能判断错误，仅限仿真。网络失败或输出非法 JSON 时明确停下，不回退到固定口令。

本地测试：在项目根目录运行 `.venv/bin/python -m unittest discover -s robot`。`check_voice.py` 另需网络、配置的模型和 macOS Tingting，不使用麦克风。

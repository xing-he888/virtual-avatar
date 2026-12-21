# 瓦力外壳展示

在项目根目录运行 `./robot/查看瓦力.command`。鼠标左键拖动旋转，滚轮缩放。XML 与同目录四张材质 PNG 需一起保留。内置相机 portrait 与 side。

当前为静态外观模型，按用户提供的单张照片估算比例、厚度和非正面细节。履带、手臂均为固定姿势，无驱动和接触响应。不会读写小星的记忆库或调用摄像头。

开发环境为 Python 3.13、MuJoCo 4.2.0、NumPy、Pillow。运行 `.venv/bin/python robot/build.py` 会重新生成 MJCF、材质与预览图。建模单位毫米，导出时换算为米。

## MuJoCo 动态演示

在项目根目录运行 `./robot/启动瓦力仿真.command`。依赖项目 .venv 中的 mujoco==4.2.0、numpy 和 glfw。自动循环约 12 秒，每轮重置。按住方向键或 WASD 手动驾驶，松开即制动。空格停止，R 回原点，P 重新演示，Esc 退出。

sim.py 在内存中为静态 XML 加入自由底盘、两只隐藏差速驱动轮、前后低摩擦支点和颈部伺服。履带板固定，不模拟逐节啮合。独立运行，无需 Blender 或小星服务。运行 `.venv/bin/python robot/sim.py --check` 可无窗口测试位移、转向和回程误差。

## 小星语音驾驶 · Xiaoxing AI

双击「小星语音驾驶.command」，等待 Ready 后默认进入**常驻语音直听模式（`DIRECT`）**：不需要叫名字，直接开口说话就会识别并回应，也可直接说「往前走半米」「左转」。播报或运动期间说「停 / 停下 / 停停停 / 别动」可立即语音急停与打断。按 `H` 在 `DIRECT → OFF → WAKE → DIRECT` 三种模式间切换（切到 `WAKE` 可开启「小星 / 瓦力」唤醒词模式）；按住或轻按 `V` 手动说话；空格立即急停并作废当前轮（保留监听模式）；`T` 播放合成语音演示，`R` 重置，`Esc` 退出。多个窗口时请使用 Xiaoxing AI。

本机 Whisper 默认使用 `base`（可设 `WALLE_WHISPER_MODEL=small` 或 `medium` 切换）与中性中文提示，开启复读折叠与置信度后过滤（急停无条件放行，低置信度转写拦截在进入大脑前以防乱码误伤情绪）。优先 MacBook 内置麦克风，ASR 与大脑分为独立线程池运行，播报后 2.0 秒回声尾窗内同时匹配文本与同向动作距离。对话已接入完整 `dh.brain` 主图（`begin`/`run` + `epoch` 打断安全 + 后台 `affect_clock`/`idle` + `LateExtractor`），并使用独立持久化目录 `data/walle_sim/walle_sim.db`（与日常聊天库 `data/xiaoxing.db` 及其 `chroma/`、`persona.md` 隔离）。默认每轮前台调用一次大模型。

### 2026-12-21 · 瓦力默认使用本地 CosyVoice3

启动语音驾驶后，首次播报时加载模型。使用本机的 `data/voice_default.wav` 和同名 `.txt` 文字稿。平常语气沿用原来的零样本合成，其他语气保留参考录音和文字稿，并加入情绪指令。自定义音色保持原速，不做后期移调。切换参考音色时同步更新各语气。系统语音可通过 `WALLE_TTS=say` 手动启用，模型缺失或合成失败时自动回退到婷婷。

本地合成需要等待，首次加载尤其慢。情绪强度仍有波动。之前的真机麦克风测试使用旧语音，切换后还需实测扬声器回声与语音打断。

启动就绪（非 `OFF` 模式）后会按历史间隔主动打招呼；空闲游移（`IDLE_WANDER_S`）产生的联想会回注下一轮对话，并在冷却（默认 180 秒）且非静默时段（23:00–08:00）主动以「说起来… / 让我想起…」轻声搭话并打开 15 秒连续回复窗口。

模型决定是否运动，程序仅校验动作类型、数值和长度。最多四步，前后每步最多 2 米、左右转每步最多 360 度。无摄像头或路径规划。识别和模型可能判断错误，仅限仿真。网络失败或输出非法 JSON 时明确停下，不回退到固定口令。

本地测试：在项目根目录运行 `.venv/bin/python -m unittest discover -s robot`。`check_voice.py` 另需网络、配置的模型和 macOS Tingting，不使用麦克风。

## 校园物理仿真

从仓库根目录运行 `.venv/bin/python robot/campus_voice.py --no-voice`，或使用
`.venv/bin/python robot/campus_voice.py` 开启语音。网页显示 MuJoCo 联动后，
选择行政楼前，按住 W 直行约 20 秒可撞到旗杆底座，按 S 后退。A、D 转向，空格急停，R 回到当前出生点。
WASD 和方向键速度为原来的 1.5 倍，语音速度不变。手动驾驶、复位或切换起点后若显示 OFF，按 H 切回 DIRECT。

**语音控制机器人本体（Agent 模式）**　说多少米就走多少米，不再限制单步 2 米。一句话最多 6 个动作，按说话顺序执行。边走边聊天、查状态或调速不会打断当前行走。

| 说法示例 | 效果 |
| --- | --- |
| 往前走十米，走快点 | 只改这一步的速度（0.2–3 倍） |
| 慢一点 / 快一点（行走中） | 实时调速，保留原目标和剩余距离 |
| 以后都走快点 / 恢复正常速度 | 修改语音移动的默认速度 |
| 向左看 / 回正 / 左右看看 | 控制脖子伺服转动（−55° 到 +55°）或环顾 |
| 你在哪 / 还剩多少米 | 依据实测 `robot_state` 汇报状态，不打断移动 |
| 带我去图书馆前 / 回到出生点 | 机器人复位或传送到出生点 |
| 换成唤醒词模式 / 关闭监听 | 切换监听模式（关闭后按 H 恢复） |
| 继续走 / 停！ | 显式恢复被中断行程，或立即急停取消 |

语音移动途中撞到障碍时，瓦力会停车、播报已走/剩余距离并保持静止等你回复，不会擅自绕路或超时重启。校园场景 UI（白昼/夜晚/雨夜/鸟瞰/楼名标注/自动环绕）仍由页面手动控制，不混入机器人语音指令。
仅体验网页预设路线巡逻时运行 `.venv/bin/python robot/campus_demo.py`。请通过本地服务访问，直接打开 HTML 可能因浏览器限制而无法加载 GLB。关闭页面后，在终端按 Ctrl+C 停止服务。

物理场景采用平地和简化碰撞体。建筑、围墙、绿化岛使用地图 SOLIDS 的矩形范围，
树干、路灯和旗杆底座使用圆柱，礼堂使用椭球。车身额外配置与网页显示比例匹配的
碰撞盒。网页台阶及坡面高度仍为视觉效果，草地与道路使用相同的地面摩擦。
调整地图布局后，运行以下命令重新生成碰撞数据并验证。运行仿真本身无需 Chromium。

```sh
.venv/bin/python robot/export_campus.py "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
.venv/bin/python -m unittest discover -s robot
```

网页直接加载随仓库提供的 `robot/campus/walle.glb`，日常运行无需 Blender。
更新原始模型后，可在仓库根目录用 Blender 5.3 重新导出。导出脚本依赖原文件的部件名称和轮毂位置。

```sh
blender -b --factory-startup --disable-autoexec robot/WALL-E.blend -P robot/export_robot.py
```

本地 GLTFLoader 来自 Three.js r128，见[许可证](campus/THREE-LICENSE.txt)。

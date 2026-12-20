# 瓦力外壳展示

在项目根目录运行 `./robot/查看瓦力.command`。鼠标左键拖动旋转，滚轮缩放。XML 与同目录四张材质 PNG 需一起保留。内置相机 portrait 与 side。

当前为静态外观模型，按用户提供的单张照片估算比例、厚度和非正面细节。履带、手臂均为固定姿势，无驱动和接触响应。不会读写小星的记忆库或调用摄像头。

开发环境为 Python 3.13、MuJoCo 4.2.0、NumPy、Pillow。运行 `.venv/bin/python robot/build.py` 会重新生成 MJCF、材质与预览图。建模单位毫米，导出时换算为米。

## MuJoCo 动态演示

在项目根目录运行 `./robot/启动瓦力仿真.command`。依赖项目 .venv 中的 mujoco==4.2.0、numpy 和 glfw。自动循环约 12 秒，每轮重置。按住方向键或 WASD 手动驾驶，松开即制动。空格停止，R 回原点，P 重新演示，Esc 退出。

sim.py 在内存中为静态 XML 加入自由底盘、两只隐藏差速驱动轮、前后低摩擦支点和颈部伺服。履带板固定，不模拟逐节啮合。独立运行，无需 Blender 或小星服务。运行 `.venv/bin/python robot/sim.py --check` 可无窗口测试位移、转向和回程误差。

## 小星语音驾驶 · Xiaoxing AI

双击「小星语音驾驶.command」，等待 Ready。按住 V 说话，松开发送。也可轻按 V 开始、再按一次结束。H 开关免按模式，开启时等待说话，停顿约 0.85 秒自动提交，最长约 10 秒。模型思考、播报或执行期间暂停免按收音。空格立即刹车并关掉免按，V 可中断旧动作重新提问。T 播放合成语音演示（走模型服务，会产生调用），R 重置，Esc 退出。多个窗口时请使用 Xiaoxing AI。

本机 Whisper base 识别中文，优先 MacBook 内置麦克风。转写和本次模拟会话的上下文发送给 web/api_settings.local.json 配置的模型，可能产生费用。聊天通过 DigitalHuman.hear 使用内存库，退出后不写入日常聊天数据库。转写和回复会在终端显示。Tingting 在本机播报。首次运行需下载 Whisper 权重，并安装 torch、openai-whisper、openai、scipy、sounddevice、soundfile 等项目依赖。

模型决定是否运动，程序仅校验动作类型、数值和长度。最多四步，前后每步最多 2 米、左右转每步最多 360 度。无摄像头或路径规划。识别和模型可能判断错误，仅限仿真。网络失败时停止，不回退到固定口令。

本地测试：在项目根目录运行 .venv/bin/python -m unittest discover -s robot。check_voice.py 另需网络、配置的模型和 macOS Tingting，不使用麦克风。

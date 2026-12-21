"""Unified WALL-E campus voice simulation: MuJoCo physics + Xiaoxing Voice + 3D campus map."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import mujoco as mj

ROBOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROBOT_DIR.parent
CAMPUS_DIR = ROBOT_DIR / "campus"
PAGE = "campus_map.html"
PORT = 8765

for p in (str(ROBOT_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import sim as walle_sim  # noqa: E402

from campus_physics import ORIGIN, add_campus, blocked, reset_pose, to_map

SPAWNS: dict[str, tuple[float, float, float]] = {
    "south": (*ORIGIN, 0.0),
    "xz": (324.0, 362.0, 0.0),
    "lib": (307.0, 222.0, 0.0),
}

KEYBOARD_SPEED = 1.5
DRIVE_MODES = {"forward", "back", "left", "right", "stop"}


class CampusVoiceState:
    def __init__(self, use_voice: bool = True) -> None:
        self.lock = threading.Lock()
        self.use_voice = use_voice
        self.running = True
        self.spawn_name = "south"
        self.spawn_x, self.spawn_z, self.spawn_yaw = SPAWNS["south"]
        self.mode = "stop"
        self.action = "stop"
        self.listen_mode = "off"
        self.status = "模拟已就绪" if not use_voice else "正在初始化小星语音与大脑…"
        self.x = self.spawn_x
        self.z = self.spawn_z
        self.yaw = self.spawn_yaw
        self.speed = 0.0
        self.seq = 0
        self.ptt_active = False
        self.cmd_queue: list[dict[str, Any]] = []
        self.last_pose = (self.x, self.z)
        self.voice_speed = 1.0
        self.neck_deg = 0.0
        self.agent_state = "idle"

    def push_cmd(self, payload: dict[str, Any]) -> None:
        with self.lock:
            self.cmd_queue.append(payload)

    def pop_cmds(self) -> list[dict[str, Any]]:
        with self.lock:
            if not self.cmd_queue:
                return []
            cmds = self.cmd_queue
            self.cmd_queue = []
            return cmds

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ok": True,
                "voice_enabled": self.use_voice,
                "x": round(self.x, 3),
                "z": round(self.z, 3),
                "yaw": round(self.yaw, 4),
                "speed": round(self.speed, 3),
                "mode": self.mode,
                "action": self.action,
                "listen_mode": self.listen_mode,
                "status": self.status,
                "ptt_active": self.ptt_active,
                "spawn": self.spawn_name,
                "seq": self.seq,
                "voice_speed": self.voice_speed,
                "neck_deg": self.neck_deg,
                "agent_state": self.agent_state,
            }


def make_handler(shared: CampusVoiceState):
    class CampusHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def _send_json(self, data: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] == "/api/state":
                self._send_json(shared.snapshot())
                return
            super().do_GET()

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/api/cmd":
                self._send_json({"ok": False, "error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(min(length, 8192)) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"ok": False, "error": "invalid json"}, 400)
                return
            if not isinstance(payload, dict):
                self._send_json({"ok": False, "error": "payload must be object"}, 400)
                return
            shared.push_cmd(payload)
            self._send_json({"ok": True})

    return functools.partial(CampusHandler, directory=str(CAMPUS_DIR))


class ReusableServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def start_server(shared: CampusVoiceState, start_port: int = PORT) -> tuple[ReusableServer, int]:
    handler = make_handler(shared)
    for port in range(start_port, start_port + 20):
        try:
            srv = ReusableServer(("127.0.0.1", port), handler)
            return srv, port
        except OSError:
            continue
    raise RuntimeError(f"No free port found in range {start_port}-{start_port + 19}")


def apply_voice_events(shared: CampusVoiceState, voice, m, d) -> bool:
    """Apply robot-scoped non-motion voice controls. Returns True when the robot was teleported."""
    moved = False
    for action, value in voice.pop_events():
        if action == "spawn" and value in SPAWNS:
            reset_pose(m, d, *SPAWNS[value])
            shared.spawn_name = value
            shared.spawn_x, shared.spawn_z, shared.spawn_yaw = SPAWNS[value]
            shared.last_pose = (shared.spawn_x, shared.spawn_z)
            moved = True
        elif action == "reset":
            reset_pose(m, d, *SPAWNS[shared.spawn_name])
            shared.last_pose = SPAWNS[shared.spawn_name][:2]
            moved = True
        print("Voice control", action, value, flush=True)
    return moved


def run_sim_loop(shared: CampusVoiceState, spoken_demo: bool = False) -> None:
    m = walle_sim.model(environment=add_campus)
    d = mj.MjData(m)
    bumper = m.geom("bumper").id
    mj.mj_forward(m, d)

    voice = None
    if shared.use_voice:
        from speech_control import Voice  # noqa: E402

        voice = Voice()
        if spoken_demo:
            voice.start_demo()
        with shared.lock:
            shared.listen_mode = voice.listen_mode()
            shared.status = voice.status

    last = time.monotonic()
    acc = 0.0
    mode = "stop"
    action = "stop"
    manual = False
    tick_dt = 1.0 / 30.0

    try:
        while shared.running:
            # 处理网页端发来的按键/按钮命令
            for cmd in shared.pop_cmds():
                kind = cmd.get("type")
                if kind == "drive":
                    target = cmd.get("mode", "stop")
                    if target in DRIVE_MODES:
                        if voice and target != "stop":
                            voice.cancel()
                        manual = target != "stop"
                        mode = target
                elif kind == "stop":
                    if voice:
                        voice.emergency_stop()
                    mode = "stop"
                elif kind == "reset":
                    if voice:
                        voice.cancel()
                    reset_pose(m, d, *SPAWNS[shared.spawn_name])
                    shared.last_pose = SPAWNS[shared.spawn_name][:2]
                    mode = "stop"
                elif kind == "teleport":
                    name = str(cmd.get("target", "south"))
                    if name in SPAWNS:
                        if voice:
                            voice.cancel()
                        reset_pose(m, d, *SPAWNS[name])
                        shared.spawn_name = name
                        shared.spawn_x, shared.spawn_z, shared.spawn_yaw = SPAWNS[name]
                        shared.last_pose = (shared.spawn_x, shared.spawn_z)
                        mode = "stop"
                elif kind == "cycle_mode" and voice:
                    voice.cycle_mode()
                    mode = "stop"
                elif kind == "ptt_press" and voice:
                    mode = "stop"
                    if not voice.stream:
                        voice.press()
                elif kind == "ptt_release" and voice:
                    if voice.stream:
                        voice.release()
                elif kind == "ptt_toggle" and voice:
                    mode = "stop"
                    if voice.stream:
                        voice.release()
                    else:
                        voice.press()

            # 轮询小星语音与大脑
            if voice:
                received = voice.poll()
                if received:
                    manual = False
                    mode = received
                    print(
                        "Simulation",
                        mode,
                        d.qpos[:2].round(3),
                        "yaw quaternion",
                        round(float(d.qpos[6]), 3),
                        flush=True,
                    )

            # 推进 MuJoCo 物理
            now = time.monotonic()
            frame_dt = min(now - last, 0.12)
            last = now
            acc += frame_dt
            while acc >= m.opt.timestep:
                if voice and voice.motion:
                    manual = False
                    next_mode = voice.advance(d)
                    if mode != next_mode:
                        print("Voice drive", next_mode, d.qpos[:2].round(3), round(float(d.qpos[6]), 3), flush=True)
                    mode = next_mode
                    if apply_voice_events(shared, voice, m, d):
                        mode = "stop"
                action = walle_sim.drive(d, mode)
                if voice:
                    d.ctrl[2] = voice.neck_rad()
                if manual and mode != "stop":
                    d.ctrl[:2] *= KEYBOARD_SPEED
                elif voice and voice.motion and mode != "stop":
                    d.ctrl[:2] *= voice.drive_speed()
                mj.mj_step(m, d)
                if voice and voice.motion and blocked(d, bumper, mode):
                    voice.report_obstacle(d)
                    mode = "stop"
                acc -= m.opt.timestep

            # 映射 MuJoCo 坐标 -> 校园 Three.js 坐标（本地 -Z 朝北，+yaw 左转）
            mx = float(d.qpos[0])
            my = float(d.qpos[1])
            myaw = 2.0 * math.atan2(float(d.qpos[6]), float(d.qpos[3]))
            cx, cz = to_map(mx, my)
            cyaw = myaw
            prev_x, prev_z = shared.last_pose
            speed = math.hypot(cx - prev_x, cz - prev_z) / max(frame_dt, 1e-3)
            shared.last_pose = (cx, cz)

            with shared.lock:
                shared.x = cx
                shared.z = cz
                shared.yaw = cyaw
                shared.speed = speed
                shared.mode = mode
                shared.action = action
                shared.seq += 1
                if voice:
                    voice.update_pose(cx, cz, math.degrees(cyaw), float(d.time))
                    shared.listen_mode = voice.listen_mode()
                    shared.status = voice.status
                    shared.ptt_active = bool(voice.stream)
                    shared.voice_speed = round(float(getattr(voice, "speed_scale", 1.0)), 2)
                    shared.neck_deg = round(float(getattr(voice, "neck_deg", 0.0)), 1)
                    shared.agent_state = str(getattr(voice, "agent_state", "idle"))

            sleep_for = tick_dt - (time.monotonic() - now)
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        if voice:
            voice.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="WALL-E 3D campus simulation with Xiaoxing voice control.")
    parser.add_argument("--no-voice", action="store_true", help="Run MuJoCo + campus map without microphone/TTS.")
    parser.add_argument("--spoken-demo", action="store_true", help="Trigger a spoken demo command on startup.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    parser.add_argument("--port", type=int, default=PORT, help="Starting localhost port.")
    args = parser.parse_args()

    if not (CAMPUS_DIR / PAGE).is_file():
        raise FileNotFoundError(f"Campus map not found: {CAMPUS_DIR / PAGE}")

    shared = CampusVoiceState(use_voice=not args.no_voice)
    httpd, port = start_server(shared, args.port)
    url = f"http://127.0.0.1:{port}/{PAGE}"

    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    print(f"WALL-E campus voice running at {url}", flush=True)
    print(
        "Controls: H switch mode | V talk/stop | Space emergency stop | WASD/Arrows drive | Ctrl+C exit",
        flush=True,
    )
    if not args.no_browser:
        webbrowser.open(url)

    try:
        run_sim_loop(shared, spoken_demo=args.spoken_demo)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        shared.running = False
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()

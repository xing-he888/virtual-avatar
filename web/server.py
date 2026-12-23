# -*- coding: utf-8 -*-
"""小星聊天页面：HTTP 薄层（路由 + 静态文件 + 启动）。

    GET  /api/state      小星此刻的情绪（PAD + 离散标签 + 表情 + 韵律）与自我叙事
    POST /api/chat       说话 -> 听见(hear) -> 记忆点查 or LLM -> 回复 + 情绪快照
                         （慢路径的 langgraph 工具循环里，模型自己决定是否调
                          send_voice 回一条微信式语音条：base64 内存直达前端，
                          本地零音频文件，经历照常入记忆）
    POST /api/speak      纯合成接口（文字 -> 语音条音频），不写记忆。
                         给模型侧/调试用；页面上没有「把上一句念出来」的按钮
    GET  /api/history    聊天记录（经历层重建；清屏分界时间之后的）
    POST /api/clear_chat 清空聊天窗口（记忆和识海不动，meta 记分界时间）
    GET  /api/graph      识海：记忆星图（three.js 3D 前端的数据源）
    GET  /api/memories   记忆面板：查看 / 修正 / 撤回小星记住的事实
    POST /api/correct    修正一条记忆（双时态：改值保留历史）
    POST /api/forget     撤回一条记忆（不删经历，历史回放仍可还原）
    GET/POST /api/settings          API Key 配置（只落本机，不进 git）
    POST /api/settings/test         用一条 1-token 请求验证连通
    POST /api/avatar                用户换头像（canvas 重编码的 JPEG dataURL；
                                    落 data/avatar.jpg，不进 git）
    POST /api/voice/ref             用户克隆音色：参考 wav + 逐字文字稿
                                    （落 data/voice_ref.wav，不进 git）或 {on:0/1} 切换
    GET  /api/camera/poll           前端长轮询：小星想看一眼时立即返回请求
    POST /api/camera/frame          前端回传抓到的摄像头帧（内存直达，不落盘）
    POST /api/shutdown              优雅关闭（WAL 合并 + 线程退出）

编排逻辑在 chat_service.py（ChatServer），LLM 请求在 llm_client.py，
dh/ 是与网页无关的心智系统本体。运行：
    python web/server.py [端口=8787] [空闲游移秒数=120]
    浏览器打开 http://127.0.0.1:8787
"""
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    from chat_service import ChatServer  # noqa: E402
except ImportError:     # 以包方式导入（import web.server）时走命名空间包路径
    from web.chat_service import ChatServer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

# ---- 识海星云（/api/nebula）----
# 星云的全部几何在 tools/nebula_build.py 里离线算好：谱嵌入定坐标、
# Louvain 定星团、kNN+时序+实体定连线。这里只负责「什么时候重算」。
# 为什么不在请求里现算：谱嵌入 269 星 5ms 没问题，但把 391 条 obs 的
# 向量补齐 + 1.9s 建图放在 HTTP 线程里，前端 5s 轮询会互相踩。
NEBULA_JSON = os.path.join(ROOT, "data", "nebula.json")
NEBULA_BUILD = os.path.join(ROOT, "tools", "nebula_build.py")
# 重算节奏：库里有新经历就重算，但别每来一句话就重算（一次建图 ~2s）。
# 攒够 8 条新经历、或距上次建图超过 120s，才真的跑。
NEBULA_REBUILD_EVERY = 8
NEBULA_MAX_AGE = 120.0
_nebula_lock = threading.Lock()


def _obs_head():
    """(max(obs_id), count(*)) —— 只读连接，WAL 下不挡聊天线程写。"""
    import sqlite3
    try:
        con = sqlite3.connect("file:%s?mode=ro" % os.path.join(
            ROOT, "data", "xiaoxing.db"), uri=True, timeout=1.0)
        try:
            row = con.execute("SELECT COALESCE(MAX(obs_id),0), COUNT(*) "
                              "FROM obs").fetchone()
            return int(row[0]), int(row[1])
        finally:
            con.close()
    except Exception:                             # noqa: BLE001
        return 0, 0


def _nebula_stale(data):
    """星云是否需要重算：新经历够多，或旧到超过保质期。"""
    meta = (data or {}).get("meta") or {}
    built = meta.get("built_at") or 0
    head = meta.get("obs_head") or 0
    now_head, _ = _obs_head()
    if not built:
        return True
    if now_head - head >= NEBULA_REBUILD_EVERY:
        return True
    import time
    return (time.time() - built) > NEBULA_MAX_AGE and now_head > head


def nebula_data(force=False, timeout=180):
    """读 data/nebula.json；过期（或 force）就重跑构建器。

    返回 (data, err)。err 非空时 data 仍是旧文件内容——星云是观察窗，
    不能因为它挂掉影响聊天页；前端继续画旧星云，hud 上标一句「重算失败」。
    """
    data = None
    if os.path.isfile(NEBULA_JSON):
        try:
            with open(NEBULA_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = None
    if data is not None and not force and not _nebula_stale(data):
        return data, None

    err = None
    with _nebula_lock:
        # 等锁期间别的请求可能刚建完，重新判一次
        if not force and os.path.isfile(NEBULA_JSON):
            try:
                with open(NEBULA_JSON, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not _nebula_stale(data):
                    return data, None
            except (OSError, ValueError):
                pass
        try:
            import subprocess
            # 用 venv 的解释器：服务可能被 Homebrew python（无 numpy）起起来，
            # sys.executable 就不可靠了。.venv/bin/python 在就用它。
            venv_py = os.path.join(ROOT, ".venv", "bin", "python")
            py = venv_py if os.path.isfile(venv_py) else sys.executable
            proc = subprocess.run(
                [py, NEBULA_BUILD, "--out", NEBULA_JSON],
                cwd=ROOT, capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "build failed")[-800:]
        except Exception as exc:                  # noqa: BLE001
            err = "%s: %s" % (type(exc).__name__, exc)
    try:
        with open(NEBULA_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        return dict(error="nebula unavailable", detail=str(exc)[:300]), str(exc)
    if err:
        data["build_error"] = err
    return data, None

# 只接受 POST 的路由（/api/settings 例外，它 GET/POST 都有）。
# GET 打上来给 405 而不是 404——curl 不带 -d 默认发 GET，容易踩。
POST_ONLY = frozenset(("/api/chat", "/api/settings/test", "/api/correct",
                       "/api/forget", "/api/shutdown",
                       "/api/speak", "/api/clear_chat", "/api/ui",
                       "/api/avatar", "/api/voice/ref", "/api/diag/unload",
                       # 调教台（第五本账）：GET /api/tune 是列表，
                       # parse/commit/revoke 都是写路径
                       "/api/tune/parse", "/api/tune/commit", "/api/tune/revoke",
                       "/api/persona/card", "/api/persona/card/clear"))


def make_handler(app, httpd=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # 诊断日志只记三类行（审查建议 9：全量轮询日志一天几万行且无
            # 轮转）：页面刷新（GET / 与 /sea）、页面卸载信标。其余请求
            # （4s state 轮询等）静默。
            try:
                p = self.path.split("?")[0]
                keep = ((self.command == "GET" and p in ("/", "/sea"))
                        or p == "/api/diag/unload")
                if not keep:
                    return
                with open(os.path.join(os.path.dirname(app.store_path),
                                       "access.log"), "a", encoding="utf-8") as f:
                    f.write("%s %s\n" % (self.log_date_time_string(),
                                         fmt % args))
            except Exception:
                pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _static(self, name, root=None):
            path = os.path.join(root or STATIC, name)
            if not os.path.isfile(path):
                self._json(dict(error="not found"), 404)
                return
            ctype = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".jpg": "image/jpeg",
                ".png": "image/png"}.get(
                    os.path.splitext(name)[1], "application/octet-stream")
            with open(path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            # 本地应用，静态文件也不缓存——改了前端代码刷新即生效
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = self.path.split("?")[0]
            # /api/persona/card 双方法：GET 读预览、POST 贴卡（都不删数据，
            # 语义是「读当前卡 vs 写新卡」，与 /api/tune 的 GET 列表同形态）
            if route in POST_ONLY and route != "/api/persona/card":
                self._json(dict(error="method not allowed",
                                hint="这个接口用 POST"), 405)
                return
            if route in ("/", "/index.html"):
                self._static("index.html")
            elif route == "/style.css":
                self._static("style.css")
            elif route == "/app.js":
                self._static("app.js")
            elif route == "/avatar.jpg":
                # 小星的头像图（ui_config.avatar_img 开关控制前端是否用）：
                # 用户上传的优先（库旁 avatar.jpg，本地文件不进 git），
                # 没有则用项目自带默认（web/static/avatar.jpg）
                user_av = app.avatar_path()
                self._static("avatar.jpg",
                             root=(os.path.dirname(user_av)
                                   if os.path.isfile(user_av) else None))
            elif route == "/api/state":
                self._json(app.state())
            elif route == "/api/graph":
                self._json(app.display_graph())
            elif route == "/api/nebula":
                # 识海星云：全量经历图。?force=1 强制重算（前端"刷新"按钮用）
                q = parse_qs(urlsplit(self.path).query)
                force = (q.get("force") or ["0"])[0] in ("1", "true", "yes")
                data, err = nebula_data(force=force)
                self._json(data, 500 if err else 200)
            elif route == "/nebula":
                self._static("nebula.html")
            elif route == "/nebula.js":
                self._static("nebula.js")
            elif route == "/nebula.css":
                self._static("nebula.css")
            elif route == "/sea":
                self._static("sea.html")
            elif route == "/sea.js":
                self._static("sea.js")
            elif route == "/sea.css":
                self._static("sea.css")
            elif route == "/vendor/three.min.js":
                self._static("vendor/three.min.js")
            elif route.startswith("/vendor/three152/"):
                # three r152.2 的 ESM + examples/jsm（本地化，不走 CDN）。
                # 只放行白名单子路径，挡掉 ../ 穿越。
                rel = route[len("/vendor/three152/"):]
                if (not rel or ".." in rel or rel.startswith("/")
                        or not re.fullmatch(
                            r"three\.module\.js|LICENSE"
                            r"|addons/(postprocessing|shaders)"
                            r"/[A-Za-z0-9_]+\.js", rel)):
                    self._json(dict(error="not found"), 404)
                    return
                self._static("vendor/three152/" + rel)
            elif route == "/api/settings":
                self._json(app.get_settings())
            elif route == "/api/memories":
                self._json(app.memories())
            elif route == "/api/history":
                # after=obs_id：只回之后的行——前端对账回填用（防刷新丢回复）
                q = parse_qs(urlsplit(self.path).query)
                self._json(app.history_data(after=(q.get("after") or [None])[0]))
            elif route.startswith("/img/"):
                # 用户发过的图片缩略图（项目内 data/images/），文件名白名单
                name = route[len("/img/"):]
                if not re.fullmatch(r"img_\d+\.(jpg|png)", name or ""):
                    self._json(dict(error="bad name"), 400)
                    return
                path = os.path.join(ROOT, "data", "images", name)
                if not os.path.isfile(path):
                    self._json(dict(error="not found"), 404)
                    return
                with open(path, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg" if name.endswith("jpg") else "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route == "/api/camera/poll":
                # 「看」的长轮询：页面常驻一个 poller，小星调 take_a_look 时
                # 这一挂起的 GET 立刻醒来去抓帧（wait 上限 10s，0 = 立返）
                q = parse_qs(urlsplit(self.path).query)
                wait = (q.get("wait") or ["10"])[0]
                self._json(app.camera_poll(wait))
            elif route.startswith("/api/voice/cache/"):
                # 死气泡回听：从内存缓存取最近的聊天语音（不落盘，重启即清）
                self._json(app.get_voice_cache(route.rsplit("/", 1)[-1]))
            elif route == "/api/tune":
                # 调教账本列表（含已收回/到期；每行带 live 实际生效值）。
                # panel_list 只读不写，但仍持锁：directive_rows() 走同一个
                # sqlite 连接，锁外读会看见聊天线程未提交的中间态
                with app.dh.store.lock:
                    self._json(app.tune_list())
            elif route == "/api/persona/card":
                # 人设卡预览（第六本账）：单 KV 读，持锁同 tune_list 的理由
                from dh.growth.persona import Persona
                with app.dh.store.lock:
                    self._json(Persona(app.dh).card.preview())
            elif route == "/api/persona":
                from dh.limbic.persona import Persona
                # snapshot 会经 stage_info() 写 calib（阶段首现/晋升）——
                # 必须持锁，否则 HTTP 线程的写会混进聊天线程的在途事务
                with app.dh.store.lock:
                    self._json(Persona(app.dh).snapshot())
            else:
                # /api/ui 只收 POST（在 POST_ONLY 里，GET 会 405）；前端读
                # 外观配置走 /api/state 的 ui 段，这里不需要 GET 分支
                self._json(dict(error="not found"), 404)

        def do_POST(self):
            route = self.path.split("?")[0]
            n = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                self._json(dict(error="bad json"), 400)
                return
            if route == "/api/chat":
                text = (payload.get("text") or "").strip()
                image = payload.get("image") or None
                if not text and not image:
                    self._json(dict(error="empty"), 400)
                    return
                try:
                    self._json(app.on_chat(text, image=image))
                except Exception as exc:           # noqa: BLE001
                    self._json(dict(error="llm-failed", message=str(exc)[:300],
                                    reply=None), 502)
            elif route == "/api/settings":
                try:
                    self._json(app.set_settings(payload))
                except OSError as exc:
                    self._json(dict(error=str(exc)[:300]), 500)
            elif route == "/api/settings/test":
                self._json(app.test_settings())
            elif route == "/api/correct":
                try:
                    self._json(app.correct(int(payload.get("fact_id") or 0),
                                           entity=payload.get("entity"),
                                           predicate=payload.get("predicate"),
                                           value=payload.get("value")))
                except (ValueError, TypeError):
                    self._json(dict(error="bad fact_id"), 400)
            elif route == "/api/forget":
                try:
                    self._json(app.forget(int(payload.get("fact_id") or 0)))
                except (ValueError, TypeError):
                    self._json(dict(error="bad fact_id"), 400)
            elif route == "/api/shutdown":
                self._json(dict(ok=True))
                def _graceful():
                    if httpd is not None:
                        httpd.shutdown()
                        httpd.server_close()   # 释放端口
                    app.shutdown()
                    os._exit(0)                # 库已并、线程已停，干净退场
                                               # （不退会留僵尸：占着端口、库已关）
                threading.Thread(target=_graceful, daemon=True).start()
            elif route == "/api/speak":
                text = (payload.get("text") or "").strip()
                if not text:
                    self._json(dict(error="empty"), 400)
                    return
                try:
                    self._json(app.speak(text,
                                         float(payload.get("rate") or 1.0),
                                         float(payload.get("pitch") or 1.0),
                                         float(payload.get("energy") or 1.0),
                                         tone=(payload.get("tone") or "neutral")))
                except ValueError:
                    self._json(dict(error="bad params"), 400)
                except Exception as exc:       # noqa: BLE001
                    # 合成失败（个别参考音空生成等）不能炸 HTTP 连接——
                    # 前端语音条对 error 有兜底渲染
                    self._json(dict(error="tts-synth-failed",
                                    message=str(exc)[:200]))
            elif route == "/api/clear_chat":
                # 只清窗口视图；经历/记忆/识海一律不动
                self._json(app.clear_chat())
            elif route == "/api/ui":
                # 小星（或用户）改前端外观：白名单校验+钳制在 set_ui 里
                self._json(app.set_ui(payload))
            elif route == "/api/diag/unload":
                # 页面卸载信标（诊断仪）：刷新/跳转/关窗时前端 pagehide 发来。
                # body 只记时刻与来源页——落访问日志，与 GET / 对时定触发者
                self._json(dict(ok=True))
            elif route == "/api/avatar":
                # 用户换头像：body 是 JSON {"data": "data:image/jpeg;base64,…"}
                # （前端 canvas 统一重编码成 JPEG——校验与落盘在 set_avatar 里）
                self._json(app.set_avatar(payload.get("data") or ""))
            elif route == "/api/camera/frame":
                # 「看」的帧回传：{"id": …, "data": dataURI, "lum": 亮度} 或
                # {"id": …, "err": …}，校验/交接在 camera_frame 里（帧只过内存，
                # 不落盘）
                self._json(app.camera_frame(payload.get("id"),
                                            payload.get("data"),
                                            err=payload.get("err"),
                                            lum=payload.get("lum"),
                                            previous=payload.get("previous")))
            elif route == "/api/tune/parse":
                # 第一段：解析成草案，不落库。草案住进程内存 + TTL，
                # 因为账本记事实、草案不是事实（落库=删不掉的垃圾行）
                self._json(app.tune_parse(payload))
            elif route == "/api/tune/commit":
                # 第二段：草案一次性落地（take 即弹出，天然防双击重复提交）
                self._json(app.tune_commit(payload.get("draft_id")))
            elif route == "/api/tune/revoke":
                # 撤销一条（幂等：已撤回/不存在返回 revoked=false，不抛错）
                self._json(app.tune_revoke(payload.get("id")))
            elif route == "/api/persona/card":
                # 贴卡（覆盖式，整段角色扮演底稿）
                self._json(app.card_set(payload))
            elif route == "/api/persona/card/clear":
                # 撕卡（恢复出厂人格，幂等）
                self._json(app.card_clear())
            elif route == "/api/voice/ref":
                # 用户克隆音色：{data: wav dataURL, transcript} 或 {on:0/1}，
                # 校验/落盘/热切换在 set_voice_ref 里（LLM 无此工具，纯用户动作）
                self._json(app.set_voice_ref(payload))
            else:
                self._json(dict(error="not found"), 404)

    return Handler


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8787
    # 第二个参数：空闲多少秒开始心智游移（默认 120，调试/演示可调小）
    idle = int(sys.argv[2]) if len(sys.argv) > 2 else None
    app = ChatServer(idle_seconds=idle)
    if getattr(app.dh, "memory_v2", None) is not None:
        app.dh.memory_v2.start_async_refiner()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    print("小星聊天页：http://127.0.0.1:%d   （Ctrl+C 退出）" % port)
    print("记忆库：data/xiaoxing.db | API Key 配置：web/api_settings.local.json"
          "（或 .env 的 ALIYUN_APIKEY）")
    print("空闲 %s 秒后自动心智游移" % ("120" if idle is None else idle))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        if getattr(app.dh, "memory_v2", None) is not None:
            app.dh.memory_v2.close()
        app.dh.store.close()      # 优雅关闭：WAL 合并，重启零丢失


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""langgraph 工具循环 agent：声明（web/tools.py）与执行编排的接线层。

架构（用户裁决 2026-11-23）：
  - 状态图只有两个节点：agent（LLM 决策）↔ tools（登记/执行），
    conditional edge 按 tool_calls 与轮数路由，recursion_limit 兜底。
  - 工具 schema 来自 tools.to_openai_tools()（@tool 装饰器单源）；
    工具执行走 tools.run_tool()（统一分发口）——本文件不认识任何
    具体工具，加新工具只改 tools.py，这里零改动。
  - 宿主能力经 ToolContext 注入（related_for/set_ui/look_camera），
    本文件与 ChatServer 解耦：可单独测试、可被未来的独立进程复用。

语音由调用方在工具循环结束后按最新情绪合成。
"""
import operator
import json
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END

from .tools import to_openai_tools, run_tool, ToolContext, parse_queued, DirectReply

MAX_ROUNDS = 3            # agent↔tools 最多往返三次（防循环调用）
RECURSION_LIMIT = 12      # langgraph 层兜底

# 进程级单例槽（ChatServer._agent_app 惰性填充）。模块级而非实例级：
# 工具 schema 与网关能力是进程事实，多个 ChatServer（测试并行）共享一份。
TOOL_AGENT = None


class ToolAgent:
    """一次编译、终身复用；编译或预检失败即永久降级（caller 回纯文本）。"""

    def __init__(self, llm, ctx: ToolContext, probe=False):
        """llm: 有 chat_raw(messages, tools=..., max_tokens=...) 的客户端。
        probe: 构造时打一发 1-token 探针，验证网关真的支持 tools——
        不然第一条「发条语音」会静默变成纯文本。"""
        self.llm = llm
        self.ctx = ctx
        self.tools = to_openai_tools()
        self._build(probe)

    # ------------------------------------------------------------ 图
    def _build(self, probe):
        llm, ctx, tools = self.llm, self.ctx, self.tools

        class VState(TypedDict):
            messages: Annotated[list, operator.add]
            pending: list           # send_voice 登记项（合成挪到循环外）
            tool_calls: list
            rounds: int
            direct: str

        def agent(state):
            resp = llm.chat_raw(state["messages"], tools=tools)
            msg = resp.choices[0].message
            tcs = getattr(msg, "tool_calls", None) or []
            d = {"role": "assistant",
                 "content": (msg.content or "").strip() or None}
            if tcs:
                d["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name,
                                  "arguments": tc.function.arguments}}
                    for tc in tcs]
            return {"messages": [d], "tool_calls": list(tcs),
                    "rounds": state.get("rounds", 0) + 1}

        def tools_node(state):
            pend = list(state.get("pending") or [])
            # 话题取本轮用户的话（联想工具的输入）
            user_text = next((m.get("content") or "" for m in
                              state["messages"] if m.get("role") == "user"),
                             "")
            outs = []
            for tc in state.get("tool_calls") or []:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except ValueError:
                    args = {}
                content = run_tool(tc.function.name, args, ctx,
                                   user_text=user_text)
                if (isinstance(content, DirectReply) and len(state["tool_calls"]) == 1
                        and state["rounds"] == 1):
                    return {"direct": str(content), "tool_calls": None}
                if tc.function.name == "send_voice":
                    q = parse_queued(content)
                    if q:
                        q.pop("queued")
                        pend.append(q)
                    outs.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": "语音条已排入发送队列，这条消息之后发出"})
                else:
                    outs.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": content})
            return {"messages": outs, "pending": pend, "tool_calls": None}

        def route(state):
            if state.get("tool_calls") and state.get("rounds", 0) < MAX_ROUNDS:
                return "tools"
            return END

        g = StateGraph(VState)
        g.add_node("agent", agent)
        g.add_node("tools", tools_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route)
        g.add_conditional_edges("tools", lambda s: END if s.get("direct") else "agent")
        self._app = g.compile()
        if probe:
            llm.chat_raw([{"role": "user", "content": "ok"}],
                         tools=self.tools, max_tokens=8)

    # ------------------------------------------------------------ 执行
    def run(self, messages):
        """跑完整循环。返回 (最终文本, 待合成语音列表)。
        循环异常 -> (纯文本兜底, [])——caller 无需区分降级形态。"""
        state = {"messages": messages, "pending": [],
                 "tool_calls": None, "rounds": 0}
        try:
            out = self._app.invoke(state, config={"recursion_limit": RECURSION_LIMIT})
        except Exception:
            return ((self.llm.chat(messages[0]["content"],
                                   messages[-1]["content"]) or "").strip()), []
        if out.get("direct"):
            return out["direct"], []
        final = ""
        for m in reversed(out.get("messages", [])):
            if m.get("role") == "assistant" and m.get("content"):
                final = m["content"]
                break
        return final, list(out.get("pending") or [])

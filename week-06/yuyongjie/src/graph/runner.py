# -*- coding: utf-8 -*-
"""runner — 图引擎的两个入口。

1. `GraphLoop`：和 W4 的 `AgentLoop` **同签名**（client / messages / schemas /
   executor / config / on_event），目的是让 `loop_test.py` 的 15 个用例
   一行不改就能跑在图上。
2. `GraphAgent`：继承 `Agent`，只把 `run_result` 换成跑图，对外接口不变。
"""
import time

from agent import Agent
from graph.builder import build_graph
from graph.nodes import GraphContext
from graph.state import initial_state
from loop import LoopResult


class GraphLoop:
    """图引擎的底层入口，签名对齐 AgentLoop。"""

    engine = "graph"

    def __init__(self, client, messages, tool_schemas, tool_executor,
                 config=None, on_event=None):
        from loop import LoopConfig

        self.client = client
        self.messages = messages
        self.tool_schemas = tool_schemas or []
        self.tool_executor = tool_executor
        self.config = config or LoopConfig()
        self.on_event = on_event
        self.schemas = {
            item["function"]["name"]: item["function"].get("parameters") or {}
            for item in self.tool_schemas
        }
        self._ctx = GraphContext(
            client=self.client, config=self.config, schemas=self.schemas,
            execute=self.tool_executor, emit=on_event)
        self._ctx.tool_schemas = self.tool_schemas
        self._app = build_graph(self._ctx)

    def describe(self):
        from graph.builder import describe
        return describe()

    def run(self, user_input):
        state = initial_state(self.messages, user_input)
        final = self._app.invoke(state, config={"recursion_limit": 100})
        self.messages[:] = list(final.get("messages") or self.messages)

        result = LoopResult(
            answer=final.get("answer") or "",
            stop_reason=final.get("stop_reason") or "max_steps",
            steps=list(final.get("step_log") or []),
            usage=dict(final.get("usage") or {}),
            elapsed=time.perf_counter() - final.get("started_at", time.perf_counter()),
            error=final.get("error") or "",
        )
        if self.on_event:
            self.on_event("finish", {"result": result})
        return result


class GraphAgent(Agent):
    """图引擎版的 Agent：接口与 Agent 完全一致。"""

    engine = "graph"

    def __init__(self, *args, **kwargs):
        super(GraphAgent, self).__init__(*args, **kwargs)
        self._loop = None

    def _ensure_loop(self):
        if self._loop is None:
            self._loop = GraphLoop(
                client=self.client, messages=self.messages,
                tool_schemas=self._schemas(), tool_executor=self._execute,
                config=self.config, on_event=self._on_event)
        return self._loop

    def describe(self):
        return self._ensure_loop().describe()

    def run_result(self, user_input):
        result = self._ensure_loop().run(user_input)
        self.last_result = result
        return result


def make_agent(client, engine="graph", **kwargs):
    """工厂：按名字选引擎。legacy 就是原来的手写循环。"""
    if engine == "graph":
        return GraphAgent(client, **kwargs)
    return Agent(client, **kwargs)

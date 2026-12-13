# -*- coding: utf-8 -*-
"""agent.py — 适配层：把「client + 工具 + 人设」组装成一个可运行的 agent。

真正的循环逻辑在 `loop.py`（输入校验 / 参数校验 / 四维预算 / 终止原因），
这里只负责三件事：

1. 拼 system prompt（BASE_SYSTEM + Skill 目录）；
2. 解析工具白名单（按 profile 裁剪）与 MCP 路由；
3. 把循环事件翻译成终端输出和 `trace`。

保留 `Agent(...).run()` 的旧接口，所以 checklist / tool_demo / feishu_demo 不用改。
"""
import json
import sys

import llm
import skills
import tools
from loop import AgentLoop, LoopConfig, STOP_REASONS
from prompts import BASE_SYSTEM


def build_system_prompt():
    parts = [BASE_SYSTEM]
    catalog = skills.catalog()
    if catalog:
        parts.append(catalog)
    return "\n\n".join(parts)


class Agent:
    def __init__(self, client, max_steps=8, verbose=True, stream=True, live=False,
                 tool_output_limit=4000, profile=None, config=None):
        self.client = client
        self.verbose = verbose
        self.live = live
        self.profile = profile
        self.messages = [{"role": "system", "content": build_system_prompt()}]
        # MCP 路由：本地工具名 -> 原始工具名
        self._mcp_routes = {}
        self._mcp_schemas = []
        self._mcp_client = None
        self.trace = []              # [(kind, text)]，demo.py 靠它统计调用次数
        self.last_result = None      # LoopResult，想看步数/token/终止原因时用
        self.config = config or LoopConfig(
            max_steps=max_steps, tool_output_limit=tool_output_limit)

    # ------------------------------------------------------------ 工具

    def attach_mcp(self, client, allow=None, prefix="mcp_"):
        """把 MCP server 的工具挂进 agent。allow 为白名单（None 表示全挂）。"""
        added = 0
        self._mcp_client = client
        for spec in client.list_tools():
            if allow is not None and spec["name"] not in allow:
                continue
            local = (prefix + spec["name"])[:64]
            self._mcp_routes[local] = spec["name"]
            self._mcp_schemas.append({
                "type": "function",
                "function": {
                    "name": local,
                    "description": "[MCP:{0}] {1}".format(
                        client.name, spec.get("description") or spec["name"])[:1024],
                    "parameters": spec.get("inputSchema") or {"type": "object", "properties": {}},
                },
            })
            added += 1
        if self.verbose:
            self._log("mcp", "挂载 {0} 个 MCP 工具：{1}".format(
                added, ", ".join(self._mcp_routes)))
        return added

    def _schemas(self):
        return tools.schemas(self.profile) + self._mcp_schemas

    def _execute(self, name, arguments):
        if name in self._mcp_routes:
            original = self._mcp_routes[name]
            try:
                return self._mcp_client.call_tool(original, arguments or {})
            except Exception as exc:
                return "MCP 调用失败：{0}".format(exc)
        return tools.call(name, arguments)

    # ------------------------------------------------------------ 运行

    def run_result(self, user_input):
        """跑一轮完整循环，返回 LoopResult（含终止原因、步数、token）。"""
        loop = AgentLoop(
            client=self.client,
            messages=self.messages,
            tool_schemas=self._schemas(),
            tool_executor=self._execute,
            config=self.config,
            on_event=self._on_event,
        )
        result = loop.run(user_input)
        self.last_result = result
        return result

    def run(self, user_input):
        """旧接口：成功返回答案，失败返回一句说明（不抛异常）。"""
        result = self.run_result(user_input)
        if result.ok:
            return result.answer
        return "（{0}：{1}）".format(result.reason_text, result.error or "未完成")

    # ------------------------------------------------------------ 事件 → 输出

    def _on_event(self, kind, payload):
        if kind == "model_start":
            step = payload.get("step")
            self._log("step", "第 {0} 步：请求模型".format(step))
        elif kind == "tool_call":
            name = payload.get("name", "")
            arguments = payload.get("arguments") or {}
            text = "{0}({1})".format(name, json.dumps(arguments, ensure_ascii=False))
            self.trace.append(("call", text))
            self._log("call", text)
        elif kind == "tool_result":
            text = payload.get("result") or ""
            self.trace.append(("result", text))
            self._log("result", text)
        elif kind == "invalid_args":
            self._log("warn", "参数校验未通过：{0}".format(
                "；".join(payload.get("errors") or [])))
        elif kind == "warn":
            self._log("warn", payload.get("message", ""))
        elif kind == "final":
            self.trace.append(("final", payload.get("content") or ""))
        elif kind == "finish":
            result = payload.get("result")
            if result is None:
                return
            if not result.ok:
                self._log("warn", "循环终止：{0}（{1}）".format(
                    result.reason_text, result.error))
            self.trace.append(("stats", result.summary()))
            self._log("stats", result.summary())

    def _log(self, kind, text):
        if not self.verbose:
            return
        color = {"step": "\033[90m", "call": "\033[33m", "result": "\033[32m",
                 "mcp": "\033[35m", "warn": "\033[31m", "stats": "\033[36m"}.get(kind, "")
        label = {"step": "步骤", "call": "调用工具", "result": "工具结果",
                 "mcp": "MCP", "warn": "警告", "stats": "统计"}.get(kind, kind)
        body = text if len(text) <= 180 else text[:180] + " …"
        print("{0}[{1}] {2}\033[0m".format(color, label, body))

    def closed(self):
        self.client.close()


def demo_agent(client, mcp=True):
    """不接 MCP 也能跑：mcp=False 时只有本地工具 + Skill。"""
    from paths import PROJECT_ROOT
    agent = Agent(client)
    if mcp:
        from mcp_client import filesystem_server
        mcp_client = filesystem_server(PROJECT_ROOT)
        mcp_client.start()
        agent.attach_mcp(mcp_client, allow={
            "list_allowed_directories", "list_directory", "read_text_file",
            "get_file_info", "search_files", "directory_tree",
        })
    return agent

# -*- coding: utf-8 -*-
"""loop_demo.py — 用假模型演示「循环什么时候停」。

三个场景全部离线，结果确定，适合截图：

    1. 正常完成         —— 调一次工具再回答
    2. 死循环           —— 模型反复用同样参数调同一个工具
    3. 预算收紧         —— max_steps=2，看它优雅停下而不是无限跑

    .\\.venv\\Scripts\\python.exe cli\\loop_demo.py
"""
import json
import sys

import _bootstrap          # noqa: F401 — 把 src/ 加入 sys.path
import console_io
from loop import AgentLoop, LoopConfig

SCHEMAS = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "算数",
        "parameters": {"type": "object",
                       "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]},
    },
}]


def say(text, tokens=40):
    return {"content": text, "tool_calls": [], "finish_reason": "stop",
            "usage": {"total_tokens": tokens}}


def call(expression, tokens=40):
    return {"content": "", "finish_reason": "tool_calls",
            "tool_calls": [{"id": "c1", "name": "calculator",
                            "arguments": {"expression": expression},
                            "arguments_raw": json.dumps({"expression": expression},
                                                        ensure_ascii=False)}],
            "usage": {"total_tokens": tokens}}


class FakeClient:
    model = "fake"

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def chat(self, messages, tools=None, stream=False, **kwargs):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return item


def render(kind, payload):
    if kind == "model_start":
        print("    · 第 {0} 步：请求模型".format(payload.get("step")))
    elif kind == "tool_call":
        print("      → 调用 {0}({1})".format(
            payload.get("name"), json.dumps(payload.get("arguments"), ensure_ascii=False)))
    elif kind == "tool_result":
        print("      ← {0}".format(str(payload.get("result"))[:60]))
    elif kind == "warn":
        print("      ! {0}".format(payload.get("message")))
    elif kind == "finish":
        result = payload.get("result")
        print("    ⇒ {0}".format(result.summary()))
        if result.error:
            print("       原因：{0}".format(result.error))


def run(title, script, user_input, **config):
    print()
    print("─" * 72)
    print("  " + title)
    print("─" * 72)
    print("  用户：{0}".format(user_input))
    print("  预算：max_steps={0} max_tool_calls={1} max_repeat={2}".format(
        config.get("max_steps", 8), config.get("max_tool_calls", 12),
        config.get("max_repeat", 2)))

    messages = [{"role": "system", "content": "演示"}]
    loop = AgentLoop(FakeClient(script), messages, SCHEMAS,
                     lambda name, args: _execute(args),
                     config=LoopConfig(**config), on_event=render)
    return loop.run(user_input)


def _execute(arguments):
    """用真实的 calculator 工具，避免演示值假。"""
    try:
        from tools import call as call_tool
        return call_tool("calculator", arguments)
    except Exception as exc:
        return "计算失败：{0}".format(exc)


def main():
    console_io.setup()
    print()
    print("═" * 72)
    print("  Agent Loop 行为演示（假模型，可重复）")
    print("═" * 72)

    run("场景 1：正常完成（调一次工具后回答）",
        [call("1+1"), say("计算结果是 2")],
        "帮我算 1+1")

    run("场景 2：死循环（反复用同样参数调用）",
        [call("1+1")],
        "帮我算 1+1",
        max_repeat=2)

    run("场景 3：预算收紧（max_steps=2，仍想继续调工具）",
        [call("1+1"), call("2+2"), call("3+3")],
        "继续算",
        max_steps=2, max_repeat=99)

    run("场景 4：参数非法（模型传了数字，应是字符串）",
        [call(123), say("抱歉，我改成字符串：2")],
        "帮我算 1+1")

    print()
    print("═" * 72)
    print("  四个场景全部离线运行，不消耗 token")
    print("═" * 72)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

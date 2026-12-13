# -*- coding: utf-8 -*-
"""loop_test.py — Agent Loop 的离线测试（12 个用例，不调真实模型）。

用假 client 按剧本返回，专测「异常路径」：空输入、非法参数、死循环、
预算超限、空输出……这些用真模型很难稳定复现，但正是这道题的核心。

    .\\.venv\\Scripts\\python.exe cli\\loop_test.py
"""
import json
import os
import sys
import argparse

import _bootstrap          # noqa: F401 — 把 src/ 加入 sys.path
import console_io
from loop import AgentLoop, LoopConfig

# 由 main() 根据 --engine 设置：legacy = 手写循环，graph = LangGraph
ENGINE = "legacy"

# ------------------------------------------------------------------ 假模型


def say(text, tokens=10):
    return {"content": text, "tool_calls": [], "finish_reason": "stop",
            "usage": {"prompt_tokens": tokens // 2, "completion_tokens": tokens // 2,
                      "total_tokens": tokens}}


def call(name, arguments, tokens=10, call_id="call_1"):
    return {"content": "", "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": call_id, "name": name, "arguments": arguments,
                "arguments_raw": json.dumps(arguments, ensure_ascii=False),
            }],
            "usage": {"prompt_tokens": tokens // 2, "completion_tokens": tokens // 2,
                      "total_tokens": tokens}}


class FakeClient:
    """按剧本返回，剧本用完之后重复最后一条。"""

    model = "fake-model"

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def chat(self, messages, tools=None, stream=False, **kwargs):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


TOOL_SCHEMAS = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "算数",
        "parameters": {"type": "object",
                       "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]},
    },
}, {
    "type": "function",
    "function": {
        "name": "finish_task",
        "description": "标记完成",
        "parameters": {"type": "object",
                       "properties": {"task_id": {"type": "string"}},
                       "required": ["task_id"]},
    },
}]


def run_loop(script, user_input="算一下 1+1", executor=None, **config):
    client = FakeClient(script)
    executed = []

    def default_executor(name, arguments):
        executed.append((name, arguments))
        return "{0} → ok".format(name)

    messages = [{"role": "system", "content": "测试"}]
    loop_class = __import__("graph.runner", fromlist=["GraphLoop"]).GraphLoop \
        if ENGINE == "graph" else AgentLoop
    loop = loop_class(client, messages, TOOL_SCHEMAS,
                      executor or default_executor,
                      config=LoopConfig(**config))
    result = loop.run(user_input)
    return result, executed, client


# ------------------------------------------------------------------ 用例

CASES = []


def case(title):
    def decorator(fn):
        CASES.append((title, fn))
        return fn
    return decorator


@case("空输入被拒绝，且不调用模型")
def _():
    result, _, client = run_loop([say("不该被调用")], user_input="   ")
    assert result.stop_reason == "invalid_input", result.stop_reason
    assert client.calls == 0, "空输入不该请求模型"


@case("非字符串输入被拒绝")
def _():
    result, _, client = run_loop([say("x")], user_input=None)
    assert result.stop_reason == "invalid_input"
    assert client.calls == 0


@case("超长输入被拒绝")
def _():
    result, _, _ = run_loop([say("x")], user_input="啊" * 5000)
    assert result.stop_reason == "invalid_input"
    assert "超过上限" in result.error


@case("正常单轮：直接回答")
def _():
    result, executed, client = run_loop([say("答案")])
    assert result.ok and result.answer == "答案"
    assert any("final" in step.kind or step.kind == "model" for step in result.steps)
    assert not executed


@case("正常多轮：先调工具再回答")
def _():
    result, executed, client = run_loop([
        call("calculator", {"expression": "1+1"}),
        say("结果是 2"),
    ])
    assert result.ok and result.answer == "结果是 2"
    assert executed == [("calculator", {"expression": "1+1"})]
    assert client.calls == 2


@case("参数缺必填：拦下并回灌，模型改对")
def _():
    result, executed, client = run_loop([
        call("calculator", {}),                                  # 缺 expression
        call("calculator", {"expression": "2+2"}),
        say("4"),
    ])
    assert result.ok, result.stop_reason
    assert executed == [("calculator", {"expression": "2+2"})], "非法调用不该执行"


@case("参数类型错：提示应为 string")
def _():
    result, executed, client = run_loop([
        call("calculator", {"expression": 123}),                 # 应为字符串
        call("calculator", {"expression": "3+3"}),
        say("6"),
    ])
    assert result.ok, result.stop_reason
    assert executed and executed[0][1] == {"expression": "3+3"}


@case("参数一直非法：超过重试预算后终止")
def _():
    result, executed, client = run_loop([
        call("calculator", {"expression": 1}),
    ], max_retries_on_invalid=2)
    assert result.stop_reason == "invalid_tool_args", result.stop_reason
    assert not executed, "非法参数一次都不该执行"
    assert client.calls == 3, "原始 1 次 + 重试 2 次"


@case("工具名不存在：拦下")
def _():
    result, executed, _ = run_loop([
        call("rm_rf", {"path": "/"}),
        say("好的"),
    ], max_retries_on_invalid=1)
    assert result.ok or result.stop_reason == "invalid_tool_args"
    assert not executed


@case("重复调用同工具同参数：检测到死循环")
def _():
    result, _, client = run_loop([
        call("calculator", {"expression": "1+1"}),
    ], max_repeat=2)
    assert result.stop_reason == "loop_detected", result.stop_reason
    assert client.calls <= 4


@case("轮数用尽：max_steps 终止")
def _():
    script = [call("calculator", {"expression": "1+{0}".format(i)}) for i in range(10)]
    result, _, client = run_loop(script, max_steps=3, max_repeat=99)
    assert result.stop_reason == "max_steps", result.stop_reason
    assert client.calls == 3


@case("token 预算超限：budget_exceeded")
def _():
    script = [call("calculator", {"expression": "1+{0}".format(i)}, tokens=5000)
              for i in range(10)]
    result, _, _ = run_loop(script, max_steps=10, max_tokens=8000, max_repeat=99)
    assert result.stop_reason == "budget_exceeded", result.stop_reason
    assert "token" in result.error


@case("空输出：重试后仍为空则 invalid_output")
def _():
    result, _, client = run_loop([say("")], max_retries_on_invalid=2)
    assert result.stop_reason == "invalid_output", result.stop_reason
    assert client.calls == 3, "原始 1 次 + 重试 2 次"


@case("单轮工具调用过多：拦住不执行")
def _():
    many = {"content": "", "finish_reason": "tool_calls",
            "tool_calls": [{"id": "c{0}".format(i), "name": "calculator",
                            "arguments": {"expression": "1+{0}".format(i)},
                            "arguments_raw": "{}"} for i in range(6)],
            "usage": {"total_tokens": 10}}
    result, executed, _ = run_loop([many], max_calls_per_turn=4)
    assert result.stop_reason == "budget_exceeded", result.stop_reason
    assert not executed, "超量的一轮不该执行任何工具"
    assert "单轮" in result.error


@case("工具抛异常：被兜住，循环继续")
def _():
    def boom(name, arguments):
        raise RuntimeError("磁盘满了")

    result, _, _ = run_loop([
        call("calculator", {"expression": "1+1"}),
        say("工具坏了，我改用口算：2"),
    ], executor=boom)
    assert result.ok, result.stop_reason
    assert "2" in result.answer


# ------------------------------------------------------------------ 执行

def main():
    global ENGINE

    parser = argparse.ArgumentParser(description="Agent Loop 离线测试")
    parser.add_argument("--engine", choices=("legacy", "graph"), default="legacy",
                        help="legacy = 手写循环；graph = LangGraph 图引擎")
    args = parser.parse_args()
    ENGINE = args.engine

    console_io.setup()

    if ENGINE == "graph":
        import engine as engine_mod
        engine_mod.ensure_graph_runtime()

    print()
    print("═" * 74)
    print("  Agent Loop 离线测试　共 {0} 个用例（不调用真实模型）".format(len(CASES)))
    print("  引擎：{0}".format("LangGraph 图引擎" if ENGINE == "graph" else "手写循环 legacy"))
    print("═" * 74)

    passed = failed = 0
    failures = []
    for index, (title, fn) in enumerate(CASES, start=1):
        try:
            fn()
            passed += 1
            print("  [{0:2}/{1}] ✓ {2}".format(index, len(CASES), title))
        except AssertionError as exc:
            failed += 1
            failures.append((title, exc))
            print("  [{0:2}/{1}] ✗ {2}".format(index, len(CASES), title))
        except Exception as exc:                      # 意外异常也算失败
            failed += 1
            failures.append((title, "{0}: {1}".format(type(exc).__name__, exc)))
            print("  [{0:2}/{1}] ✗ {2}".format(index, len(CASES), title))

    print("─" * 74)
    print("  通过 {0} · 失败 {1}".format(passed, failed))
    if failures:
        print()
        print("  失败详情：")
        for title, exc in failures:
            print("    [{0}] {1}".format(title, exc))
    print()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

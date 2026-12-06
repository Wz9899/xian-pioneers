# -*- coding: utf-8 -*-
"""loop.py — 手写的 Agent Loop。

一个循环要回答三个问题：**怎么走、什么时候停、停下来算什么结果**。

    while 还没停:
        调模型 → 要不要用工具
        → 要用：先校验参数，再执行，把结果塞回去
        → 不用：校验输出，返回

本文件把「停下来」拆成 8 个明确的终止原因（`STOP_REASONS`），
并且用**四个维度**控制预算：轮数、工具调用次数、总时长、累计 token。

与 `agent.py` 的关系：agent 是「配好工具和人设的适配层」，真正的循环在这里。
"""
import json
import time
from dataclasses import dataclass, field

import llm
import validator

STOP_REASONS = {
    "completed": "正常完成",
    "invalid_input": "输入不合法",
    "invalid_output": "输出不合法",
    "invalid_tool_args": "工具参数连续非法",
    "loop_detected": "检测到重复调用",
    "budget_exceeded": "预算超限",
    "max_steps": "轮数用尽",
    "model_error": "模型调用失败",
}


@dataclass
class LoopConfig:
    """四维预算 + 校验策略。全部可调，方便演示「把预算调小就优雅停下」。"""
    max_steps: int = 8             # 最多几轮「模型 → 工具」
    max_tool_calls: int = 12       # 累计最多执行几次工具
    max_calls_per_turn: int = 4    # 单轮最多执行几个工具（防一次响应爆量）
    max_seconds: float = 180.0     # 总时长上限
    max_tokens: int = 20000        # 累计 token 上限
    max_retries_on_invalid: int = 2   # 参数/输出非法时允许模型重试几次
    max_repeat: int = 2            # 同一工具同一参数最多重复几次
    max_input_chars: int = 4000    # 输入长度上限
    max_output_chars: int = 8000   # 输出长度上限
    tool_output_limit: int = 4000  # 单个工具结果截断长度


@dataclass
class Step:
    index: int
    kind: str                      # model / tool
    name: str = ""
    ok: bool = True
    detail: str = ""
    tokens: int = 0
    elapsed: float = 0.0


@dataclass
class LoopResult:
    answer: str = ""
    stop_reason: str = "max_steps"
    steps: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    elapsed: float = 0.0
    error: str = ""

    @property
    def ok(self):
        return self.stop_reason == "completed"

    @property
    def reason_text(self):
        return STOP_REASONS.get(self.stop_reason, self.stop_reason)

    def summary(self):
        return "{0} · {1} 步 · {2} token · {3:.1f}s".format(
            self.reason_text, len(self.steps),
            self.usage.get("total_tokens", 0), self.elapsed)


class AgentLoop:
    def __init__(self, client, messages, tool_schemas, tool_executor,
                 config=None, on_event=None):
        """
        :param messages: 消息列表（外部持有，循环会往里追加）
        :param tool_schemas: OpenAI 格式的工具定义
        :param tool_executor: callable(name, arguments) -> str
        :param on_event: callable(kind, payload)，用于打印进度
        """
        self.client = client
        self.messages = messages
        self.tool_schemas = tool_schemas or []
        self.tool_executor = tool_executor
        self.config = config or LoopConfig()
        self.on_event = on_event
        self._schemas = {
            item["function"]["name"]: item["function"].get("parameters") or {}
            for item in self.tool_schemas
        }

    # ------------------------------------------------------------ 事件

    def _emit(self, kind, **payload):
        if self.on_event:
            self.on_event(kind, payload)

    # ------------------------------------------------------------ 主循环

    def run(self, user_input):
        cfg = self.config
        started = time.perf_counter()
        steps = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        tool_calls = 0
        repeats = {}
        invalid_streak = 0
        empty_streak = 0

        # ---- 闸门 1：输入
        text = (user_input or "").strip() if isinstance(user_input, str) else ""
        if not text:
            return self._finish("", "invalid_input", steps, usage, started,
                                error="输入为空")
        if len(text) > cfg.max_input_chars:
            return self._finish("", "invalid_input", steps, usage, started,
                                error="输入长度 {0} 超过上限 {1}".format(
                                    len(text), cfg.max_input_chars))

        self.messages.append({"role": "user", "content": text})

        for index in range(1, cfg.max_steps + 1):
            # ---- 闸门 2：预算
            if time.perf_counter() - started > cfg.max_seconds:
                return self._finish("", "budget_exceeded", steps, usage, started,
                                    error="总时长超过 {0:.0f}s".format(cfg.max_seconds))
            if usage["total_tokens"] > cfg.max_tokens:
                return self._finish("", "budget_exceeded", steps, usage, started,
                                    error="token 用量超过 {0}".format(cfg.max_tokens))
            if tool_calls >= cfg.max_tool_calls:
                return self._finish("", "budget_exceeded", steps, usage, started,
                                    error="工具调用次数超过 {0}".format(cfg.max_tool_calls))

            # ---- 调模型
            self._emit("model_start", step=index)
            model_started = time.perf_counter()
            try:
                response = self.client.chat(self.messages, tools=self.tool_schemas)
            except llm.LLMError as exc:
                steps.append(Step(index, "model", ok=False, detail="调用失败",
                                  elapsed=time.perf_counter() - model_started))
                return self._finish("", "model_error", steps, usage, started, error=str(exc))

            step_usage = response.get("usage") or {}
            for key in usage:
                usage[key] += step_usage.get(key) or 0
            model_elapsed = time.perf_counter() - model_started
            steps.append(Step(index, "model", ok=True,
                              detail=(response.get("content") or "")[:60],
                              tokens=step_usage.get("total_tokens") or 0,
                              elapsed=model_elapsed))
            self._emit("model_done", step=index, response=response,
                       tokens=step_usage.get("total_tokens") or 0,
                       elapsed=model_elapsed)

            if response.get("finish_reason") == "length":
                self._emit("warn", message="输出被 max_tokens 截断")

            # ---- 闸门 3：没有工具调用 → 校验输出
            if not response.get("tool_calls"):
                content = (response.get("content") or "").strip()
                if not content:
                    if empty_streak < cfg.max_retries_on_invalid:
                        empty_streak += 1
                        self._emit("warn", message="模型返回空回答，要求重答（第 {0} 次）".format(
                            empty_streak))
                        self.messages.append({"role": "assistant", "content": ""})
                        self.messages.append({
                            "role": "user",
                            "content": "上一轮回答为空。请直接给出最终答案，不要调用工具。"})
                        continue
                    return self._finish("", "invalid_output", steps, usage, started,
                                        error="模型连续返回空回答")
                if len(content) > cfg.max_output_chars:
                    return self._finish(content[:cfg.max_output_chars], "invalid_output",
                                        steps, usage, started,
                                        error="输出长度 {0} 超过上限 {1}".format(
                                            len(content), cfg.max_output_chars))
                self._emit("final", content=content)
                return self._finish(content, "completed", steps, usage, started)

            # ---- 闸门 4：工具参数
            calls = response["tool_calls"]
            # 单轮爆量：一次响应给太多工具调用，先拦住再执行，避免副作用做一半
            if len(calls) > cfg.max_calls_per_turn:
                return self._finish(
                    "", "budget_exceeded", steps, usage, started,
                    error="单轮请求 {0} 个工具调用，超过上限 {1}".format(
                        len(calls), cfg.max_calls_per_turn))
            assistant = {
                "role": "assistant",
                "content": response.get("content") or "",
                "tool_calls": [],
            }
            for offset, call in enumerate(calls):
                call_id = call.get("id") or "call_{0}_{1}".format(index, offset)
                assistant["tool_calls"].append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": call.get("name") or "",
                        "arguments": call.get("arguments_raw")
                        or json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                    },
                })
            self.messages.append(assistant)

            for position, call in enumerate(calls):
                call_id = assistant["tool_calls"][position]["id"]
                name = call.get("name") or ""
                arguments = call.get("arguments") or {}

                # 4.1 工具名必须在白名单里
                if name not in self._schemas:
                    invalid_streak += 1
                    self._append_tool_error(
                        call_id, name,
                        "不存在名为 {0} 的工具。可用：{1}".format(
                            name, ", ".join(sorted(self._schemas))),
                        arguments)
                    if invalid_streak > cfg.max_retries_on_invalid:
                        return self._finish("", "invalid_tool_args", steps, usage, started,
                                            error="模型连续调用不存在的工具")
                    continue

                # 4.2 参数 schema 校验
                errors = validator.validate(arguments, self._schemas[name])
                if errors:
                    invalid_streak += 1
                    self._emit("invalid_args", name=name, errors=errors)
                    self._append_tool_error(
                        call_id, name,
                        "参数校验失败，未执行：\n" + "\n".join("- " + e for e in errors),
                        arguments)
                    if invalid_streak > cfg.max_retries_on_invalid:
                        return self._finish("", "invalid_tool_args", steps, usage, started,
                                            error="工具参数连续 {0} 次非法".format(invalid_streak))
                    continue
                invalid_streak = 0

                # 4.3 循环检测
                signature = name + "|" + json.dumps(arguments, ensure_ascii=False, sort_keys=True)
                repeats[signature] = repeats.get(signature, 0) + 1
                if repeats[signature] > cfg.max_repeat:
                    return self._finish("", "loop_detected", steps, usage, started,
                                        error="重复调用 {0} 超过 {1} 次".format(
                                            name, cfg.max_repeat))

                # 4.4 执行
                tool_started = time.perf_counter()
                try:
                    result = self.tool_executor(name, arguments)
                except Exception as exc:          # 工具自身炸了也要兜住
                    result = "错误：{0}: {1}".format(type(exc).__name__, exc)
                if not isinstance(result, str):
                    result = str(result)
                tool_calls += 1
                truncated = result[: cfg.tool_output_limit]
                steps.append(Step(index, "tool", name=name, ok=not truncated.startswith("错误"),
                                  detail=truncated[:60],
                                  elapsed=time.perf_counter() - tool_started))
                self._emit("tool_call", step=index, name=name, arguments=arguments)
                self._emit("tool_result", step=index, name=name, result=truncated)
                self.messages.append({"role": "tool", "tool_call_id": call_id,
                                      "content": truncated})

        return self._finish("", "max_steps", steps, usage, started,
                            error="用完 {0} 轮仍未给出最终答案".format(cfg.max_steps))

    # ------------------------------------------------------------ 辅助

    def _append_tool_error(self, call_id, name, message, arguments=None):
        """把结构化错误塞回对话，让模型自己改。"""
        self._emit("tool_call", step=None, name=name, arguments=arguments or {})
        self._emit("tool_result", step=None, name=name, result="[校验未通过] " + message)
        self.messages.append({"role": "tool", "tool_call_id": call_id,
                              "content": "[校验未通过] " + message})

    def _finish(self, answer, reason, steps, usage, started, error=""):
        result = LoopResult(
            answer=answer, stop_reason=reason, steps=steps, usage=usage,
            elapsed=time.perf_counter() - started, error=error)
        self._emit("finish", result=result)
        return result

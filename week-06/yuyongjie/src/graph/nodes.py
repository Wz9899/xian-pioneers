# -*- coding: utf-8 -*-
"""nodes — 图的节点实现。

每个节点都是纯函数：`state -> 部分更新`。节点之间不共享可变对象，
只通过 state 传递，这一点和 W4 的 while 循环（共享局部变量）完全不同，
也是重构最容易出错的地方——**所有计数必须写回 state**。
"""
import json
import time

import llm
import validator
from loop import Step


class GraphContext:
    """节点需要的外部依赖（模型、工具、配置、事件）。"""

    def __init__(self, client, config, schemas, execute, emit):
        self.client = client
        self.config = config
        self.schemas = schemas              # {name: parameters_schema}
        self.tool_schemas = None            # OpenAI 格式，由 runner 填
        self.execute = execute
        self.emit = emit                    # emit(kind, **payload)

    def emit_only(self, kind, **payload):
        if self.emit:
            self.emit(kind, payload)


def _log(state, step):
    return list(state.get("step_log") or []) + [step]


# ---------------------------------------------------------------- 闸门 1：输入

def make_validate_input(ctx):
    def validate_input(state):
        cfg = ctx.config
        text = (state.get("raw_input") or "").strip()
        if not text:
            return {"stop_reason": "invalid_input", "error": "输入为空"}
        if len(text) > cfg.max_input_chars:
            return {"stop_reason": "invalid_input",
                    "error": "输入长度 {0} 超过上限 {1}".format(len(text), cfg.max_input_chars)}
        return {"messages": list(state.get("messages") or []) + [
            {"role": "user", "content": text}]}
    return validate_input


# ---------------------------------------------------------------- 调模型

def make_agent_node(ctx):
    def agent_node(state):
        cfg = ctx.config

        # 闸门 2：预算。放在调模型之前，避免白发一次请求。
        if state.get("steps", 0) >= cfg.max_steps:
            return {"stop_reason": "max_steps",
                    "error": "用完 {0} 轮仍未给出最终答案".format(cfg.max_steps)}
        if time.perf_counter() - state.get("started_at", 0) > cfg.max_seconds:
            return {"stop_reason": "budget_exceeded",
                    "error": "总时长超过 {0:.0f}s".format(cfg.max_seconds)}
        if state.get("tokens", 0) > cfg.max_tokens:
            return {"stop_reason": "budget_exceeded",
                    "error": "token 用量超过 {0}".format(cfg.max_tokens)}
        if state.get("tool_calls", 0) >= cfg.max_tool_calls:
            return {"stop_reason": "budget_exceeded",
                    "error": "工具调用次数超过 {0}".format(cfg.max_tool_calls)}

        step = state.get("steps", 0) + 1
        ctx.emit_only("model_start", step=step)
        started = time.perf_counter()
        try:
            response = ctx.client.chat(state["messages"], tools=ctx.tool_schemas)
        except llm.LLMError as exc:
            return {
                "steps": step,
                "step_log": _log(state, Step(step, "model", ok=False, detail="调用失败",
                                             elapsed=time.perf_counter() - started)),
                "stop_reason": "model_error",
                "error": str(exc),
            }

        elapsed = time.perf_counter() - started
        usage = dict(state.get("usage") or {})
        delta = response.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[key] = usage.get(key, 0) + (delta.get(key) or 0)

        content = (response.get("content") or "").strip()
        tokens = usage.get("total_tokens", 0)

        ctx.emit_only("model_done", step=step, response=response,
                      tokens=delta.get("total_tokens") or 0, elapsed=elapsed)
        if response.get("finish_reason") == "length":
            ctx.emit_only("warn", message="输出被 max_tokens 截断")

        step_log = _log(state, Step(step, "model", ok=True, detail=content[:60],
                                    tokens=delta.get("total_tokens") or 0, elapsed=elapsed))

        calls = response.get("tool_calls") or []
        if not calls:
            return {"steps": step, "usage": usage, "tokens": tokens,
                    "content": content, "pending": [], "step_log": step_log}

        # 单轮爆量：先拦，避免副作用做一半
        if len(calls) > cfg.max_calls_per_turn:
            return {"steps": step, "usage": usage, "tokens": tokens,
                    "step_log": step_log, "stop_reason": "budget_exceeded",
                    "error": "单轮请求 {0} 个工具调用，超过上限 {1}".format(
                        len(calls), cfg.max_calls_per_turn)}

        assistant = {"role": "assistant", "content": response.get("content") or "",
                     "tool_calls": []}
        pending = []
        for offset, call in enumerate(calls):
            call_id = call.get("id") or "call_{0}_{1}".format(step, offset)
            assistant["tool_calls"].append({
                "id": call_id,
                "type": "function",
                "function": {
                    "name": call.get("name") or "",
                    "arguments": call.get("arguments_raw")
                    or json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                },
            })
            pending.append({"id": call_id, "name": call.get("name") or "",
                            "arguments": call.get("arguments") or {}})

        return {"steps": step, "usage": usage, "tokens": tokens,
                "messages": list(state["messages"]) + [assistant],
                "pending": pending, "step_log": step_log, "content": ""}
    return agent_node


# ---------------------------------------------------------------- 执行工具

def _append_tool_error(ctx, messages, call_id, name, message, arguments=None):
    ctx.emit_only("tool_call", step=None, name=name, arguments=arguments or {})
    ctx.emit_only("tool_result", step=None, name=name, result="[校验未通过] " + message)
    return messages + [{"role": "tool", "tool_call_id": call_id,
                        "content": "[校验未通过] " + message}]


def make_tools_node(ctx):
    def tools_node(state):
        cfg = ctx.config
        calls = state.get("pending") or []
        messages = list(state.get("messages") or [])
        step_log = list(state.get("step_log") or [])
        invalid = state.get("invalid_streak", 0)
        empty = state.get("empty_streak", 0)
        repeats = dict(state.get("repeats") or {})
        tool_calls = state.get("tool_calls", 0)
        step = state.get("steps", 0)

        for call in calls:
            call_id = call.get("id")
            name = call.get("name") or ""
            arguments = call.get("arguments") or {}

            # 4.1 工具名白名单
            if name not in ctx.schemas:
                invalid += 1
                messages = _append_tool_error(
                    ctx, messages, call_id, name,
                    "不存在名为 {0} 的工具。可用：{1}".format(
                        name, ", ".join(sorted(ctx.schemas))), arguments)
                if invalid > cfg.max_retries_on_invalid:
                    return {"messages": messages, "invalid_streak": invalid,
                            "stop_reason": "invalid_tool_args",
                            "error": "模型连续调用不存在的工具"}
                continue

            # 4.2 参数校验
            errors = validator.validate(arguments, ctx.schemas[name])
            if errors:
                invalid += 1
                ctx.emit_only("invalid_args", name=name, errors=errors)
                messages = _append_tool_error(
                    ctx, messages, call_id, name,
                    "参数校验失败，未执行：\n" + "\n".join("- " + e for e in errors),
                    arguments)
                if invalid > cfg.max_retries_on_invalid:
                    return {"messages": messages, "invalid_streak": invalid,
                            "stop_reason": "invalid_tool_args",
                            "error": "工具参数连续 {0} 次非法".format(invalid)}
                continue
            invalid = 0

            # 4.3 循环检测
            signature = name + "|" + json.dumps(arguments, ensure_ascii=False, sort_keys=True)
            repeats[signature] = repeats.get(signature, 0) + 1
            if repeats[signature] > cfg.max_repeat:
                return {"messages": messages, "repeats": repeats,
                        "invalid_streak": invalid, "tool_calls": tool_calls,
                        "stop_reason": "loop_detected",
                        "error": "重复调用 {0} 超过 {1} 次".format(name, cfg.max_repeat)}

            # 4.4 执行
            started = time.perf_counter()
            try:
                result = ctx.execute(name, arguments)
            except Exception as exc:              # 工具自己炸了也要兜住
                result = "错误：{0}: {1}".format(type(exc).__name__, exc)
            if not isinstance(result, str):
                result = str(result)
            tool_calls += 1
            truncated = result[:cfg.tool_output_limit]

            step_log.append(Step(step, "tool", name=name,
                                 ok=not truncated.startswith("错误"),
                                 detail=truncated[:60],
                                 elapsed=time.perf_counter() - started))
            ctx.emit_only("tool_call", step=step, name=name, arguments=arguments)
            ctx.emit_only("tool_result", step=step, name=name, result=truncated)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": truncated})

        return {"messages": messages, "invalid_streak": invalid, "repeats": repeats,
                "tool_calls": tool_calls, "step_log": step_log, "empty_streak": empty,
                "pending": []}
    return tools_node


# ---------------------------------------------------------------- 闸门 5：输出

def make_validate_output(ctx):
    def validate_output(state):
        cfg = ctx.config
        content = state.get("content") or ""

        if not content:
            streak = state.get("empty_streak", 0)
            if streak < cfg.max_retries_on_invalid:
                ctx.emit_only("warn", message="模型返回空回答，要求重答（第 {0} 次）".format(streak + 1))
                messages = list(state["messages"]) + [
                    {"role": "assistant", "content": ""},
                    {"role": "user",
                     "content": "上一轮回答为空。请直接给出最终答案，不要调用工具。"},
                ]
                return {"empty_streak": streak + 1, "messages": messages}
            return {"stop_reason": "invalid_output", "error": "模型连续返回空回答"}

        if len(content) > cfg.max_output_chars:
            return {"answer": content[:cfg.max_output_chars],
                    "stop_reason": "invalid_output",
                    "error": "输出长度 {0} 超过上限 {1}".format(
                        len(content), cfg.max_output_chars)}

        ctx.emit_only("final", content=content)
        return {"answer": content, "stop_reason": "completed"}
    return validate_output

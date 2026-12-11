"""
rag_graph.py — 把 W4-W5 的手写 Loop 重构为 Workflow Graph(W6 作业提交版)

重构原则:
  1. 行为等价:六个节点覆盖 W5 Loop 的全部路径,错误码契约(E1xx-E5xx)逐字保留;
  2. 复用不复制:工具表、校验器、KB 检索、提示词全部从 rag_agent.py import,一行不改;
  3. 检验增强:节点可单独单测;图执行记录节点轨迹,可断言"每条边都被用例覆盖";
  4. 引擎零依赖:graph.py 只有节点/边/状态,不含任何业务。

与 W5 run_agent 的对应关系(路径 → 节点):
  for round in 1..max_rounds       → agent ⇄ act 循环边 + rounds 预算在 agent 内
  输入校验 E501/E502               → input_gate 节点(条件边直通 finish)
  LLM 调用 / 最后一轮收走 tools     → agent 节点(force_final 分支)
  执行 tool_calls + 错误回灌        → act 节点
  check_output(E401-E405/E501-2)   → validate 节点(条件边:pass/revise/fail)
  输出修订一次(REPAIR_BUDGET)      → revise 节点
  trace 落盘 / 统计                → finish 节点
"""
import json
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "W5", "RAG知识问答"))
from rag_agent import (  # noqa: E402
    CFG, TOOLS, MAX_ROUNDS, MAX_QUESTION_LEN, REPAIR_BUDGET,
    SYSTEM_PROMPT, KB_SYSTEM, repeat_warning, execute_tool, check_output, ensure_index,
)

from graph import StateGraph, END, GraphLoopError  # noqa: E402


# ---------- 1. LLM 适配:可注入假客户端(离线等价性验证用),默认 OpenAI 兼容 ----------
def make_llm(cfg=None, fake=None):
    """fake: fn(messages, tools_or_None, temperature) -> {"content": str, "tool_calls": [...]}"""
    if fake is not None:
        return fake
    cfg = cfg or CFG
    from openai import OpenAI
    client = OpenAI(base_url=cfg["BASE_URL"], api_key=cfg["API_KEY"])
    schema = [{"type": "function",
               "function": {k: t[k] for k in ("name", "description", "parameters")}} for t in TOOLS]

    def call(messages, tools, temperature=0):
        resp = client.chat.completions.create(
            model=cfg["MODEL"], messages=messages,
            tools=(tools if tools else None), temperature=temperature)
        usage = resp.usage.total_tokens if resp.usage else 0
        msg = resp.choices[0].message
        calls = []
        for tc in (msg.tool_calls or []):
            calls.append({"id": tc.id, "name": tc.function.name,
                          "arguments": tc.function.arguments})
        return {"content": msg.content or "", "tool_calls": calls, "tokens": usage}
    return call


def build_schema():
    return [{"type": "function",
             "function": {k: t[k] for k in ("name", "description", "parameters")}} for t in TOOLS]


# ---------- 2. 六个节点:每个是纯 state 变换,可单独单测 ----------
def make_nodes(llm, max_rounds=MAX_ROUNDS, guard_citations=True, trace=True):
    """构造节点函数集。llm 由 make_llm 注入;trace 与 W5 相同(JSONL)。"""
    schema = build_schema()

    def _trace(state, event):
        tf = state.get("trace_file")
        if not tf:
            return
        with open(tf, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"),
                                "model": CFG["MODEL"], **event}, ensure_ascii=False) + "\n")

    def input_gate(state):
        """W5 的 E501/E502,失败直接路由 finish。"""
        q = (state.get("question") or "").strip()
        if not q:
            return {"ok": False, "answer": "【输入校验 E501】问题为空", "stop": "input_invalid",
                    "route": "finish"}
        if len(q) > MAX_QUESTION_LEN:
            return {"ok": False, "answer": f"【输入校验 E502】问题过长({len(q)} > {MAX_QUESTION_LEN} 字符)",
                    "stop": "input_invalid", "route": "finish"}
        return {"question": q, "route": "agent"}

    def agent(state):
        """LLM 调用。轮数预算与"最后一轮收走工具"在这里:与 W5 语义一致。"""
        if state["stop"]:
            return {}
        rnd = state["rounds"] + 1
        is_last = rnd >= max_rounds
        messages = list(state["messages"])
        if is_last:
            messages.append({"role": "system", "content":
                             "已达最大轮数:本轮没有可用工具。请直接基于以上工具结果作答,"
                             "给出以 Answer: 开头的一行结论;不要尝试调用任何工具,"
                             "不要输出任何工具调用语法或标记。"})
        tools = None if is_last else schema
        out = llm(messages, tools, 0)
        stats = dict(state["stats"])
        stats["llm_calls"] += 1
        stats["total_tokens"] += out.get("tokens", 0)
        return {"rounds": rnd, "last": out, "stats": stats,
                "force_final": is_last, "route": "act" if out["tool_calls"] else "validate"}

    def act(state):
        """执行本轮全部 tool_calls:参数校验、错误回灌、证据收集、重复检测——W5 逻辑逐字保留。"""
        out = state["last"]
        messages = list(state["messages"])
        messages.append({"role": "assistant", "content": out["content"] or "",
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in out["tool_calls"]]})
        seen_calls = dict(state.get("seen_calls", {}))
        kb_evidence = set(state.get("kb_evidence", []))
        tool_log = list(state.get("tool_log", []))
        stats = dict(state["stats"])
        for tc in out["tool_calls"]:
            name, raw = tc["name"], tc["arguments"]
            try:
                args = json.loads(raw or "{}")
            except json.JSONDecodeError:
                args = None
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False)
                   if isinstance(args, dict) else str(raw))
            seen_calls[key] = seen_calls.get(key, 0) + 1
            repeat = seen_calls[key] > 1
            if args is None:
                result = json.dumps({"code": "E101", "error": "参数不是合法 JSON",
                                     "hint": "请重新发起调用"}, ensure_ascii=False)
            else:
                result = execute_tool(name, args, stats)
            if error_style_structured(state) and False:
                pass
            if repeat:
                try:
                    d = json.loads(result)
                    d["warning"] = repeat_warning(seen_calls[key], name)
                    result = json.dumps(d, ensure_ascii=False)
                except json.JSONDecodeError:
                    pass
            if name in ("kb_search", "kb_read"):   # 证据账本:引用校验的数据源
                try:
                    d = json.loads(result)
                    if name == "kb_search":
                        kb_evidence.update(h.get("id") for h in d.get("hits", []))
                    elif d.get("id"):
                        kb_evidence.add(d["id"])
                except (json.JSONDecodeError, AttributeError):
                    pass
            stats["tool_calls"] += 1
            tool_log.append((name, raw, result))
            _trace(state, {"event": "tool_call", "round": state["rounds"],
                           "name": name, "args": args, "output": result[:400]})
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        return {"messages": messages, "seen_calls": seen_calls,
                "kb_evidence": sorted(kb_evidence), "tool_log": tool_log,
                "stats": stats, "route": "agent"}

    def validate(state):
        """输出校验:E401-E405 + 数值 grounding,复用 W5 的 check_output。"""
        content = state["last"]["content"]
        ok, err = check_output(content, state.get("tool_log", []),
                               user_input=state.get("question"),
                               kb_evidence=(set(state.get("kb_evidence", []))
                                            if guard_citations else None))
        _trace(state, {"event": "output_check", "passed": bool(ok),
                       "code": None if ok else err[0], "reason": None if ok else err[1]})
        if ok:
            return {"ok": True, "answer": content, "stop": "done", "route": "finish"}
        repairs_left = state.get("repairs_left", REPAIR_BUDGET)
        if repairs_left > 0:
            return {"validate_err": err, "route": "revise"}
        return {"ok": False, "answer": f"【输出校验未通过:{err[0]} {err[1]}】\n{content}",
                "stop": f"invalid_output_{err[0]}", "route": "finish"}

    def revise(state):
        """带原因修订一次:注入校验失败原因,回到 agent(W5 的 REPAIR_BUDGET=1)。"""
        err = state["validate_err"]
        messages = list(state["messages"])
        messages += [{"role": "assistant", "content": state["last"]["content"] or ""},
                     {"role": "system", "content": f"输出校验未通过[{err[0]}]:{err[1]}。"
                      "请基于工具结果修正,给出以 Answer: 开头的最终答案;"
                      "当前没有可用工具,禁止输出任何工具调用语法或标记。"}]
        stats = dict(state["stats"])
        stats["repairs_used"] = stats.get("repairs_used", 0) + 1
        # 修订是一次"无工具"调用(与 W5 行为一致),直接在本节点完成
        out = llm(messages, None, 0)
        stats["llm_calls"] += 1
        stats["total_tokens"] += out.get("tokens", 0)
        ok, e2 = check_output(out["content"], state.get("tool_log", []),
                              user_input=state.get("question"),
                              kb_evidence=(set(state.get("kb_evidence", []))
                                           if guard_citations else None))
        if ok:
            answer = out["content"]
        else:
            answer = (f"【输出校验未通过:{e2[0]} {e2[1]}】\n"
                      + out["content"])
        return {"messages": messages, "last": out, "stats": stats,
                "repairs_left": state.get("repairs_left", REPAIR_BUDGET) - 1,
                "ok": ok, "answer": answer,
                "stop": "done" if ok else f"invalid_output_{e2[0]}",
                "route": "finish"}

    def finish(state):
        """收口:trace 落盘与最终统计(与 W5 的 finish 等价)。"""
        stats = dict(state.get("stats", {}))
        stats.setdefault("llm_calls", 0)
        stats.setdefault("tool_calls", 0)
        stats.setdefault("total_tokens", 0)
        stats["rounds"] = state.get("rounds", 0)
        stats["kb_evidence"] = state.get("kb_evidence", [])
        _trace(state, {"event": "final", "ok": bool(state.get("ok")),
                       "answer": (state.get("answer") or "")[:2000], "stats": stats})
        tf = state.get("trace_file")
        return {"stats": stats, "trace_file": tf}

    def route_input(state):
        return state.get("route", "agent")

    def route_agent(state):
        return state.get("route", "validate")

    def route_validate(state):
        return state.get("route", "finish")

    return {"input_gate": input_gate, "agent": agent, "act": act,
            "validate": validate, "revise": revise, "finish": finish,
            "route_input": route_input, "route_agent": route_agent,
            "route_validate": route_validate}


def error_style_structured(state):
    return state.get("error_style", "structured") == "structured"


# ---------- 3. 组图:六节点 + 三条条件边 ----------
def build_rag_graph(llm, max_rounds=MAX_ROUNDS, guard_citations=True, trace=True):
    nodes = make_nodes(llm, max_rounds=max_rounds, guard_citations=guard_citations, trace=trace)
    g = StateGraph()
    g.add_node("input_gate", nodes["input_gate"])
    g.add_node("agent", nodes["agent"])
    g.add_node("act", nodes["act"])
    g.add_node("validate", nodes["validate"])
    g.add_node("revise", nodes["revise"])
    g.add_node("finish", nodes["finish"])
    g.set_entry("input_gate")
    g.add_conditional_edge("input_gate", nodes["route_input"],
                           {"agent": "agent", "finish": "finish"})
    g.add_conditional_edge("agent", nodes["route_agent"],
                           {"act": "act", "validate": "validate"})
    g.add_edge("act", "agent")
    g.add_conditional_edge("validate", nodes["route_validate"],
                           {"finish": "finish", "revise": "revise"})
    g.add_edge("revise", "finish")
    g.add_edge("finish", END)
    return g.compile(max_steps=max(32, max_rounds * 8))


# ---------- 4. 对外入口:与 run_agent 同签名,行为等价 ----------
def run_graph_agent(question, llm=None, max_rounds=MAX_ROUNDS, verbose=True, trace=True,
                    guard_citations=True):
    ensure_index()
    stats = {"input": None, "rounds": 0, "llm_calls": 0, "tool_calls": 0,
             "validation_blocks": 0, "repairs_used": 0, "total_tokens": 0,
             "trace_file": None}
    q = (question or "").strip()
    stats["input"] = q[:MAX_QUESTION_LEN]
    if trace and q:
        os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "results", "traces"), exist_ok=True)
        stats["trace_file"] = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "results", "traces",
                                           f"gtrace_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.jsonl")
    system_prompt = SYSTEM_PROMPT + (("\n" + KB_SYSTEM) if (ensure_index() or True) and _kb_ready() else "")
    app = build_rag_graph(llm or make_llm(), max_rounds=max_rounds,
                          guard_citations=guard_citations, trace=trace)
    init = {"question": question, "messages": [{"role": "system", "content": system_prompt},
                                               {"role": "user", "content": q}],
            "rounds": 0, "stats": stats, "stop": None, "ok": False, "answer": "",
            "repairs_left": REPAIR_BUDGET, "kb_evidence": [], "tool_log": [],
            "seen_calls": {}, "path": []}
    try:
        final, node_trace = app.invoke(init)
    except GraphLoopError as e:
        return {"answer": f"【图执行失控】{e}", "ok": False,
                "stats": {**stats, "rounds": -1}, "node_path": []}
    s = final["stats"]
    s["rounds"] = final.get("rounds", 0)
    return {"answer": final.get("answer", ""), "ok": bool(final.get("ok")),
            "stats": s, "node_path": [t["node"] for t in node_trace],
            "stop": final.get("stop")}


def _kb_ready():
    try:
        ensure_index()
        from rag_agent import KB_INDEX
        return bool(KB_INDEX and KB_INDEX.get("chunks"))
    except Exception:
        return False

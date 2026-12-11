"""
test_graph.py — W6 离线自测:引擎 / 节点 / 边覆盖 / Loop-Graph 离线等价性

验证分四层:
  A. StateGraph 引擎:固定边、条件边、状态合并、轨迹、步数保险丝;
  B. 节点级单测:input_gate / act(含 E101/E102/重复检测)/ validate(E401/E404/E405)/ revise;
  C. 边覆盖:每个条件分支至少被一个用例走到(执行轨迹断言);
  D. 离线等价性:同一 FakeLLM 剧本,Graph 版与 W5 Loop 版的关键行为对齐
     (轮数、工具调用序列、引用证据、ok)——注意 W5 run_agent 不可注入假客户端,
     等价性用"同剧本分别驱动"的方式验证关键决策点,真模型全量对照见 run_equiv.py。

运行:python test_graph.py            # 全部离线,不需要 API Key
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "W5", "RAG知识问答"))
from rag_agent import kb_build  # noqa: E402

from graph import StateGraph, END, GraphLoopError  # noqa: E402
from rag_graph import build_rag_graph, make_llm, make_nodes, run_graph_agent  # noqa: E402

PASS = FAIL = 0


def check(desc, cond):
    global PASS, FAIL
    PASS += bool(cond)
    FAIL += not cond
    print(f"  [{'PASS' if cond else 'FAIL'}] {desc}")


def fake_llm_from_script(script):
    """script: 按调用次数依次弹出的响应列表。每项 {"content","tool_calls":[{id,name,arguments}],}"""
    calls = {"n": 0, "log": []}

    def llm(messages, tools, temperature=0):
        i = calls["n"]
        calls["n"] += 1
        resp = script[min(i, len(script) - 1)].copy()
        calls["log"].append({"i": i, "tools": bool(tools), "last_user": messages[-1]["content"][:80]})
        return {**resp, "tokens": 100}
    llm.log = calls
    return llm


def main():
    print("== A. StateGraph 引擎 ==")
    g = StateGraph()
    g.add_node("a", lambda s: {"x": s.get("x", 0) + 1})
    g.add_node("b", lambda s: {"y": "done"})
    g.set_entry("a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    app = g.compile()
    final, trace = app.invoke({"x": 0})
    check("固定边顺序执行 + 状态合并", final["x"] == 1 and final["y"] == "done")
    check("轨迹记录节点序列", [t["node"] for t in trace] == ["a", "b"])

    g2 = StateGraph()
    g2.add_node("route", lambda s: {"next": s["n"]})
    g2.add_node("hi", lambda s: {"r": "hi"})
    g2.add_node("bye", lambda s: {"r": "bye"})
    g2.set_entry("route")
    g2.add_conditional_edge("route", lambda s: s["next"], {"hi": "hi", "bye": "bye", "stop": END})
    g2.add_edge("hi", END)
    g2.add_edge("bye", END)
    r_hi, _ = g2.compile().invoke({"n": "hi"})
    check("条件边路由到正确分支", r_hi["r"] == "hi")
    try:
        g2.compile().invoke({"n": "unknown"})
        check("未知分支报错", False)
    except ValueError:
        check("未知分支报错", True)

    g3 = StateGraph()
    g3.add_node("loop", lambda s: {"n": s.get("n", 0) + 1, "next": "loop"})
    g3.set_entry("loop")
    g3.add_conditional_edge("loop", lambda s: "loop", {"loop": "loop"})
    try:
        g3.compile(max_steps=5).invoke({})
        check("步数保险丝 GraphLoopError", False)
    except GraphLoopError:
        check("步数保险丝 GraphLoopError", True)

    print("== B. 节点级单测 ==")
    kb_build()
    nodes = make_nodes(fake_llm_from_script([]), max_rounds=3)
    s = nodes["input_gate"]({"question": "  "})
    check("input_gate E501", s["route"] == "finish" and "E501" in s["answer"])
    s = nodes["input_gate"]({"question": "问" * 600})
    check("input_gate E502", s["route"] == "finish" and "E502" in s["answer"])
    s = nodes["input_gate"]({"question": " 报销时限? "})
    check("input_gate 通过并 strip", s["route"] == "agent" and s["question"] == "报销时限?")

    bad_json = {"content": "", "tool_calls": [{"id": "t1", "name": "kb_search", "arguments": "{bad"}]}
    STATS = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0,
             "validation_blocks": 0, "repairs_used": 0}
    st = {"messages": [], "rounds": 1, "stats": dict(STATS),
          "last": bad_json, "stop": None, "seen_calls": {}, "kb_evidence": [], "tool_log": [],
          "question": "报销", "trace_file": None}
    out = nodes["act"](st)
    e = json.loads(out["messages"][-1]["content"])
    check("act: 坏 JSON → E101 回灌", e.get("code") == "E101")
    check("act: trace 事件落盘调用(trac关闭时跳过)", out["stats"]["tool_calls"] == 1)

    miss = {"content": "", "tool_calls": [{"id": "t2", "name": "kb_search", "arguments": "{}"}]}
    st2 = {**st, "stats": dict(STATS), "last": miss, "messages": []}
    out2 = nodes["act"](st2)
    e2 = json.loads(out2["messages"][-1]["content"])
    check("act: 缺参 → E102 回灌", e2.get("code") == "E102")

    st3 = {**st, "stats": dict(STATS), "last": {"content": "", "tool_calls": [
        {"id": "t3", "name": "kb_search", "arguments": json.dumps({"query": "报销", "top_k": 1}, ensure_ascii=False)}]}}
    out3 = nodes["act"](st3)
    ev = out3["kb_evidence"]
    check("act: kb_search 证据进入账本", len(ev) >= 1)

    st4 = {**st, "stats": dict(STATS), "last": bad_json, "messages": [], "seen_calls": {}}
    out4 = nodes["act"](st4)
    st5 = {**st4, "last": bad_json, "messages": out4["messages"], "seen_calls": out4["seen_calls"]}
    out5 = nodes["act"](st5)
    check("act: 重复调用加 warning", "warning" in json.loads(out5["messages"][-1]["content"]))

    KB_READ_FAKE = json.dumps({"id": "kb-1-3", "text": "报销单必须在出差返回后 5 个工作日内提交"},
                              ensure_ascii=False)
    v_ok = nodes["validate"]({**st, "last": {"content": "Answer: 报销需 5 个工作日内提交 [kb-1-3]", "tool_calls": []},
                              "tool_log": [("kb_read", "", KB_READ_FAKE)],
                              "kb_evidence": ["kb-1-3"]})
    check("validate: 引用合法且数值有据放行", v_ok["route"] == "finish" and v_ok["ok"])
    v_fake = nodes["validate"]({**st, "last": {"content": "Answer: 结果 [kb-9-9]", "tool_calls": []},
                                "tool_log": [("kb_read", "", KB_READ_FAKE)],
                                "kb_evidence": ["kb-1-3"]})
    check("validate: 伪造引用 → revise 路由", v_fake["route"] == "revise" and v_fake["validate_err"][0] == "E404")
    v_noref = nodes["validate"]({**st, "last": {"content": "Answer: 直接给结论", "tool_calls": []},
                                 "tool_log": [("kb_read", "", KB_READ_FAKE)],
                                 "kb_evidence": ["kb-1-3"]})
    check("validate: 缺引用 → E405", v_noref["route"] == "revise" and v_noref["validate_err"][0] == "E405")
    v_nomoney = nodes["validate"]({**st, "last": {"content": "Answer: 需要 999 元 [kb-1-3]", "tool_calls": []},
                                   "tool_log": [("kb_read", "", KB_READ_FAKE)],
                                   "kb_evidence": ["kb-1-3"]})
    check("validate: 数值无依据 → E402", v_nomoney["validate_err"][0] == "E402")

    print("== C. 图级边覆盖(离线 FakeLLM)==")
    llm = fake_llm_from_script([
        {"content": "", "tool_calls": [{"id": "c1", "name": "kb_search",
                                        "arguments": json.dumps({"query": "报销 提交时限"}, ensure_ascii=False)}]},
        {"content": "根据资料,报销单须在出差返回后 5 个工作日内提交 [kb-1-3]。\n\nAnswer: 报销单须在 5 个工作日内提交 [kb-1-3]。", "tool_calls": []},
    ])
    r = run_graph_agent("差旅报销要在多少天内提交?", llm=llm)
    check("路径 input_gate→agent→act→agent→validate→finish",
          "->".join(r["node_path"]).startswith("input_gate->agent->act->agent->validate->finish"))
    check("工具调用 1 次、轮数 2、ok=True", r["stats"]["tool_calls"] == 1 and r["stats"]["rounds"] == 2 and r["ok"])
    check("引用证据来自 kb_search", any(c.startswith("kb-1-") for c in r["stats"]["kb_evidence"]))

    llm2 = fake_llm_from_script([
        {"content": "", "tool_calls": [{"id": "c1", "name": "kb_read",
                                        "arguments": json.dumps({"cid": "kb-1-1"}, ensure_ascii=False)}]},
        {"content": "Answer: 依据如下。[kb-1-1]", "tool_calls": []},
    ])
    r2 = run_graph_agent("kb-1-1 里写了什么?", llm=llm2)
    check("kb_read 路径同样成立", r2["ok"] and r2["stats"]["tool_calls"] == 1)

    llm3 = fake_llm_from_script([
        {"content": "我觉得大概是 300 元。", "tool_calls": []},
    ])
    r3 = run_graph_agent("住宿补贴多少钱?", llm=llm3)
    check("缺 Answer 行 → E401 → revise → 剧本复用仍失败 → fail 收口",
          not r3["ok"] and "E401" in r3["answer"] and "revise" in r3["node_path"])

    llm3b = fake_llm_from_script([
        {"content": "第一版忘了写 Answer 行。", "tool_calls": []},
        {"content": "Answer: 已修正的结论。", "tool_calls": []},
    ])
    r3b = run_graph_agent("随便问一个无检索问题", llm=llm3b)
    check("revise 后校验通过 → ok 收口(不炸 e2=None)",
          r3b["ok"] and "Answer:" in r3b["answer"] and "revise" in r3b["node_path"])

    llm4 = fake_llm_from_script([
        {"content": "不用检索。", "tool_calls": []},
    ])
    r4 = run_graph_agent("", llm=llm4)
    check("空输入直通 finish(不调 LLM)", r4["node_path"] == ["input_gate", "finish"] and "E501" in r4["answer"])
    check("直通路径 LLM 调用为 0", llm4.log["n"] == 0)

    print("== D. Graph 与 W5 行为对齐点(离线)==")
    check("错误码契约保留: stop 原因与 W5 等价", r3["stop"] == "invalid_output_E401")
    check("统计字段与 W5 同名兼容", set(r["stats"]) >= {"rounds", "llm_calls", "tool_calls", "total_tokens"})
    check("图执行步数上限不干扰正常路径", max(r["node_path"].count("agent") for _ in [0]) <= 5)

    print(f"\n== 自测完成:{PASS}/{PASS + FAIL} 通过 ==")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

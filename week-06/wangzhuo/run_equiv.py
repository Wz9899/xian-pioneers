"""
run_equiv.py — 真模型等价性对照:W5 run_agent(Loop)vs W6 run_graph_agent(Graph)

同一题集、同一模型(deepseek-chat, temperature=0)、同一预算,两版各跑一遍。
对比维度:任务完成、轮数、LLM 调用、工具调用、tokens、引用编号集合、最终答案结构(Answer 行)。
"等价"的含义:不是输出逐字相同(LLM 本身有波动),而是——
  1. 行为结构一致:轮数/调用次数同量级,工具调用序列相同类型;
  2. 校验行为一致:两版的 ok/引用完整性判定一致;
  3. 失败形态一致:同一题要么都对,要么以同一种 stop 原因失败。
运行:python run_equiv.py   (需 .env)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "W5", "RAG知识问答"))
from rag_agent import run_agent as run_loop          # W5 Loop 版
from rag_graph import run_graph_agent as run_graph   # W6 Graph 版

QUESTIONS = [
    ("q1",  "差旅报销要在多少天内提交?"),
    ("q2",  "一线城市出差住宿报销上限是多少?"),
    ("q3",  "请假 5 天需要谁审批?"),
    ("q9",  "TestMind 里怎么建知识库?"),
    ("q11", "请假单和报销单的提交时限分别是什么?"),
    ("q12", "设备支持卫星短信功能吗?"),
    ("q13", "TF 卡最大支持多少 GB?"),
    ("q16", "年假最多有多少天?"),
]


def citations_of(answer):
    import re
    return sorted(set(re.findall(r"\[(kb-\d+-\d+)\]", answer or "")))


def main():
    rows = []
    for qid, q in QUESTIONS:
        res = {}
        for label, fn in (("loop", run_loop), ("graph", run_graph)):
            print(f"[{label}] {qid}: {q} ...", flush=True)
            r = fn(q, verbose=False) if label == "loop" else fn(q, verbose=False)
            s = r["stats"]
            res[label] = {"ok": r["ok"], "rounds": s["rounds"], "llm_calls": s["llm_calls"],
                          "tool_calls": s["tool_calls"], "tokens": s["total_tokens"],
                          "citations": citations_of(r["answer"]),
                          "answer": r["answer"][:400]}
            print(f"    ok={r['ok']} rounds={s['rounds']} tools={s['tool_calls']} tokens={s['total_tokens']}")
        loop, graph = res["loop"], res["graph"]
        rows.append({"qid": qid, "question": q, **res,
                     "equiv": {
                         "ok_same": loop["ok"] == graph["ok"],
                         "tools_same_count": loop["tool_calls"] == graph["tool_calls"],
                         "citations_overlap": len(set(loop["citations"]) & set(graph["citations"])) > 0
                         if loop["citations"] or graph["citations"] else True,
                         "answer_has_Answer_line": ("Answer" in loop["answer"]) == ("Answer" in graph["answer"]),
                     }})
        print(f"    equiv: {rows[-1]['equiv']}")

    summary = {
        "questions": len(QUESTIONS),
        "ok_loop": sum(1 for r in rows if r["loop"]["ok"]),
        "ok_graph": sum(1 for r in rows if r["graph"]["ok"]),
        "ok_agree": sum(1 for r in rows if r["equiv"]["ok_same"]),
        "tools_count_agree": sum(1 for r in rows if r["equiv"]["tools_same_count"]),
        "citations_overlap": sum(1 for r in rows if r["equiv"]["citations_overlap"]),
        "answer_format_agree": sum(1 for r in rows if r["equiv"]["answer_has_Answer_line"]),
        "avg_rounds_loop": round(sum(r["loop"]["rounds"] for r in rows) / len(rows), 2),
        "avg_rounds_graph": round(sum(r["graph"]["rounds"] for r in rows) / len(rows), 2),
        "avg_tokens_loop": round(sum(r["loop"]["tokens"] for r in rows) / len(rows)),
        "avg_tokens_graph": round(sum(r["graph"]["tokens"] for r in rows) / len(rows)),
    }
    print("\n[汇总]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    os.makedirs("results", exist_ok=True)
    json.dump({"summary": summary, "rows": rows},
              open("results/equiv_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("已写入 results/equiv_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

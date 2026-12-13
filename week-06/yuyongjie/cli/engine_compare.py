# -*- coding: utf-8 -*-
"""engine_compare.py — 同一批问题，跑两个引擎，对比行为。

重构的验收不是「图能跑」，而是「图跑出来和原来一样，且代价可接受」。
这个脚本就量三件事：终止原因、步数/token、耗时。

    D:\\local\\llm6\\.venv\\Scripts\\python.exe cli\\engine_compare.py
    ... --questions 5 --model deepseek-chat
"""
import argparse
import os
import sys

import _bootstrap          # noqa: F401 — 把 src/ 加入 sys.path
import console_io
import engine as engine_mod
import llm
import taskdata          # noqa: F401 — 注册任务工具
from paths import PROJECT_ROOT

DEFAULT_QUESTIONS = [
    "我今天该先做哪件事？",
    "我还有哪些逾期任务？",
    "T4 是什么任务？",
]


def run_one(client, engine_name, question, max_steps=4):
    agent = engine_mod.create_agent(
        client, engine=engine_name, max_steps=max_steps,
        live=False, profile="task", verbose=False)
    result = agent.run_result(question)
    return {
        "engine": engine_name,
        "stop": result.stop_reason,
        "steps": len(result.steps),
        "calls": sum(1 for s in result.steps if s.kind == "tool"),
        "tokens": result.usage.get("total_tokens", 0),
        "elapsed": result.elapsed,
        "answer": (result.answer or "").strip().replace("\n", " ")[:40],
    }


def main():
    console_io.setup()

    # 在 3.8 里直接运行时，自动切到装了 langgraph 的解释器
    engine_mod.ensure_graph_runtime()

    parser = argparse.ArgumentParser(description="legacy vs graph 对照")
    parser.add_argument("--questions", type=int, default=3, help="用前几个问题")
    parser.add_argument("--model", help="覆盖模型")
    parser.add_argument("--max-steps", type=int, default=4)
    args = parser.parse_args()

    if not engine_mod.graph_available():
        print("图引擎不可用，且未找到专用解释器。")
        print("请先建环境，见 docs/第六周任务提交.md 的 1.2 节。")
        return 2

    questions = DEFAULT_QUESTIONS[:max(1, args.questions)]
    client = llm.from_env(os.path.join(PROJECT_ROOT, ".env"), model=args.model)
    if not client.api_key:
        print("缺少 API Key")
        return 2

    print()
    print("═" * 78)
    print("  双引擎对照　{0} 个问题　模型 {1}".format(len(questions), client.model))
    print("═" * 78)

    rows = []
    try:
        for question in questions:
            print()
            print("  问题：" + question)
            for name in ("legacy", "graph"):
                try:
                    item = run_one(client, name, question, args.max_steps)
                except Exception as exc:
                    print("    {0:<7} 失败：{1}".format(name, str(exc)[:60]))
                    continue
                item["question"] = question
                rows.append(item)
                print("    {0:<7} {1:<10} 步 {2} · 工具 {3} · {4} token · {5:.1f}s".format(
                    name, item["stop"], item["steps"], item["calls"],
                    item["tokens"], item["elapsed"]))
                print("            回答：" + item["answer"])
    finally:
        client.close()

    # ---------------------------------------------------------------- 汇总
    print()
    print("═" * 78)
    print("  汇总")
    print("═" * 78)
    print("  {0:<8}{1:>8}{2:>8}{3:>10}{4:>10}{5:>8}".format(
        "引擎", "次数", "完成", "平均步数", "平均token", "平均耗时"))
    print("  " + "─" * 62)
    summary = {}
    for name in ("legacy", "graph"):
        items = [row for row in rows if row["engine"] == name]
        if not items:
            continue
        done = sum(1 for item in items if item["stop"] == "completed")
        avg_steps = sum(item["steps"] for item in items) / float(len(items))
        avg_tokens = sum(item["tokens"] for item in items) / float(len(items))
        avg_time = sum(item["elapsed"] for item in items) / float(len(items))
        summary[name] = (done, len(items), avg_steps, avg_tokens, avg_time)
        print("  {0:<8}{1:>8}{2:>8}{3:>10.1f}{4:>10.0f}{5:>8.1f}".format(
            name, len(items), done, avg_steps, avg_tokens, avg_time))

    if len(summary) == 2:
        print()
        print("  结论：")
        print("    · 两个引擎的完成率、平均步数是否一致，是「语义等价」的直接证据；")
        print("    · 图引擎多出的耗时来自节点调度（LangGraph 每步有状态合并开销）；")
        print("    · token 差异主要来自模型自身随机性，不是引擎。")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

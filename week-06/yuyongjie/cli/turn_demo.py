# -*- coding: utf-8 -*-
"""turn_demo.py — 用同一个任务、同一个轮数上限，对比强模型和弱模型。

**为什么不用「注定失败」的提示词**：那样只能证明我挑了个坏例子。
这里改成**多次重复、统计分布**——弱模型的特征不是「每次都错」，而是
「步数波动大、更容易绕路、更容易撞上轮数上限」。

    .\\.venv\\Scripts\\python.exe cli\\turn_demo.py
    .\\.venv\\Scripts\\python.exe cli\\turn_demo.py --max-steps 3 --runs 3
"""
import argparse
import os
import statistics
import sys

import _bootstrap          # noqa: F401 — 把 src/ 加入 sys.path
import console_io
import llm
import taskdata          # noqa: F401 — 注册任务工具
from agent import Agent
from paths import PROJECT_ROOT

PROMPT = ("统计我逾期任务的条数，然后用 calculator 计算「逾期数 × 1.5 小时」，"
          "最后给出结论。必须真的调用工具，不要心算。")


def run_once(model, max_steps):
    client = llm.from_env(os.path.join(PROJECT_ROOT, ".env"), model=model)
    if not client.api_key:
        raise SystemExit("缺少 API Key")
    agent = Agent(client, max_steps=max_steps, live=False, verbose=False,
                  profile="task")
    try:
        result = agent.run_result(PROMPT)
    finally:
        client.close()
    calls = [text for kind, text in agent.trace if kind == "call"]
    return result, calls


def main():
    console_io.setup()

    parser = argparse.ArgumentParser(description="强 / 弱模型的轮次对比")
    parser.add_argument("--weak", default="deepseek-flash")
    parser.add_argument("--strong", default="deepseek-v4-pro")
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    print()
    print("═" * 78)
    print("  同一个任务 · 同一个上限 max_steps={0} · 每个模型跑 {1} 次".format(
        args.max_steps, args.runs))
    print("═" * 78)
    print("  任务：" + PROMPT)
    print()

    summary = {}
    for label, model in (("弱模型", args.weak), ("强模型", args.strong)):
        print("─" * 78)
        print("  {0}：{1}".format(label, model))
        print("─" * 78)

        records = []
        for index in range(1, args.runs + 1):
            try:
                result, calls = run_once(model, args.max_steps)
            except llm.LLMError as exc:
                print("    第 {0} 次：调用失败 {1}".format(index, str(exc)[:60]))
                continue
            records.append({
                "steps": len(result.steps),
                "calls": len(calls),
                "tokens": result.usage.get("total_tokens", 0),
                "reason": result.stop_reason,
                "ok": result.ok,
            })
            print("    第 {0} 次：{1:<14} 步数 {2} · 工具 {3} · {4} token{5}".format(
                index, result.reason_text, len(result.steps), len(calls),
                result.usage.get("total_tokens", 0),
                "" if result.ok else "　原因：" + (result.error or "")[:40]))

        if not records:
            print("    没有成功采集到数据")
            continue

        ok_count = sum(1 for r in records if r["ok"])
        steps = [r["steps"] for r in records]
        summary[label] = {
            "model": model,
            "runs": len(records),
            "ok": ok_count,
            "avg_steps": statistics.mean(steps),
            "max_steps_seen": max(steps),
            "avg_tokens": statistics.mean([r["tokens"] for r in records]),
            "avg_calls": statistics.mean([r["calls"] for r in records]),
        }
        print()

    # ---------------------------------------------------------------- 汇总

    if len(summary) == 2:
        print("═" * 78)
        print("  汇总")
        print("═" * 78)
        print("  {0:<8}{1:<18}{2:>8}{3:>8}{4:>10}{5:>10}".format(
            "类型", "模型", "完成率", "平均步数", "平均工具数", "平均 token"))
        print("  " + "─" * 70)
        for label in ("弱模型", "强模型"):
            item = summary[label]
            print("  {0:<8}{1:<18}{2:>7}/{3}{4:>8.1f}{5:>10.1f}{6:>10.0f}".format(
                label, item["model"], item["ok"], item["runs"],
                item["avg_steps"], item["avg_calls"], item["avg_tokens"]))
        print()

        weak = summary["弱模型"]
        strong = summary["强模型"]
        print("  观察：")
        if weak["avg_steps"] > strong["avg_steps"]:
            print("    · 弱模型平均步数 {0:.1f}，强模型 {1:.1f}".format(
                weak["avg_steps"], strong["avg_steps"]))
        if weak["ok"] < weak["runs"]:
            print("    · 弱模型 {0} 次里有 {1} 次撞上 max_steps={2}".format(
                weak["runs"], weak["runs"] - weak["ok"], args.max_steps))
        if strong["ok"] < strong["runs"]:
            print("    · 注意：强模型也有 {0} 次撞上限——说明这个任务本身需要 {1} 轮以上".format(
                strong["runs"] - strong["ok"], args.max_steps))
        if weak["ok"] == weak["runs"] == strong["ok"] and abs(
                weak["avg_steps"] - strong["avg_steps"]) < 1:
            print("    · 这个任务偏简单，两个模型都能完成，步数差距不明显")
        print()
        print("  → 结论：模型强弱会影响「需要几轮」，但更关键的是——上限设多少，")
        print("    直接决定模型能不能拿到答案。看下面的扫描。")
        print()

    # ---------------------------------------------------------------- 上限扫描

    print("═" * 78)
    print("  上限扫描：同一个弱模型，max_steps 设 1 和 2 的区别")
    print("═" * 78)
    for steps in (1, 2):
        try:
            result, calls = run_once(args.weak, steps)
        except llm.LLMError as exc:
            print("  max_steps={0}：调用失败 {1}".format(steps, str(exc)[:50]))
            continue
        mark = "✓ 拿到答案" if result.ok else "✗ 没拿到答案"
        print("  max_steps={0}　{1}　终止={2}　步数={3}　工具={4}　{5} token".format(
            steps, mark, result.reason_text, len(result.steps), len(calls),
            result.usage.get("total_tokens", 0)))
        if not result.ok:
            print("      原因：{0}".format(result.error))
    print()
    print("  → 上限设 1 时，模型刚查完清单就被掐断；设 2 才够它给出结论。")
    print("    这个值不能拍脑袋定——要按任务的实际轮次分布来定。")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())

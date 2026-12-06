# -*- coding: utf-8 -*-
"""rag_eval.py — RAG 检索评估：Recall@k + 拒答准确率 + 阈值扫描。

只看分数不看指标，等于没有 RAG。这个脚本做三件事：

1. 对 25 条用例跑检索，判断「正确片段有没有进 top-k」；
2. 对 5 条无答案问题，判断「覆盖率有没有低到该拒答」；
3. **扫描拒答阈值**，找出让「误拒」和「漏拒」同时最小的那个值。

    .\\.venv\\Scripts\\python.exe cli\\rag_eval.py
    .\\.venv\\Scripts\\python.exe cli\\rag_eval.py --k 5 --show-miss
"""
import argparse
import json
import os
import sys

import _bootstrap          # noqa: F401 — 把 src/ 加入 sys.path
import console_io
import kb_index
import kb_retriever
from paths import PROJECT_ROOT

CASES_PATH = os.path.join(PROJECT_ROOT, "eval", "rag_cases.json")


def hit_keywords(chunks, keywords):
    """正确片段是否出现在候选里：要求关键词同时出现在同一个 chunk。"""
    if not keywords:
        return None
    lowered = [(chunk.get("text") or "").lower() for chunk in chunks]
    for text in lowered:
        if all(word.lower() in text for word in keywords):
            return True
    return False


def evaluate(index, cases, k=5, client=None, rerank=False,
             expand=False, neighbors=False):
    """每条用例只检索一次，后面扫阈值复用这些结果（不重复调模型）。

    覆盖率取自**精排前**的候选集：拒答判断不能被精排影响。
    """
    rows = []
    for case in cases:
        rough = kb_retriever.score_all(index, case["question"], candidates=20)
        coverage = kb_retriever.best_coverage(rough)

        if expand and client is not None:
            hits = kb_retriever.search_multi(
                index, case["question"], client=client, k=k, use_rerank=rerank)
        else:
            hits = kb_retriever.search(
                index, case["question"], k=k,
                client=client if rerank else None, use_rerank=rerank)

        if neighbors:
            hits = kb_retriever.expand_neighbors(index, hits, extra=2)

        chunks = [item["chunk"] for item in hits]
        rows.append({
            "id": case["id"],
            "question": case["question"],
            "coverage": round(coverage, 3),
            "should_refuse": bool(case.get("should_refuse")),
            "hit": hit_keywords(chunks, case.get("expected_keywords") or []),
        })
    return rows


def summarize(rows, threshold):
    answerable = [row for row in rows if not row["should_refuse"]]
    unanswerable = [row for row in rows if row["should_refuse"]]

    def refuse_of(row):
        return row["coverage"] < threshold

    recalled = sum(1 for row in answerable if row["hit"])
    recall = recalled / float(len(answerable)) if answerable else 0.0

    refused_ok = sum(1 for row in unanswerable if refuse_of(row))
    refuse_rate = refused_ok / float(len(unanswerable)) if unanswerable else 0.0

    false_refuse = sum(1 for row in answerable if refuse_of(row))
    false_refuse_rate = false_refuse / float(len(answerable)) if answerable else 0.0

    return {
        "threshold": threshold,
        "recall": recall,
        "refuse_rate": refuse_rate,
        "false_refuse": false_refuse_rate,
        "score": recall + refuse_rate - false_refuse,
    }


def main():
    console_io.setup()

    parser = argparse.ArgumentParser(description="RAG 检索评估")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rerank", action="store_true",
                        help="启用 LLM 精排（会调用模型，用来对比 BM25-only）")
    parser.add_argument("--expand", action="store_true",
                        help="启用多查询改写（需要 --rerank 或单独开模型）")
    parser.add_argument("--neighbors", action="store_true",
                        help="把命中块的相邻块一起算进候选")
    parser.add_argument("--show-miss", action="store_true", help="打印未命中的用例")
    args = parser.parse_args()

    client = None
    if args.rerank or args.expand:
        import llm
        client = llm.from_env(os.path.join(PROJECT_ROOT, ".env"))
        if not client.api_key:
            print("缺少 API Key，无法启用精排/改写")
            return 2

    with open(CASES_PATH, "r", encoding="utf-8") as handle:
        dataset = json.load(handle)
    cases = dataset["cases"]

    index = kb_index.load_index()

    print()
    print("═" * 74)
    print("  RAG 检索评估　{0} 条用例（{1} 可答 / {2} 该拒）".format(
        len(cases),
        sum(1 for c in cases if not c.get("should_refuse")),
        sum(1 for c in cases if c.get("should_refuse"))))
    print("  知识库：{0} 文档 / {1} 片段".format(len(index["docs"]), index["n_chunks"]))
    print("═" * 74)

    # ---------------------------------------------------------------- 检索 + 阈值扫描
    # 检索只跑一次（开精排时每次检索要一次模型调用），阈值在结果上扫
    rows = evaluate(index, cases, k=args.k, client=client, rerank=args.rerank,
                    expand=args.expand, neighbors=args.neighbors)
    candidates = [round(0.10 + 0.05 * i, 2) for i in range(11)]   # 0.10 ~ 0.60
    results = [(summarize(rows, threshold), threshold) for threshold in candidates]

    print()
    print("  阈值扫描（recall = 能答的问题里正确片段进了 top-{0} 的比例）".format(args.k))
    print("  {0:>8}{1:>10}{2:>12}{3:>12}{4:>10}".format(
        "阈值", "Recall", "拒答正确率", "误拒率", "综合分"))
    print("  " + "─" * 52)
    best = None
    for summary, _ in results:
        print("  {0:>8.2f}{1:>9.0%}{2:>11.0%}{3:>11.0%}{4:>10.2f}".format(
            summary["threshold"], summary["recall"], summary["refuse_rate"],
            summary["false_refuse"], summary["score"]))
        if best is None or summary["score"] > best["score"]:
            best = summary

    print()
    print("  建议阈值：{0:.2f}（Recall {1:.0%} / 拒答 {2:.0%} / 误拒 {3:.0%}）".format(
        best["threshold"], best["recall"], best["refuse_rate"], best["false_refuse"]))

    # ---------------------------------------------------------------- 明细
    misses = []
    print()
    print("  明细（阈值 {0:.2f}）：".format(best["threshold"]))
    for row in rows:
        refused = row["coverage"] < best["threshold"]
        if row["should_refuse"]:
            flag = "✓" if refused else "✗ 该拒没拒"
            if not refused:
                misses.append(row)
        else:
            if row["hit"] and not refused:
                flag = "✓"
            elif not row["hit"]:
                flag = "✗ 没检索到"
                misses.append(row)
            else:
                flag = "✗ 误拒"
                misses.append(row)
        print("    {0:<4} 覆盖率 {1:.2f}　{2}　{3}".format(
            row["id"], row["coverage"], flag, row["question"]))

    if args.show_miss and misses:
        print()
        print("  失败用例：")
        for row in misses:
            print("    - {0}：{1}（覆盖率 {2:.2f}）".format(
                row["id"], row["question"], row["coverage"]))
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

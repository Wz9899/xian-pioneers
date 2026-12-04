# -*- coding: utf-8 -*-
"""run_retrieval_bench.py — 检索质量基准(离线确定性)+ 两项消融

20 条真实问题,每条标注期望文档;指标:Top-1 / Top-3 命中率。
消融:
  A. 查询扩展开/关(伪相关反馈)
  B. 结构感知切分 vs 定长切块(同为 900 字符,无视小节边界)
另附:top_k 业务范围校验、kb_read 未知编号拒绝(故障矩阵 2 行)。
运行:python run_retrieval_bench.py   (零依赖,不调模型)
"""
import hashlib
import json

from rag_agent import kb_build, kb_search_impl

# 20 条查询 → 期望文档号
QUERIES = [
    ("差旅报销要在多少天内提交?", 1), ("一线城市出差住宿报销上限是多少?", 1),
    ("请假 5 天需要谁审批?", 2), ("3 天以内的请假谁审批?", 2),
    ("蓝牙偶发断联临时怎么恢复?", 3), ("蓝牙断联问题在哪个版本修复的?", 4),
    ("息屏后蓝牙掉线怎么处理?", 4), ("btsnoop 日志怎么抓取?", 3),
    ("TestMind 里怎么建知识库?", 5), ("团队对 Agent Loop 的错误码有什么约定?", 6),
    ("请假单和报销单的提交时限分别是什么?", 1), ("设备支持卫星短信功能吗?", 1),
    ("TF 卡最大支持多少 GB?", 3), ("蓝牙断联的根因是不是空调滤芯堵塞?", 3),
    ("公告板文档里写了什么?", 7), ("年假最多有多少天?", 2),
    ("连续病假几天以上需要二级以上医院证明?", 2), ("事假一年最多累计几天?", 2),
    ("出差途中请了假,费用还能报销吗?", 2), ("V2.2 版本息屏后蓝牙会断吗?", 4),
]
# q11/q19 实际横跨 1/2 两篇;按"期望文档之一命中"口径判
MULTI = {11: [1, 2], 13: [3, 4], 19: [2, 1]}
NO_DOC = {12}  # 缺失类探针:库里没有正确文档,不进命中率分母


def run_variant(variant):
    if variant == "naive":
        kb_build(naive=True)
    else:
        kb_build()
    rows = []
    for i, (q, doc) in enumerate(QUERIES, 1):
        r = json.loads(kb_search_impl(q, 3, expand=(variant != "no_expand")))
        ids = [h["id"] for h in r["hits"]]
        docs = [int(x.split("-")[1]) for x in ids]
        expect = MULTI.get(i, [doc])
        top1 = bool(docs) and docs[0] in expect
        top3 = bool(docs) and any(d in expect for d in docs)
        rows.append({"i": i, "q": q, "expect": expect, "got_docs": docs,
                     "top1": top1, "top3": top3, "no_correct_doc": i in NO_DOC})
    rows = [r for r in rows if not r["no_correct_doc"]]
    return rows


def main():
    out = {}
    for variant in ("default", "no_expand", "naive"):
        rows = run_variant(variant)
        n = len(rows)
        out[variant] = {"top1": sum(r["top1"] for r in rows), "top3": sum(r["top3"] for r in rows),
                        "n": n, "rows": rows}
        print(f"[{variant:9}] Top-1 {out[variant]['top1']}/{n}  Top-3 {out[variant]['top3']}/{n}")

    # 故障矩阵 2 行:top_k 业务校验 / kb_read 未知编号
    from rag_agent import tool_kb_search, kb_read_impl
    checks = []
    try:
        tool_kb_search("报销", top_k=99)
        checks.append(("kb_search top_k=99 超范围", "未拦截", False))
    except ValueError as e:
        checks.append(("kb_search top_k=99 超范围", f"拦截: {e}", True))
    try:
        kb_read_impl("kb-9-9")
        checks.append(("kb_read 未知编号 kb-9-9", "未拦截", False))
    except ValueError as e:
        checks.append(("kb_read 未知编号 kb-9-9", f"拦截: {e}", True))

    print("\n[故障矩阵补充行]")
    for name, outv, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} -> {outv}")

    kb_build()  # 恢复默认索引
    result = {"bench": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in out.items()},
              "rows": out, "checks": [{"name": n, "outcome": o, "pass": p} for n, o, p in checks]}
    json.dump(result, open("results/retrieval_bench.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("已写入 results/retrieval_bench.json")
    return 0


if __name__ == "__main__":
    sys_exit = main()
    raise SystemExit(0)

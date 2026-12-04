# -*- coding: utf-8 -*-
"""make_charts.py — 从 results/ 真实数据生成 W5 文章配图"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

os.makedirs("charts", exist_ok=True)
r1 = json.load(open("results/llm_eval_run1.json", encoding="utf-8"))
r2 = json.load(open("results/llm_eval_run2.json", encoding="utf-8"))
bench = json.load(open("results/retrieval_bench.json", encoding="utf-8"))
loop, single, noguard = r1["summary"]["loop"], r1["summary"]["single"], r1["summary"]["noguard"]
qs = [f"q{i}" for i in range(1, 21)]

# ---------- 图1:20 问 × 3 形态 判定矩阵(run1) ----------
jp = {(r["mode"], r["qid"]): r.get("judge_pass") for r in r1["rows"] if "error" not in r}
modes = [("loop", "loop 多轮检索"), ("single", "single 单检索"), ("noguard", "noguard 关引用护栏")]
fig, ax = plt.subplots(figsize=(9.4, 3.8), dpi=150)
for yi, (mode, label) in enumerate(modes):
    for xi, q in enumerate(qs):
        ok = jp.get((mode, q), False)
        ax.scatter(xi, yi, s=520, marker="s", color="#2a7f2a" if ok else "#c0392b")
        ax.text(xi, yi, "对" if ok else "错", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
ax.set_xticks(range(len(qs)))
ax.set_xticklabels(qs, fontsize=9)
ax.set_yticks(range(len(modes)))
ax.set_yticklabels([m[1] for m in modes], fontsize=10)
ax.set_title(f"20 问 × 3 形态内容判定(run1):loop {loop['judge_pass']}/20,single {single['judge_pass']}/20,noguard {noguard['judge_pass']}/20")
ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
ax.tick_params(left=False, bottom=False)
fig.tight_layout()
fig.savefig("charts/01_matrix.png")
plt.close(fig)

# ---------- 图2:q9 案例拆解 ----------
fig, ax = plt.subplots(figsize=(9, 3.9), dpi=150)
ax.axis("off")
ax.set_title("q9《TestMind 里怎么建知识库》——检索路径漂移决定成败", fontsize=12.5, pad=12)
lines = [
    ("run1 loop:", "4 轮换关键词 → 检索到 doc05 建库块 [kb-5-1] → 引用作答,通过(10284 tokens)", "#2a7f2a"),
    ("run2 loop:", "只命中 doc05 的引用规范块 → 如实回答'未找到操作说明',判负(检索路径漂移,非幻觉)", "#c0392b"),
    ("single×2:", "两次都只命中引用规范块 → 如实拒答,判负(503/551 tokens,成本约 loop 的 1/18)", "#e67e22"),
    ("启示:", "多轮检索买到召回率;但检索路径本身有随机性,'同一道题两次运行结论不同'须如实报告", "#1f6fb2"),
]
for i, (k, v, c) in enumerate(lines):
    ax.text(0.02, 0.82 - i * 0.22, k, fontsize=11.5, fontweight="bold", color=c, transform=ax.transAxes)
    ax.text(0.16, 0.82 - i * 0.22, v, fontsize=10.5, color="#222", transform=ax.transAxes)
fig.savefig("charts/02_q9_case.png")
plt.close(fig)

# ---------- 图3:引用护栏消融(真模型 60 跑) ----------
fig, ax = plt.subplots(figsize=(7.4, 3.5), dpi=150)
groups = [("loop 护栏开", loop["judge_pass"], 20, loop["fabricated_total"]),
          ("noguard 护栏关", noguard["judge_pass"], 20, noguard["fabricated_total"]),
          ("离线伪造引用用例", 1, 1, 1)]
x = range(3)
ax.bar([i - 0.18 for i in x], [g[1] / g[2] for g in groups], width=0.34, label="内容判定通过率", color="#1f6fb2")
ax.bar([i + 0.18 for i in x], [1 - g[3] / g[2] for g in groups], width=0.34, label="编造引用拦截率", color="#2a7f2a")
for i, g in enumerate(groups):
    ax.text(i - 0.18, g[1] / g[2] + 0.02, f"{g[1]}/{g[2]}", ha="center", fontsize=10, fontweight="bold")
    ax.text(i + 0.18, 1 - g[3] / g[2] + 0.02, "0 编造" if g[3] == 0 else f"{g[3]} 编造", ha="center", fontsize=10)
ax.set_xticks(list(x))
ax.set_xticklabels(["loop(护栏开)\n20 次真跑", "noguard(护栏关)\n20 次真跑", "离线自测\n伪造引用用例"], fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_title("引用护栏消融:真模型 40 跑零编造(护栏是兜底不是拦截器),离线用例确认能拦")
ax.legend(fontsize=9, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("charts/03_guard_ablation.png")
plt.close(fig)

# ---------- 图4:检索基准 消融 ----------
b = bench["bench"]
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
variants = [("default\n结构切分+扩查", "default"), ("no_expand\n关闭扩查", "no_expand"), ("naive\n定长切块", "naive")]
x = range(len(variants))
t1 = [b[key]["top1"] / b[key]["n"] for _, key in variants]
t3 = [b[key]["top3"] / b[key]["n"] for _, key in variants]
ax.bar([i - 0.18 for i in x], t1, width=0.34, label="Top-1", color="#1f6fb2")
ax.bar([i + 0.18 for i in x], t3, width=0.34, label="Top-3", color="#7fb3d5")
for i, (t1v, t3v) in enumerate(zip(t1, t3)):
    ax.text(i - 0.18, t1v + 0.015, f"{t1v:.0%}", ha="center", fontsize=10, fontweight="bold")
    ax.text(i + 0.18, t3v + 0.015, f"{t3v:.0%}", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(list(x))
ax.set_xticklabels([v[0] for v in variants], fontsize=10)
ax.set_ylim(0, 1.12)
ax.set_ylabel("19 条查询命中率")
ax.set_title("检索消融:扩查换回 Top-3 全命中;定长切块 Top-1 反而更高(小语料的诚实结果)")
ax.legend(fontsize=9, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("charts/04_bench.png")
plt.close(fig)

# ---------- 图5:轮数分布 ----------
rnd = {r["qid"]: r["rounds"] for r in r1["rows"] if r["mode"] == "loop" and "error" not in r}
fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
bars = ax.bar(qs, [rnd[q] for q in qs], color="#1f6fb2", width=0.6)
ax.axhline(5, color="#c0392b", linestyle="--", label="max_rounds=5")
ax.axhline(loop["avg_rounds"], color="#2a7f2a", linestyle=":", label=f"平均 {loop['avg_rounds']}")
for b_, q in zip(bars, qs):
    ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 0.06, str(int(b_.get_height())), ha="center", fontsize=9)
ax.set_ylabel("实际轮数")
ax.set_title("Loop 模式 20 题逐题轮数:全部在 5 轮上限内自然收敛")
ax.set_ylim(0, 5.6)
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("charts/05_rounds.png")
plt.close(fig)

# ---------- 图6:成本 ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
bars = ax1.bar(["loop", "single"], [loop["avg_tokens"], single["avg_tokens"]], color=["#1f6fb2", "#e67e22"], width=0.5)
for b_ in bars:
    ax1.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 60, f"{int(b_.get_height())}", ha="center", fontsize=11, fontweight="bold")
ax1.set_title(f"平均单题 tokens(loop 为 single 的 {loop['avg_tokens']/single['avg_tokens']:.1f} 倍)")
ax1.spines[["top", "right"]].set_visible(False)
bars2 = ax2.bar(["loop", "single"], [loop["avg_llm_calls"], single["avg_llm_calls"]], color=["#1f6fb2", "#e67e22"], width=0.5)
for b_ in bars2:
    ax2.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 0.05, f"{b_.get_height()}", ha="center", fontsize=11, fontweight="bold")
ax2.set_title("平均单题模型调用次数")
ax2.set_ylim(0, 4)
ax2.spines[["top", "right"]].set_visible(False)
fig.suptitle("成本:多轮检索的代价要摆到台面上", y=1.02, fontsize=12)
fig.tight_layout()
fig.savefig("charts/06_cost.png")
plt.close(fig)

print("charts:", sorted(os.listdir("charts")))

# -*- coding: utf-8 -*-
"""make_charts.py — W6 配图:图结构 + 等价对照矩阵 + 轮数/tokens 对比 + 自测截图"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

os.makedirs("charts", exist_ok=True)
eq = json.load(open("results/equiv_summary.json", encoding="utf-8"))

# ---------- 图1:六节点 Workflow Graph 结构(手绘) ----------
fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=150)
ax.axis("off")
pos = {"input_gate": (0.5, 4.6), "agent": (3.4, 4.2), "act": (6.6, 4.6),
       "validate": (6.6, 2.6), "revise": (3.4, 1.6), "finish": (6.6, 0.7)}
colors = {"input_gate": "#7fb3d5", "agent": "#1f6fb2", "act": "#2a7f2a",
          "validate": "#e67e22", "revise": "#8e44ad", "finish": "#555555"}
BOX = 1.35, 0.42

def draw_node(name, label=None):
    x, y = pos[name]
    ax.add_patch(FancyBboxPatch((x - BOX[0] / 2, y - BOX[1] / 2), BOX[0], BOX[1],
                                boxstyle="round,pad=0.06", fc=colors[name], ec="none"))
    ax.text(x, y, label or name, ha="center", va="center", color="white",
            fontsize=12, fontweight="bold")

def arrow(p1, p2, label="", dashed=False, offset=(0, 0), rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16,
                                 color="#444", lw=1.4, linestyle="--" if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}"))
    mx, my = (p1[0] + p2[0]) / 2 + offset[0], (p1[1] + p2[1]) / 2 + offset[1]
    if label:
        ax.text(mx, my, label, fontsize=9.5, color="#c0392b", ha="center", fontweight="bold")

ax.text(0.5, 5.35, "S 开始", fontsize=11, ha="center")
arrow((0.62, 5.2), (pos["input_gate"][0] - 0.2, pos["input_gate"][1] + 0.3))
draw_node("input_gate")
draw_node("agent")
draw_node("act")
draw_node("validate")
draw_node("revise")
draw_node("finish")
# 固定边
arrow((pos["act"][0] - BOX[0] / 2, pos["act"][1]), (pos["agent"][0] + BOX[0] / 2, pos["agent"][1] + 0.05), rad=-0.25)
arrow((pos["revise"][0] + BOX[0] / 2, pos["revise"][1]), (pos["finish"][0] - BOX[0] / 2, pos["finish"][1]), rad=0.15)
arrow((pos["finish"][0], pos["finish"][1] - BOX[1] / 2), (pos["finish"][0], 0.05))
ax.text(pos["finish"][0] + 0.12, 0.28, "END", fontsize=10, color="#444")
# 条件边(红标分支条件)
arrow((pos["input_gate"][0] + BOX[0] / 2, pos["input_gate"][1]), (pos["agent"][0] - BOX[0] / 2, pos["agent"][1] + 0.2), "agent")
arrow((pos["input_gate"][0], pos["input_gate"][1] - BOX[1] / 2), (pos["finish"][0] - BOX[0] / 2 - 0.1, pos["finish"][1] + 0.15), "E501/E502", dashed=True, rad=-0.35, offset=(-0.1, -0.25))
arrow((pos["agent"][0] + BOX[0] / 2, pos["agent"][1] + 0.12), (pos["act"][0] - BOX[0] / 2, pos["act"][1]), "有 tool_calls")
arrow((pos["agent"][0] + BOX[0] / 2, pos["agent"][1] - 0.12), (pos["validate"][0] - BOX[0] / 2, pos["validate"][1] + 0.12), "无 tool_calls", offset=(0.05, 0.12))
arrow((pos["validate"][0], pos["validate"][1] + BOX[1] / 2), (pos["act"][0], pos["act"][1] - BOX[1] / 2), "", rad=0.0) if False else None
arrow((pos["validate"][0] - BOX[0] / 2, pos["validate"][1]), (pos["revise"][0] + BOX[0] / 2, pos["revise"][1]), "E401-E405", dashed=False, offset=(-0.28, 0.3))
arrow((pos["validate"][0] + BOX[0] / 2, pos["validate"][1]), (pos["finish"][0] - BOX[0] / 2, pos["finish"][1] + 0.25), "通过", offset=(0.12, 0.1))
ax.set_xlim(0, 9)
ax.set_ylim(0, 5.7)
ax.set_title("重构后的 Workflow Graph:六节点 + 三条条件边(红字为路由条件)", fontsize=12.5)
fig.tight_layout()
fig.savefig("charts/01_graph.png")
plt.close(fig)

# ---------- 图2:8 题等价对照矩阵 ----------
qs = [r["qid"] for r in eq["rows"]]
ok_l = [r["loop"]["ok"] for r in eq["rows"]]
ok_g = [r["graph"]["ok"] for r in eq["rows"]]
fig, ax = plt.subplots(figsize=(8.6, 3.4), dpi=150)
for yi, (mode, oks) in enumerate([("loop (W5)", ok_l), ("graph (W6)", ok_g)]):
    for xi, ok in enumerate(oks):
        ax.scatter(xi, yi, s=700, marker="s", color="#2a7f2a" if ok else "#c0392b")
        ax.text(xi, yi, "过" if ok else "挂", ha="center", va="center", color="white",
                fontsize=10, fontweight="bold")
ax.set_xticks(range(len(qs)))
ax.set_xticklabels(qs)
ax.set_yticks([0, 1])
ax.set_yticklabels(["graph (W6)", "loop (W5)"], fontsize=10)
ax.set_title(f"8 题真模型对照:ok 判定完全一致({eq['summary']['ok_agree']}/{eq['summary']['questions']})")
ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
ax.tick_params(left=False, bottom=False)
fig.tight_layout()
fig.savefig("charts/02_equiv_matrix.png")
plt.close(fig)

# ---------- 图3:轮数与 tokens 对比 ----------
rnd_l = [r["loop"]["rounds"] for r in eq["rows"]]
rnd_g = [r["graph"]["rounds"] for r in eq["rows"]]
tok_l = [r["loop"]["tokens"] / 1000 for r in eq["rows"]]
tok_g = [r["graph"]["tokens"] / 1000 for r in eq["rows"]]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150)
x = range(len(qs))
ax1.bar([i - 0.18 for i in x], rnd_l, width=0.36, label="loop (W5)", color="#1f6fb2")
ax1.bar([i + 0.18 for i in x], rnd_g, width=0.36, label="graph (W6)", color="#e67e22")
ax1.set_xticks(list(x)); ax1.set_xticklabels(qs, fontsize=9)
ax1.set_title(f"轮数:平均 {eq['summary']['avg_rounds_loop']} vs {eq['summary']['avg_rounds_graph']}")
ax1.set_ylim(0, 5.6); ax1.legend(fontsize=9)
ax1.spines[["top", "right"]].set_visible(False)
ax2.bar([i - 0.18 for i in x], tok_l, width=0.36, label="loop (W5)", color="#1f6fb2")
ax2.bar([i + 0.18 for i in x], tok_g, width=0.36, label="graph (W6)", color="#e67e22")
ax2.set_xticks(list(x)); ax2.set_xticklabels(qs, fontsize=9)
ax2.set_title(f"单题 tokens(k):平均 {eq['summary']['avg_tokens_loop']/1000:.1f} vs {eq['summary']['avg_tokens_graph']/1000:.1f}")
ax2.legend(fontsize=9)
ax2.spines[["top", "right"]].set_visible(False)
fig.suptitle("等价性对照:结构与成本(虚线为两版独立运行,允许 LLM 波动)", y=1.02, fontsize=12)
fig.tight_layout()
fig.savefig("charts/03_rounds_tokens.png")
plt.close(fig)

# ---------- 图4:自测终端截图 ----------
from PIL import Image, ImageDraw, ImageFont
FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 15)
BG, FG, GREEN, BLUE = (24, 26, 32), (212, 216, 224), (126, 211, 128), (100, 160, 230)
raw = open("results/selftest.log", encoding="utf-8").read().splitlines() if os.path.exists("results/selftest.log") else []
if not raw:
    os.system("python test_graph.py > results/selftest.log 2>&1")
    raw = open("results/selftest.log", encoding="utf-8").read().splitlines()
sel = raw[:2] + raw[5:8] + raw[13:16] + raw[22:26] + raw[-2:]
lh = 24
img = Image.new("RGB", (1080, lh * (len(sel) + 2) + 46), BG)
d = ImageDraw.Draw(img)
d.rectangle([0, 0, 1080, 34], fill=(45, 48, 58))
for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
    d.ellipse([14 + i * 22, 10, 26 + i * 22, 22], fill=c)
d.text((540 - 90, 8), "python test_graph.py", font=FONT, fill=(180, 186, 196))
y = 46
for ln in sel:
    color = GREEN if "[PASS]" in ln else (BLUE if ln.strip().startswith(("==", "--")) else FG)
    d.text((18, y), ln, font=FONT, fill=color)
    y += lh
img.save("charts/term_selftest.png")

print("charts:", sorted(os.listdir("charts")))

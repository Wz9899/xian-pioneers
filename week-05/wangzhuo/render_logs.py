# -*- coding: utf-8 -*-
"""render_logs.py — 把 results/ 真实日志渲染成终端样式图片"""
import os

from PIL import Image, ImageDraw, ImageFont

os.makedirs("charts", exist_ok=True)
FONT = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 15)
FONT_B = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 15)
BG, FG, GREEN, YELLOW, BLUE = (24, 26, 32), (212, 216, 224), (126, 211, 128), (230, 200, 110), (100, 160, 230)


def render(lines, out, title, width=1050):
    lh = 24
    img = Image.new("RGB", (width, lh * (len(lines) + 2) + 46), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 34], fill=(45, 48, 58))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([14 + i * 22, 10, 26 + i * 22, 22], fill=c)
    d.text((width // 2 - 170, 8), title, font=FONT, fill=(180, 186, 196))
    y = 46
    for ln, color in lines:
        d.text((18, y), ln, font=FONT, fill=color)
        y += lh
    img.save(out)


def colorize(line):
    if line.strip().startswith(("==", "--")):
        return BLUE
    if "[PASS]" in line:
        return GREEN
    if "FAIL" in line:
        return (235, 110, 100)
    if line.strip().startswith(("[round", "[stats]", "[trace]", "[kb")) or "调用工具" in line or "校验" in line:
        return YELLOW
    return FG


# 1. 自测
raw = open("results/selftest.log", encoding="utf-8").read().splitlines()
sel = raw[:2] + raw[45:55] + raw[-3:]
render([(l, colorize(l)) for l in sel], "charts/term_selftest.png", "python rag_agent.py --selftest")

# 2. 无 Key 抽取式问答
raw = open("results/offline_demo.txt", encoding="utf-8").read().splitlines()
render([(l, colorize(l)) for l in raw], "charts/term_offline.png", 'python rag_agent.py --ask "..." --offline', width=1150)

# 3. 多文档拼接真跑(q11)
raw = open("results/real_run_q11.log", encoding="utf-8").read().splitlines()
render([(l, colorize(l)) for l in raw], "charts/term_q11.png",
       'python rag_agent.py --ask "请假单和报销单的提交时限分别是什么?"', width=1150)

print("done:", [f for f in sorted(os.listdir("charts")) if f.startswith("term_")])

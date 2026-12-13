# -*- coding: utf-8 -*-
"""kb_chunker.py — 把 Markdown 切成可检索的块。

三个关键决定（都是踩坑后定的）：

1. **按标题 → 段落 → 合并**，不按固定字数硬切。否则表格、代码块会被拦腰截断，
   「这段在哪个标题下」这个语义也会丢。
2. **代码块单独成块**（≥ 400 字）。以前代码块跟着正文混在一起，
   问「某个函数怎么写」时，被前后文稀释得搜不到。
3. **支持 frontmatter 的 `visibility`**：`visibility: private` 的文档不进索引，
   这是团队知识库最基本的权限粒度。

每块保留 path / heading / 行号——这是后面做「引用」的基础。
"""
import os
import re

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE = "```"

# 超过这个长度的代码块单独成块
CODE_MIN_CHARS = 400


class Chunk(dict):
    """用 dict 存，方便直接 JSON 序列化。"""


def _heading(line):
    match = HEADING_RE.match(line)
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip()


def _frontmatter(lines):
    """解析文件头部的 --- ... ---，返回 (meta, 结束行号)。"""
    if not lines or lines[0].strip() != "---":
        return {}, 0
    for index in range(1, min(len(lines), 60)):
        if lines[index].strip() == "---":
            meta = {}
            for line in lines[1:index]:
                if ":" not in line:
                    continue
                key, _, value = line.partition(":")
                meta[key.strip().lower()] = value.strip().strip('"').strip("'")
            return meta, index
    return {}, 0


def _split_sections(lines, start=0):
    """按标题切成 section：[(heading_path, start_idx, end_idx)]。"""
    sections = []
    stack = []                # [(level, title)]
    current_titles = []
    section_start = start

    for index, line in enumerate(lines):
        if index < start:
            continue
        found = _heading(line)
        if not found:
            continue
        if index > section_start or current_titles:
            sections.append((list(current_titles), section_start, index))
        level, title = found
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        current_titles = [item[1] for item in stack]
        section_start = index

    if section_start < len(lines):
        sections.append((list(current_titles), section_start, len(lines)))
    return [item for item in sections if any(l.strip() for l in lines[item[1]:item[2]])]


def _blocks(lines, start, end):
    """把 section 切成「块」，代码块整体保留。返回 [(s, e, is_code)]。"""
    blocks = []
    index = start
    while index < end:
        if not lines[index].strip():
            index += 1
            continue
        block_start = index
        is_code = lines[index].lstrip().startswith(FENCE)
        if is_code:
            index += 1
            while index < end and not lines[index].lstrip().startswith(FENCE):
                index += 1
            index = min(index + 1, end)          # 吃掉结尾围栏
        else:
            while index < end and lines[index].strip():
                index += 1
        blocks.append((block_start, index, is_code))
    return blocks


def _pack(lines, blocks, target=600, overlap_chars=160):
    """合并段落块；代码块够长就独占一块。"""
    chunks = []
    current = []
    size = 0

    for block in blocks:
        block_size = len("\n".join(lines[block[0]:block[1]]))
        is_code = block[2]

        # 大代码块 / 超大块：独占
        if block_size >= target * 1.6 or (is_code and block_size >= CODE_MIN_CHARS):
            if current:
                chunks.append(current)
                current, size = [], 0
            chunks.append([block])
            continue

        if size + block_size > target and current:
            chunks.append(current)
            tail = current[-1]
            tail_size = len("\n".join(lines[tail[0]:tail[1]]))
            if tail_size <= overlap_chars:
                current = [tail]
                size = tail_size
            else:
                current, size = [], 0

        current.append(block)
        size += block_size

    if current:
        chunks.append(current)
    return chunks


def chunk_text(text, path="", target=600):
    """返回 (chunks, meta)。meta 来自 frontmatter。"""
    lines = text.splitlines()
    meta, fm_end = _frontmatter(lines)
    result = []

    for heading_path, start, end in _split_sections(lines, start=fm_end):
        blocks = _blocks(lines, start, end)
        if not blocks:
            continue
        for group in _pack(lines, blocks, target=target):
            body_start = group[0][0]
            body_end = group[-1][1]
            body = "\n".join(lines[body_start:body_end]).strip()
            if not body:
                continue
            if len(body) < 80 and all(l.startswith("#") for l in body.splitlines()):
                continue
            is_code = len(group) == 1 and group[0][2]
            result.append(Chunk({
                "id": "{0}#{1}".format(path, len(result)),
                "path": path,
                "heading": " › ".join(heading_path) or "（无标题）",
                "start_line": body_start + 1,
                "end_line": body_end,
                "kind": "code" if is_code else "text",
                "text": body,
            }))
    return result, meta


def chunk_file(abs_path, root):
    """读文件并切片，返回 (chunks, meta)，path 存相对路径。

    用 utf-8-sig 读：Windows 上很多编辑器会写 BOM，
    带 BOM 时首行不是 `---`，frontmatter 就解析不出来。
    """
    with open(abs_path, "r", encoding="utf-8-sig", errors="replace") as handle:
        text = handle.read()
    rel = os.path.relpath(abs_path, root).replace("\\", "/")
    return chunk_text(text, rel)


if __name__ == "__main__":
    from paths import PROJECT_ROOT

    sample = os.path.join(PROJECT_ROOT, "docs", "第四周任务提交.md")
    items, meta = chunk_file(sample, PROJECT_ROOT)
    code = [c for c in items if c["kind"] == "code"]
    print("块数：{0}（其中代码块 {1}）　meta={2}".format(len(items), len(code), meta))
    for item in code[:2]:
        print("-" * 60)
        print(item["id"], item["start_line"], "-", item["end_line"])
        print(item["text"][:120].replace("\n", " "))

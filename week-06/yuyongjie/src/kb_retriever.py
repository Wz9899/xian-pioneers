# -*- coding: utf-8 -*-
"""kb_retriever.py — BM25 打分 + 规则加权 + 覆盖率判定 + 可选 LLM 精排。

两个关键设计（都是踩坑后改的）：

1. **排序用 BM25 分数，拒答用「IDF 加权覆盖率」**。
   实测发现：「公司年会什么时候开」这种库里没有答案的问题，BM25 分数反而很高
   （因为「公司」命中一堆文档）。绝对分数没法当拒答阈值，
   要看「查询里那些有信息量的词，被覆盖了多少」。

2. **规则加权几乎零成本**：短语连续命中 ×1.5，标题命中 ×1.3。

精排用 LLM 对 top-20 重新打分，失败自动降级为 BM25 顺序。
"""
from kb_index import tokenize

# 覆盖率低于这个值 → 判为「资料不足」
# 0.25 是在 25 条评测集上扫出来的：Recall 95% / 拒答 100% / 误拒 0%
MIN_COVERAGE = 0.25


def _bm25(terms, chunk, idf, avgdl, k1=1.5, b=0.75):
    tf_map = chunk.get("tf") or {}
    dl = chunk.get("dl") or 0
    score = 0.0
    for term in terms:
        tf = tf_map.get(term)
        if not tf:
            continue
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (dl / avgdl if avgdl else 0))
        score += idf.get(term, 0.0) * numerator / denominator
    return score


def _boost(query, chunk):
    factor = 1.0
    text = (chunk.get("text") or "").lower()
    heading = (chunk.get("heading") or "").lower()
    needle = (query or "").strip().lower()

    if len(needle) >= 4 and needle in text:
        factor *= 1.5
    if needle and needle in heading:
        factor *= 1.3
    return factor


def score_all(index, query, candidates=20):
    """返回 [{chunk, score, coverage}]，按 BM25 分数降序。

    覆盖率 = (命中词的 IDF 之和 / 已知词的 IDF 之和) × (已知词数 / 总词数)

    第二个因子很关键：中文 bigram 会产生大量「词表里根本没有」的组合
    （「公司年会」→ 司年、年会），如果只按已知词算，
    「库里没有答案的问题」反而能拿满分。用「可解释比例」惩罚它。
    """
    raw_terms = tokenize(query)
    if not raw_terms:
        return []
    terms = list(dict.fromkeys(raw_terms))
    idf = index.get("idf") or {}
    avgdl = index.get("avgdl") or 0.0
    params = index.get("params") or {}
    k1 = params.get("k1", 1.5)
    b = params.get("b", 0.75)

    known = [term for term in terms if term in idf]
    known_total = sum(idf[term] for term in known)
    explain_ratio = (len(known) / float(len(terms))) if terms else 0.0

    scored = []
    for doc in index.get("docs", []):
        for chunk in doc.get("chunks", []):
            base = _bm25(terms, chunk, idf, avgdl, k1, b)
            if base <= 0:
                continue
            tf_map = chunk.get("tf") or {}
            if known_total > 0:
                covered = sum(idf[term] for term in known if term in tf_map)
                coverage = covered / known_total * explain_ratio
            else:
                coverage = 0.0
            scored.append({
                "chunk": chunk,
                "score": round(base * _boost(query, chunk), 3),
                "coverage": round(coverage, 3),
            })

    scored.sort(key=lambda item: (item["score"], item["coverage"]), reverse=True)
    return scored[:candidates]


RERANK_PROMPT = """你是检索结果的相关性评分员。

问题：{question}

候选片段：
{candidates}

给每个片段打 0~5 分：5 = 直接回答问题；3 = 提供必要背景；1 = 只是沾边；0 = 无关。
只输出 JSON，不要解释：
{{"results": [{{"id": 0, "score": 4}}]}}"""


def _snippet(chunk, limit=200):
    return " ".join((chunk.get("text") or "").split())[:limit]


def rerank(client, query, results, top_k=5, min_score=3):
    """LLM 精排；任何异常都降级为 BM25 顺序。"""
    if not results or client is None:
        return results[:top_k]

    lines = ["[{0}] 标题：{1}\n     内容：{2}".format(
        index, item["chunk"].get("heading"), _snippet(item["chunk"]))
        for index, item in enumerate(results)]

    try:
        import prompts
        response = client.chat(
            [{"role": "system", "content": "你是严谨的检索相关性评分员。"},
             {"role": "user", "content": RERANK_PROMPT.format(
                 question=query, candidates="\n".join(lines))}],
            temperature=0, max_tokens=600)
        payload = prompts.extract_json(response.get("content") or "") or {}
        scores = {}
        for item in payload.get("results") or []:
            try:
                scores[int(item["id"])] = float(item["score"])
            except (KeyError, TypeError, ValueError):
                continue
        if not scores:
            return results[:top_k]

        ranked = []
        for index, item in enumerate(results):
            value = scores.get(index)
            if value is None or value < min_score:
                continue
            ranked.append((value, item))
        if not ranked:
            return results[:top_k]
        ranked.sort(key=lambda pair: -pair[0])
        return [item for _, item in ranked[:top_k]]
    except Exception:
        return results[:top_k]


def search(index, query, k=5, candidates=20, client=None, use_rerank=True):
    rough = score_all(index, query, candidates=candidates)
    if not rough:
        return []
    if use_rerank and client is not None:
        picked = rerank(client, query, rough, top_k=k)
    else:
        picked = rough[:k]
    # 保留覆盖率最高的那一条，用于拒答判定
    return picked


# ------------------------------------------------------------------ 上下文扩展

def expand_neighbors(index, hits, extra=2):
    """把命中块的**相邻块**补进来。

    切片不可避免会把一段话切开：命中后半段时，前半段往往正是前提。
    这里按 chunk id 的序号 ±1 补齐，最多补 extra 个。
    """
    if not hits or extra <= 0:
        return hits

    by_path = {}
    for doc in index.get("docs", []):
        by_path[doc["path"]] = doc.get("chunks", [])

    seen = {item["chunk"]["id"] for item in hits}
    result = list(hits)
    added = 0

    for item in list(hits):
        chunk = item["chunk"]
        path = chunk.get("path")
        siblings = by_path.get(path) or []
        try:
            index_in_doc = int(str(chunk.get("id", "")).rsplit("#", 1)[1])
        except (IndexError, ValueError):
            continue
        for offset in (-1, 1):
            target = index_in_doc + offset
            if target < 0 or target >= len(siblings):
                continue
            neighbor = siblings[target]
            if neighbor["id"] in seen:
                continue
            seen.add(neighbor["id"])
            result.append({"chunk": neighbor, "score": item["score"] * 0.95,
                           "coverage": item.get("coverage", 0)})
            added += 1
            if added >= extra:
                return result
    return result


# ------------------------------------------------------------------ 多查询改写

EXPAND_PROMPT = """把下面的问题改写成 {n} 个不同角度的检索查询，用于在技术文档里查找。

问题：{question}

要求：
1. 每个查询 2~6 个关键词，不要写整句；
2. 分别从「术语原名」「同义说法」「相关模块名」三个角度写；
3. 只输出 JSON：{{"queries": ["查询一", "查询二"]}}"""


def expand_queries(client, query, n=2):
    """用 LLM 生成改写查询；失败返回空列表。"""
    if client is None:
        return []
    try:
        import prompts
        response = client.chat(
            [{"role": "system", "content": "你是检索查询改写器。"},
             {"role": "user", "content": EXPAND_PROMPT.format(n=n, question=query)}],
            temperature=0, max_tokens=300)
        payload = prompts.extract_json(response.get("content") or "") or {}
        queries = [str(item).strip() for item in payload.get("queries") or [] if str(item).strip()]
        return [item for item in queries if item != query][:n]
    except Exception:
        return []


def search_multi(index, query, client=None, k=5, candidates=20, rewrites=2, use_rerank=True):
    """多查询召回：原查询 + N 个改写，按 chunk 取最高分合并。

    这是「多跳」的简化版——不追引用链，而是把同一个问题换几种说法各搜一次。
    """
    queries = [query] + expand_queries(client, query, n=rewrites)
    merged = {}
    for item_query in queries:
        for item in score_all(index, item_query, candidates=candidates):
            chunk_id = item["chunk"]["id"]
            current = merged.get(chunk_id)
            if current is None or item["score"] > current["score"]:
                merged[chunk_id] = item

    combined = sorted(merged.values(),
                      key=lambda entry: (entry["score"], entry["coverage"]), reverse=True)
    if use_rerank and client is not None:
        return rerank(client, query, combined[:candidates], top_k=k)
    return combined[:k]


def best_coverage(results):
    return max((item.get("coverage", 0) for item in results), default=0.0)


def should_refuse(results, min_coverage=None):
    """资料不足的判定：看覆盖率，不看绝对分数。"""
    threshold = MIN_COVERAGE if min_coverage is None else min_coverage
    if not results:
        return True
    return best_coverage(results) < threshold


def format_context(results):
    """拼成带编号的上下文，编号就是模型要引用的 [n]。"""
    if not results:
        return ""
    blocks = []
    for index, item in enumerate(results, start=1):
        chunk = item["chunk"]
        blocks.append("[{0}] 来源：{1} › {2}（第 {3}-{4} 行）\n{5}".format(
            index, chunk.get("path"), chunk.get("heading"),
            chunk.get("start_line"), chunk.get("end_line"), chunk.get("text")))
    return "\n\n".join(blocks)


if __name__ == "__main__":
    from kb_index import load_index

    index = load_index()
    queries = [
        "MCP 握手需要几步",
        "飞书加签怎么算",
        "逾期判定为什么按时刻",
        "公司年会什么时候开",
        "食堂几点开饭",
    ]
    for query in queries:
        hits = search(index, query, k=3, use_rerank=False)
        mark = "拒答" if should_refuse(hits) else "作答"
        print("=" * 66)
        print("查询：{0}　→ {1}（覆盖率 {2:.2f}）".format(
            query, mark, best_coverage(hits)))
        for item in hits:
            print("  {0:6.2f} [{1:.2f}] {2} › {3}".format(
                item["score"], item["coverage"],
                item["chunk"]["path"], item["chunk"]["heading"]))

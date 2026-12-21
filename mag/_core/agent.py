#!/usr/bin/env python3
"""The document agent: prompt, tool schemas, tool-call parsing, episodes and reward.

The model answers with <answer>...</answer><evidence>F000123#2; ...</evidence>.
Reward mixes answer match and cited evidence, minus a small cost per tool call.

Runs on the GPU server, with env.py serving tools:
    CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python experiments/agent/agent.py eval \
        --model Qwen/Qwen3.5-4B --questions data/agent/questions_dev.jsonl --limit 50
"""

import argparse
import json
import os
import pathlib
import re
import time
import unicodedata
import urllib.request

SERVER = os.environ.get("AGENT_SERVER", "http://127.0.0.1:8765")
MAX_TURNS = 8
FREE_CALLS = 4
CALL_COST = 0.02
# Speed shaping: each model turn beyond FREE_TURNS costs TURN_COST, so one turn with
# parallel calls beats several turns, and answering straight from search beats reading.
TURN_COST = float(os.environ.get("TURN_COST", "0"))
# ABSTAIN: reward for an honest "not found" answer, so guessing is no longer free.
# REPEAT_COST: penalty per search that nearly repeats an earlier query of the episode.
ABSTAIN = float(os.environ.get("ABSTAIN", "0"))
REPEAT_COST = float(os.environ.get("REPEAT_COST", "0"))
NOT_FOUND = re.compile(r"(未找到|没有找到|沒有找到|查不到|找不到|无法确定|無法確定|资料中没有|没有相关|未提及|未查到)")
FREE_TURNS = int(os.environ.get("FREE_TURNS", "2"))
# FULL_SNIPPETS=1 returns whole paragraphs from search, so a single-hop answer needs no read.
FULL_SNIPPETS = os.environ.get("FULL_SNIPPETS") == "1"
EVIDENCE_MODE = os.environ.get("EVIDENCE_MODE") == "1"  # reward a ranked evidence list (recall@2/5/10), no answer needed
EVIDENCE_WEIGHTS = [float(x) for x in os.environ.get("EVIDENCE_WEIGHTS", "0.5,0.3,0.2").split(",")]  # recall@2, @5, @10
SEARCH_K = int(os.environ.get("SEARCH_K", "0"))       # minimum results per search (0 = whatever the model asks)
PROMPT_EXTRA = os.environ.get("PROMPT_EXTRA", "")     # appended to the system prompt, e.g. for other languages
# RELATIONS=1 (with EVIDENCE_MODE, compact format): no answer. From the second turn on the model keeps a running
# <relations> chain (confirmed hops with their passages, open hops as "? " lines) before its tool calls, and ends with
# <relations>...</relations><evidence>...</evidence>; the reward still counts only the evidence ranking.
RELATIONS = os.environ.get("RELATIONS") == "1"
# HOPS_FILE: per-hop gold {"id", "hops": [{"q", "a", "w"}]} (hops_prep.py). Each confirmed relation line whose passage is
# not gold, or whose result does not match that passage's hop answer, costs RELATION_COST (at most 3 lines).
HOPS = {}
if os.environ.get("HOPS_FILE"):
    with open(os.environ["HOPS_FILE"], encoding="utf8") as _f:
        HOPS = {r["id"]: r["hops"] for r in map(json.loads, _f) if r["hops"]}
RELATION_COST = float(os.environ.get("RELATION_COST", "0"))
# CHAIN_BONUS: times the share of gold hops that have a correct confirmed line (no skipped hops). SEEN_BONUS: times the
# share of gold passages the searches returned. CALLS_PER_HOP: free calls grow with the gold hop count (at least FREE_CALLS).
CHAIN_BONUS = float(os.environ.get("CHAIN_BONUS", "0"))
SEEN_BONUS = float(os.environ.get("SEEN_BONUS", "0"))
CALLS_PER_HOP = float(os.environ.get("CALLS_PER_HOP", "0"))
JUDGE_CONTEXT = os.environ.get("JUDGE_CONTEXT") == "1"
# FINALIZE=1: an episode that used up its turns without a final answer gets one more turn that asks for it
FINALIZE = os.environ.get("FINALIZE") == "1"
FINAL_PROMPT = os.environ.get("FINAL_PROMPT", "检索轮数已用完。不要再检索，根据上面已经看到的段落，直接输出最终的 <relations> 和 "
                              "<evidence>：最多 10 个段落，最关键的证据放在最前。")
# resume (second pass): the top passages of the final ranking go back to the agent as a user turn
RESUME_CHARS = int(os.environ.get("RESUME_CHARS", "400"))
RESUME_PROMPT = os.environ.get("RESUME_PROMPT", "排序器从所有检索结果中挑出的最可能的证据段落如下：\n{passages}\n"
                               "对照问题逐跳检查关系链：每一跳都要有段落明确支撑。如果还有某一跳没找到证据，或者中间实体拿不准，"
                               "用该跳的实体名加关系换关键词继续检索；每一跳都确认后，输出最终的 <relations> 和 <evidence>。")
RELATIONS_BLOCK = re.compile(r"<relations>(.*?)</relations>", re.S)
CONFIRMED = re.compile(r"^(?!\s*\?)(.*?)→\s*(.+?)\s*\[\s*([A-Z]\d{6,7})\s*#\s*\d+\s*\]", re.M)
SLIM_CHARS = int(os.environ.get("SLIM_CHARS", "0"))  # with FULL_SNIPPETS: keep only the query-relevant part of long hits
TOOL_THREADS = int(os.environ.get("TOOL_THREADS", "1"))  # episodes whose tool calls run in parallel (a remote judge batches them)
SENTENCE = re.compile(r"[^。！？；!?;\n]*[。！？；!?;\n]?")

SYSTEM = """你是文档库检索助手。文档库里有大量文件（编号如 F000123 或 W000123，每个文件由若干段落组成）和若干数据表。
用工具查找信息后回答问题。规则：
1. 先用 search 找相关段落；需要上下文时用 read 读取文件；需要统计、筛选数字时先用 list_files 看表结构，再用 query_table 写 SQL。
2. 问题需要多步时，根据上一步查到的内容换关键词继续查。
3. 不要编造；查不到就如实说明。
4. 最后只输出：
<answer>简洁的答案</answer>
<evidence>支撑答案的段落，格式 文件编号#段落号，多个用分号分隔；来自数据表时写 表名</evidence>"""

# AGENT_FORMAT=compact swaps Qwen's XML tool calls for one short tag per call and drops
# the narration, which roughly halves the tokens an episode generates.
FORMAT = os.environ.get("AGENT_FORMAT", "qwen")

SYSTEM_COMPACT = """你是文档库检索助手。文档库里有大量文件（编号如 F000123 或 W000123，每个文件由若干段落组成）和若干数据表。
直接输出工具调用，不写说明，每轮最多 3 个：
<search>检索词</search> 检索最相关的 5 个段落；<search k=10>检索词</search> 取 10 个
<read>F000123</read> 读文件前 8 段；<read>F000123#3</read> 读第 3 段；<read>F000123#3-6</read> 读第 3 到 6 段
<list>关键词</list> 列出首段含关键词的文件，以及所有数据表的表名和列名
<sql>SELECT ...</sql> 对数据表执行 DuckDB 查询，最多返回 30 行，中文列名用双引号
多步问题根据查到的内容换关键词继续查；统计、筛选数字时先用 <list></list> 看表结构再写 SQL。不要编造，查不到就如实说明。
最后只输出：
<answer>简洁的答案</answer>
<evidence>支撑答案的段落，格式 文件编号#段落号，多个用分号分隔；来自数据表时写 表名</evidence>"""

TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "在全部文件中检索与查询最相关的段落，返回文件编号、段落号和片段。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "检索词或问题"},
            "k": {"type": "integer", "description": "返回条数，默认 5，最多 10"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read",
        "description": "读取某个文件从 start 开始的若干段落全文。",
        "parameters": {"type": "object", "properties": {
            "file": {"type": "string", "description": "文件编号，如 F000123"},
            "start": {"type": "integer", "description": "起始段落号，默认 0"},
            "count": {"type": "integer", "description": "段落数，默认 8"}},
            "required": ["file"]}}},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "列出首段包含关键词的文件，并返回所有数据表的表名和列名。",
        "parameters": {"type": "object", "properties": {
            "keyword": {"type": "string", "description": "关键词，可为空"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "query_table",
        "description": "对数据表执行一条 DuckDB SELECT 语句，返回最多 30 行。中文列名请用双引号。",
        "parameters": {"type": "object", "properties": {
            "sql": {"type": "string", "description": "SELECT 语句"}},
            "required": ["sql"]}}},
]

CALL = re.compile(r"<tool_call>\s*<function=([\w]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAMETER = re.compile(r"<parameter=([\w]+)>\n?(.*?)\n?</parameter>", re.S)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
EVIDENCE = re.compile(r"<evidence>(.*?)</evidence>", re.S)
CITATION = re.compile(r"([A-Z]\d{6,7})\s*#\s*(\d+)")
COMPACT = re.compile(r"<(search|read|list|sql)(?:\s+k=(\d+))?>(.*?)</\1>", re.S)
READ_TARGET = re.compile(r"([A-Z]\d{6,7})(?:\s*#\s*(\d+)(?:\s*-\s*(\d+))?)?")


RELATIONS_TAIL = """只找证据，不作答，作答由下游大模型完成。检索词用英文关键词（实体名加属性），不要照抄整句问题。多跳问题逐跳检索：找到中间实体后，用实体名检索下一跳，每一跳的证据段落都要找到。
从第二轮起，每轮先写 <relations>当前关系链</relations>，再写工具调用。关系链每行一条：已确认的写成 “关系 → 结果 [W000123#0]”，括号里是支撑它的段落；还没找到的连接以 “? ” 开头。每轮写完整的当前内容，不只写变化。段落里明确写出的才算已确认；拿不准中间实体是哪个时写成 “? ” 行，先检索核实，再查下一跳。还有 “? ” 行就换关键词继续查下一跳，不要停。
最后只输出：
<relations>完整的关系链</relations>
<evidence>按可能性从高到低列出最多 10 个段落，格式如 W000123#0，用分号分隔；每一跳的证据都要列入，最关键的放在最前</evidence>"""


def system_prompt():
    base = SYSTEM_COMPACT if FORMAT == "compact" else SYSTEM
    if RELATIONS:
        base = SYSTEM_COMPACT.split("最后只输出：")[0] + RELATIONS_TAIL
    return base + ("\n" + PROMPT_EXTRA if PROMPT_EXTRA else "")


def template_tools():
    """Tool schemas for the chat template; the compact format describes its tags in the prompt instead."""
    return None if FORMAT == "compact" else TOOLS


def parse_compact(text):
    calls = []
    for tag, k, body in COMPACT.findall(text):
        body = body.strip()
        if tag == "search":
            calls.append(("search", {"query": body, "k": int(k) if k else 5}))
        elif tag == "read":
            target = READ_TARGET.search(body)
            if not target:
                calls.append(("read", {"file": body}))
            elif target.group(2) is None:
                calls.append(("read", {"file": target.group(1)}))
            else:
                start = int(target.group(2))
                end = int(target.group(3)) if target.group(3) else start
                calls.append(("read", {"file": target.group(1), "start": start, "count": max(1, end - start + 1)}))
        elif tag == "list":
            calls.append(("list_files", {"keyword": body}))
        else:
            calls.append(("query_table", {"sql": body}))
    return calls


def compact_call(name, arguments):
    if name == "search":
        k = arguments.get("k", 5)
        return f"<search k={k}>{arguments.get('query', '')}</search>" if k != 5 else f"<search>{arguments.get('query', '')}</search>"
    if name == "read":
        start, count = int(arguments.get("start", 0)), int(arguments.get("count", 8))
        file = arguments.get("file", "")
        if start == 0 and count >= 8:
            return f"<read>{file}</read>"
        return f"<read>{file}#{start}</read>" if count == 1 else f"<read>{file}#{start}-{start + count - 1}</read>"
    if name == "list_files":
        return f"<list>{arguments.get('keyword', '')}</list>"
    return f"<sql>{arguments.get('sql', '')}</sql>"


def to_compact(text):
    """Rewrites a Qwen-format assistant turn: calls become tags, narration is dropped."""
    calls = parse_qwen(text)
    if calls:
        return "\n".join(compact_call(n, a) for n, a in calls)
    final = [m.group(0) for m in (ANSWER.search(text), EVIDENCE.search(text)) if m]
    return "\n".join(final) if final else text.strip()


def call_tool(name, arguments):
    request = urllib.request.Request(
        f"{SERVER}/{name}", data=json.dumps(arguments, ensure_ascii=False).encode("utf8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.loads(response.read().decode("utf8"))


def focus(text, query, limit):
    """The part of a paragraph most relevant to the query, at most about `limit` characters:
    the sentence sharing the most character bigrams with the query, grown with its neighbours."""
    if len(text) <= limit:
        return text
    sentences = [s for s in SENTENCE.findall(text) if s]
    grams = {query[i: i + 2] for i in range(len(query) - 1)}
    scores = [sum(s[i: i + 2] in grams for i in range(len(s) - 1)) for s in sentences]
    best = max(range(len(sentences)), key=lambda i: scores[i])
    lo = hi = best
    size = len(sentences[best])
    while True:  # grow towards whichever neighbour scores higher
        options = [i for i in (lo - 1, hi + 1) if 0 <= i < len(sentences) and size + len(sentences[i]) <= limit]
        if not options:
            break
        pick = max(options, key=lambda i: scores[i])
        size += len(sentences[pick])
        lo, hi = min(lo, pick), max(hi, pick)
    piece = "".join(sentences[lo: hi + 1])[:limit]
    return ("…" if lo > 0 else "") + piece + ("…" if hi < len(sentences) - 1 else "")


def run_tool(name, arguments, context=None):
    """context: (question, relation chain of this turn), sent along with searches when JUDGE_CONTEXT=1 so a library
    served with --judge reranks by the contextual judge (judge.py)."""
    if SEARCH_K and name == "search":
        arguments = {**arguments, "k": max(int(arguments.get("k", 5)), SEARCH_K)}
    request = arguments
    if JUDGE_CONTEXT and name == "search" and context:
        request = {**arguments, "question": context[0], "chain": context[1]}
    result = call_tool(name, request)
    if FULL_SNIPPETS and name == "search" and isinstance(result, list):
        for hit in result:
            full = call_tool("read", {"file": hit["file"], "start": hit["paragraph"], "count": 1})
            if full.get("paragraphs"):
                hit["text"] = full["paragraphs"][0]["text"]
                if SLIM_CHARS:
                    hit["text"] = focus(hit["text"], arguments.get("query", ""), SLIM_CHARS)
    return result


def parse_calls(text):
    return parse_compact(text) if FORMAT == "compact" else parse_qwen(text)


def parse_qwen(text):
    calls = []
    for name, body in CALL.findall(text):
        arguments = {}
        for key, value in PARAMETER.findall(body):
            value = value.strip()
            arguments[key] = int(value) if key in ("k", "start", "count") and value.lstrip("-").isdigit() else value
        calls.append((name, arguments))
    return calls


def tool_message(name, arguments, result):
    return {"role": "tool", "name": name, "tool_call_id": f"call_{name}", "content": json.dumps(result, ensure_ascii=False)}


def run_episode(generate, question, max_turns=MAX_TURNS):
    """generate(messages) -> assistant text. Returns the messages and the final text."""
    messages = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": question}]
    calls = 0
    for _ in range(max_turns):
        text = generate(messages)
        messages.append({"role": "assistant", "content": text})
        requested = parse_calls(text)
        if not requested:
            return messages, text, calls
        for name, arguments in requested:
            calls += 1
            messages.append(tool_message(name, arguments, run_tool(name, arguments)))
    return messages, "", calls


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s，。、,.；;：:！!？?“”\"'（）()]", "", text)


def char_f1(prediction, gold):
    p, g = list(normalize(prediction)), list(normalize(gold))
    if not p or not g:
        return 0.0
    common = sum(min(p.count(c), g.count(c)) for c in set(g))
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def answer_score(prediction, gold):
    p, g = normalize(prediction), normalize(gold)
    if not p:
        return 0.0
    numbers = re.findall(r"-?\d+(?:\.\d+)?", g)
    if len(numbers) == 1 and len(g.replace(numbers[0], "")) <= 2:
        found = re.findall(r"-?\d+(?:\.\d+)?", p)
        return float(any(abs(float(x) - float(numbers[0])) <= 1e-6 * max(1, abs(float(numbers[0]))) for x in found))
    if g in p and len(p) <= 4 * len(g) + 10:
        return 1.0
    return char_f1(prediction, gold)


DUPLICATES = None


def canonical(file, paragraph):
    """Identical paragraphs in different files count as the same evidence."""
    global DUPLICATES
    if DUPLICATES is None:
        path = pathlib.Path(os.environ.get("DUPLICATES_FILE", "data/agent/duplicates.json"))  # "none" for other libraries
        DUPLICATES = json.loads(path.read_text()) if path.is_file() else {}
    key = f"{file}#{int(paragraph)}"
    return DUPLICATES.get(key, key)


def repeats(queries):
    """Searches whose characters mostly overlap an earlier query of the same episode."""
    count, earlier = 0, []
    for query in queries:
        chars = set(normalize(query))
        if chars and any(len(chars & e) / len(chars | e) >= 0.8 for e in earlier):
            count += 1
        earlier.append(chars)
    return count


def _norm(text):
    return " ".join(re.sub(r"[^\w ]", " ", text.lower()).split())


def wrong_relations(item, final):
    """Confirmed relation lines that cite a non-gold passage or state a bridge (a result later hops build on) that is
    not that passage's hop answer (the answer check only where answers are free text: MuSiQue and HotpotQA)."""
    hops = HOPS.get(item["id"].split("#")[0])
    block = re.search(r"<relations>(.*?)</relations>", final or "", re.S)
    if not hops or not block:
        return 0
    answers = {}   # the last hop's answer does not steer retrieval: its passage alone counts
    for i, h in enumerate(hops):
        answers.setdefault(h["w"], []).append(_norm(h["a"]) if i < len(hops) - 1 else None)
    check_answer = not item["id"].startswith("wiki_")
    wrong = 0
    for _, result, file in CONFIRMED.findall(block.group(1)):
        r = _norm(result)
        if file not in answers or check_answer and not any(a is None or a and (a in r or r in a) for a in answers[file]):
            wrong += 1
    return min(wrong, 3)


def chain_recall(item, final):
    """Share of gold hop passages with a confirmed line; as in wrong_relations, a bridge must also name the hop answer."""
    hops = HOPS.get(item["id"].split("#")[0])
    block = re.search(r"<relations>(.*?)</relations>", final or "", re.S)
    if not hops or not block:
        return 0.0
    free_text = not item["id"].startswith("wiki_")
    lines = [(_norm(r), f) for _, r, f in CONFIRMED.findall(block.group(1))]
    good = 0
    for i, h in enumerate(hops):
        a = _norm(h["a"]) if free_text and i < len(hops) - 1 else None
        good += any(f == h["w"] and (a is None or a and (a in r or r and r in a)) for r, f in lines)
    return good / len(hops)


def score(item, final, calls, judge=None, turns=0, queries=(), seen=()):
    """Returns (reward, details). Evidence counts only for gold paragraphs or tables.

    judge(question, [(file, paragraph), ...]) -> relevance in [0, 1] per paragraph. When
    given, a single-hop citation the labels missed still earns its judged relevance,
    because single-hop labels are known to be incomplete.
    """
    answer = ANSWER.search(final or "")
    evidence = EVIDENCE.search(final or "")
    if EVIDENCE_MODE and item.get("evidence"):
        # evidence retrieval only: the cited list is a ranking, rewarded by recall at 2, 5 and 10
        if not evidence or (RELATIONS and "<relations>" not in final):
            return -0.2, {"format": 0, "answer": None, "evidence": 0.0, "calls": calls, "turns": turns}
        ranked = list(dict.fromkeys(canonical(f, i) for f, i in CITATION.findall(evidence.group(1))))[:10]
        gold = {canonical(f, i) for f, i in item["evidence"]}
        recall = {k: len(set(ranked[:k]) & gold) / len(gold) for k in (2, 5, 10)}
        hit = sum(w * recall[k] for w, k in zip(EVIDENCE_WEIGHTS, (2, 5, 10)))
        repeated = repeats(queries)
        wrong = wrong_relations(item, final) if RELATIONS else 0
        chain = chain_recall(item, final) if CHAIN_BONUS else 0.0
        files = {f for f, _ in item["evidence"]}
        seen_recall = len(set(seen) & files) / len(files) if SEEN_BONUS else 0.0
        free = max(FREE_CALLS, CALLS_PER_HOP * len(gold))
        reward = hit + CHAIN_BONUS * chain + SEEN_BONUS * seen_recall - CALL_COST * max(0, calls - free) - TURN_COST * max(0, turns - FREE_TURNS) - REPEAT_COST * repeated \
            - RELATION_COST * wrong
        return reward, {"format": 1, "answer": None, "evidence": hit, "r2": recall[2], "r5": recall[5], "r10": recall[10],
                        "calls": calls, "turns": turns, "repeats": repeated, "wrong_relations": wrong, "chain": chain, "seen": seen_recall}
    if not answer:
        return -0.2, {"format": 0, "answer": 0.0, "evidence": 0.0, "calls": calls}
    cited = {canonical(f, i) for f, i in CITATION.findall(evidence.group(1) if evidence else "")}
    gold = {canonical(f, i) for f, i in item.get("evidence", [])}
    tables = set(item.get("tables", []))
    cited_tables = {t for t in tables if evidence and t in evidence.group(1)}
    if gold and item.get("type") == "single":
        # Single-hop questions have several judged passages; citing any one is enough.
        hit = float(bool(cited & gold))
        raw = [(f, int(i)) for f, i in CITATION.findall(evidence.group(1) if evidence else "")][:3]
        if judge and not hit and raw:
            hit = max(judge(item["question"], raw))
        hit *= 1.0 if len(cited) <= 3 else 0.5
    elif gold:
        hit = len(cited & gold) / len(gold)
        hit = hit if not cited - gold or len(cited) <= 3 else hit * 0.5
    elif tables:
        hit = float(bool(cited_tables))
    else:
        hit = 0.0
    if item.get("answer"):
        correct = answer_score(answer.group(1), item["answer"])
        reward = 0.7 * correct + 0.3 * hit
        if ABSTAIN and correct < 0.5 and NOT_FOUND.search(answer.group(1)):
            reward = max(reward, ABSTAIN)
    else:
        correct = None
        reward = hit
    repeated = repeats(queries)
    reward -= CALL_COST * max(0, calls - FREE_CALLS) + TURN_COST * max(0, turns - FREE_TURNS) + REPEAT_COST * repeated
    return reward, {"format": 1, "answer": correct, "evidence": hit, "calls": calls, "turns": turns, "repeats": repeated}


def make_judge(library, model="BAAI/bge-reranker-v2-m3"):
    """Relevance in [0, 1] from a cross-encoder, for paragraphs of the given library."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    texts = {}
    with open(pathlib.Path(library) / "files.jsonl", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            texts[row["file"]] = row["paragraphs"]
    tokenizer = AutoTokenizer.from_pretrained(model)
    network = AutoModelForSequenceClassification.from_pretrained(model, dtype=torch.float16).cuda().eval()

    @torch.inference_mode()
    def judge(question, cited):
        found = [texts[f][i] for f, i in cited if f in texts and i < len(texts[f])]
        if not found:
            return [0.0]
        batch = tokenizer([question] * len(found), found, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        return torch.sigmoid(network(**batch).logits.squeeze(-1).float()).cpu().tolist()

    return judge


def load_questions(path, limit=None):
    with open(path, encoding="utf8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return items[:limit] if limit else items


def evaluate(args):
    remote = os.environ.get("LLM_URL")
    if remote:   # generation on a shared vLLM server (one base, adapters by name): see generate_batch
        return evaluate_remote(args, remote)
    from vllm import LLM, SamplingParams

    # QUANT (e.g. fp8) and SPEC (speculative_config JSON) select the deployment speed stack.
    extra = {"speculative_config": json.loads(os.environ["SPEC"])} if os.environ.get("SPEC") else {}
    llm = LLM(model=args.model, max_model_len=args.max_len, gpu_memory_utilization=args.memory,
              max_num_seqs=args.max_seqs, enable_lora=bool(args.lora), max_lora_rank=64,
              quantization=os.environ.get("QUANT"), **extra)
    sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, args.lora)
    items = load_questions(args.questions, args.limit)

    tokenizer = llm.get_tokenizer()
    overflowed = set()

    def generate_batch(conversations):
        # A conversation that no longer fits max_len - max_tokens ends here with an empty answer instead of
        # failing the whole batch; its ranking then comes from the passages it already saw.
        texts = [None] * len(conversations)
        keep = []
        for i, c in enumerate(conversations):
            # tokenize=True returns a BatchEncoding (len 2) in current transformers, so render then encode
            text = tokenizer.apply_chat_template(c, tools=template_tools(), add_generation_prompt=True,
                                                 enable_thinking=args.thinking, tokenize=False)
            n = len(tokenizer.encode(text, add_special_tokens=False))
            if n > args.max_len - args.max_tokens:
                texts[i] = "<answer>-</answer><evidence></evidence>"
                overflowed.add(id(c))
            else:
                keep.append(i)
        if keep:
            outputs = llm.chat([conversations[i] for i in keep], sampling, tools=template_tools(), lora_request=lora,
                               chat_template_kwargs={"enable_thinking": args.thinking}, use_tqdm=False)
            for i, o in zip(keep, outputs):
                texts[i] = o.outputs[0].text
        return texts

    judge = make_judge(args.judge) if args.judge else None
    if args.resume:   # second pass: the ranked top passages go back to the agent, which may search the missing hops
        by_id = {it["id"]: it for it in items}
        ctx = {json.loads(l)["id"]: json.loads(l)["passages"] for l in open(args.context)}
        rows = [json.loads(l) for l in open(args.resume)]
        rows = [r for r in rows if r["id"] in by_id and r["id"] in ctx][:args.limit or None]
        states = []
        for r in rows:
            body = "\n".join(f"[{x}#0] {t[:RESUME_CHARS]}" for x, t in ctx[r["id"]])
            msgs = r["messages"] + [{"role": "user", "content": RESUME_PROMPT.format(passages=body)}]
            states.append({"item": by_id[r["id"]], "messages": msgs, "final": None, "calls": r["calls"]})
        start = time.time()
        step_states(generate_batch, states, args.extra_turns)
        if FINALIZE:
            finalize(generate_batch, states)
        results = results_of(states, judge, (time.time() - start) / max(len(states), 1))
    elif args.finish:   # finish an earlier run: only its episodes without a final answer get the extra turn
        by_id = {it["id"]: it for it in items}
        rows = [json.loads(l) for l in open(args.finish)]
        states = [{"item": by_id[r["id"]], "messages": r["messages"], "final": r.get("final"), "calls": r["calls"]} for r in rows]
        start = time.time()
        finalize(generate_batch, states)
        results = results_of(states, judge, (time.time() - start) / max(len(states), 1))
    else:
        results = run_batch(generate_batch, items, judge=judge)
    summary = summarize(results)
    summary["overflowed"] = len(overflowed)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out.with_suffix(".summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def evaluate_remote(args, remote):
    """evaluate() with the completions of a vLLM OpenAI server: the chat template is rendered here, the adapter is
    the served model name after '#'."""
    import judge as judge_module
    from transformers import AutoTokenizer
    url, name = remote.split("#")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    items = load_questions(args.questions, args.limit)
    overflowed = set()

    def generate_batch(conversations):
        texts = [None] * len(conversations); keep, prompts = [], []
        for i, c in enumerate(conversations):
            text = tokenizer.apply_chat_template(c, tools=template_tools(), add_generation_prompt=True,
                                                 enable_thinking=args.thinking, tokenize=False)
            if len(tokenizer.encode(text, add_special_tokens=False)) > args.max_len - args.max_tokens:
                texts[i] = "<answer>-</answer><evidence></evidence>"; overflowed.add(id(c))
            else:
                keep.append(i); prompts.append(text)
        if prompts:
            outs = judge_module.remote(url, name, prompts, max_tokens=args.max_tokens, logprobs=0,
                                       temperature=args.temperature, threads=16, chunk=8)
            for i, o in zip(keep, outs):
                texts[i] = o["text"]
        return texts

    start = time.time()
    results = run_batch(generate_batch, items)
    summary = summarize(results)
    summary["overflowed"] = len(overflowed); summary["seconds"] = round(time.time() - start, 1)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_batch(generate_batch, items, max_turns=MAX_TURNS, judge=None):
    """Steps every episode together so one batched generate serves all live conversations."""
    start = time.time()
    states = [{"item": it, "messages": [{"role": "system", "content": system_prompt()}, {"role": "user", "content": it["question"]}],
               "final": None, "calls": 0} for it in items]
    step_states(generate_batch, states, max_turns)
    if FINALIZE:
        finalize(generate_batch, states)
    return results_of(states, judge, (time.time() - start) / max(len(items), 1))


def step_states(generate_batch, states, max_turns):
    for _ in range(max_turns):
        live = [s for s in states if s["final"] is None]
        if not live:
            break
        jobs = []
        for state, text in zip(live, generate_batch([s["messages"] for s in live])):
            state["messages"].append({"role": "assistant", "content": text})
            requested = parse_calls(text)
            if not requested:
                state["final"] = text
                continue
            rel = RELATIONS_BLOCK.search(text)
            jobs.append((state, requested[:3], (state["item"]["question"], rel.group(1).strip() if rel else "")))

        def run(job):   # one episode's calls in order; episodes in parallel (TOOL_THREADS) so a batching judge stays busy
            state, requested, context = job
            return [(name, arguments, run_tool(name, arguments, context)) for name, arguments in requested]
        if TOOL_THREADS > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(TOOL_THREADS) as ex:
                done = list(ex.map(run, jobs))
        else:
            done = [run(j) for j in jobs]
        for (state, _, _), calls in zip(jobs, done):
            for name, arguments, result in calls:
                state["calls"] += 1
                state["messages"].append(tool_message(name, arguments, result))


def finalize(generate_batch, states):
    """One more turn for episodes without a final answer: no tools, just the final relations and evidence."""
    live = [s for s in states if s["final"] is None]
    if not live:
        return
    for s in live:
        s["messages"].append({"role": "user", "content": FINAL_PROMPT})
    for s, text in zip(live, generate_batch([s["messages"] for s in live])):
        s["messages"].append({"role": "assistant", "content": text})
        s["final"] = text
        s["finalized"] = True


def results_of(states, judge, seconds):
    results = []
    for state in states:
        turns = sum(m["role"] == "assistant" for m in state["messages"])
        queries = [a.get("query", "") for m in state["messages"] if m["role"] == "assistant"
                   for n, a in parse_calls(m["content"]) if n == "search"]
        reward, details = score(state["item"], state["final"] or "", state["calls"], judge, turns, queries,
                                re.findall(r"W\d{6}", " ".join(m["content"] for m in state["messages"] if m["role"] == "tool")) if SEEN_BONUS else ())
        results.append({"id": state["item"]["id"], "type": state["item"].get("type"), "reward": reward, **details,
                        "final": state["final"], "finalized": state.get("finalized", False), "messages": state["messages"]})
    for row in results:
        row["seconds_per_question"] = seconds
    return results


def summarize(results):
    summary = {}
    for kind in sorted({r["type"] for r in results}) + ["all"]:
        rows = [r for r in results if kind == "all" or r["type"] == kind]
        answered = [r["answer"] for r in rows if r["answer"] is not None]
        summary[kind] = {
            "questions": len(rows),
            "reward": sum(r["reward"] for r in rows) / len(rows),
            "format": sum(r["format"] for r in rows) / len(rows),
            "answer": sum(answered) / len(answered) if answered else None,
            "evidence": sum(r["evidence"] for r in rows) / len(rows),
            "calls": sum(r["calls"] for r in rows) / len(rows),
            "turns": sum(r.get("turns", 0) for r in rows) / len(rows),
        }
    summary["seconds_per_question_batched"] = results[0]["seconds_per_question"] if results else None
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("eval")
    step.add_argument("--model", default=__import__("os").environ.get("MAG_BASE", "Qwen/Qwen3.5-4B"))
    step.add_argument("--lora")
    step.add_argument("--questions", required=True)
    step.add_argument("--limit", type=int)
    step.add_argument("--output", default="runs/agent/eval.jsonl")
    step.add_argument("--temperature", type=float, default=0.0)
    step.add_argument("--max-tokens", type=int, default=1024)
    step.add_argument("--max-len", type=int, default=32768)
    step.add_argument("--memory", type=float, default=0.6)
    step.add_argument("--max-seqs", type=int, default=128)
    step.add_argument("--thinking", action="store_true")
    step.add_argument("--judge", help="library folder; score single-hop citations with bge-reranker-v2-m3 too")
    step.add_argument("--resume", help="earlier output jsonl: continue its episodes with the ranked top passages (--context)")
    step.add_argument("--context", help="jsonl {id, passages: [[id, text]]} of the ranked top passages")
    step.add_argument("--extra-turns", type=int, default=2)
    step.add_argument("--finish", help="earlier output jsonl: give its unfinished episodes the final turn (FINALIZE) and rescore")
    arguments = parser.parse_args()
    {"eval": evaluate}[arguments.command](arguments)

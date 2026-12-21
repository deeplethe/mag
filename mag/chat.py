"""Chat on top of the search. For each message the base model (the same weights without the MAG LoRA) first decides
what it needs: a new search (with the message rewritten as a standalone question), the evidence of the previous turn,
or no evidence at all (greetings, questions about the assistant). It then writes the answer, citing passages as [1].

The MAG LoRA is trained to find evidence, not to answer (it writes repair-style "Missing information: ..." lines);
the base model answers well from the same passages. Both come from one vLLM service: base weights + LoRA."""
import json, re, urllib.request

ANSWER_SYSTEM = (
    "You are MAG, an assistant that answers from retrieved evidence. Use the numbered evidence passages in the last message and the "
    "conversation so far, and answer only the user's last message. First the direct answer in one sentence, then the one to three facts "
    "from the passages that lead to it, one short sentence each. Every sentence ends with the number(s) of the passage(s) it rests on, "
    "like [2] or [1][3]. Leave out facts that do not bear on this question. Draw the conclusions the evidence implies; say something is "
    "missing only if it is really not in the passages. Reply in the language of the user's last message.")

ROUTE_SYSTEM = (
    "You route the user's last message in a conversation with an assistant that answers from a document library. "
    "Reply with exactly one line, one of:\n"
    "SEARCH: <question> - the message needs information from the library. <question> is the message as a standalone "
    "search question: replace pronouns and references (it, that, this league, 他, 这个联赛, ...) with what they stand "
    "for, keep the message's language, do NOT answer it.\n"
    "REUSE - the message only asks to explain, expand, rephrase, summarize or translate the previous answer, and the "
    "evidence found for it is enough.\n"
    "CHAT - greetings, thanks, small talk, or questions about the assistant itself: no documents needed.\n"
    "Examples: \"你好\" -> CHAT. \"Thanks!\" -> CHAT. \"详细说说\" (after an answer) -> REUSE. "
    "\"Who coaches them?\" (talking about the Golden State Warriors) -> SEARCH: Who coaches the Golden State Warriors? "
    "\"这个联赛有多少支球队？\" (talking about Major League Baseball) -> SEARCH: 美国职业棒球大联盟有多少支球队？")

CHAT_SYSTEM = (
    "You are MAG, an assistant that finds evidence passages in a document library and answers from them. This message "
    "needs no documents: reply briefly and naturally. If the user asks what you can do, say they can ask any question "
    "about the library's documents. Reply in the language of the user's last message.")

_op = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # local services: never through HTTP(S)_PROXY


def _post(url, body, stream=False):
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return _op.open(req, timeout=600)


def _language(question):
    """An explicit language line: "reply in the language of the message" is not enough when the earlier turns are in
    another language."""
    return "\n\n请用中文回答。" if re.search(r"[\u4e00-\u9fff]", question) else ""


def _history(messages):
    return [{"role": m["role"], "content": str(m["content"])} for m in messages if m.get("role") in ("user", "assistant")]


def route(url, model, history, question, has_evidence):
    """("search", standalone question) | ("reuse", question) | ("chat", question)."""
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in _history(history)) or "(none)"
    body = {"model": model, "temperature": 0.0, "max_tokens": 120, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": ROUTE_SYSTEM},
                         {"role": "user", "content": f"Conversation so far:\n{convo}\n\nLast message: {question}\n\nRoute:"}]}
    with _post(url, body) as r:
        out = (json.loads(r.read())["choices"][0]["message"]["content"] or "").strip()
    line = out.splitlines()[0].strip() if out else ""
    head = line.split(":", 1)[0].strip().upper()
    if head == "CHAT":
        return "chat", question
    if head == "REUSE":   # a follow-up with nothing before it to follow up on: ask, don't search the message itself
        return ("reuse", question) if has_evidence else ("chat", question)
    q = line.split(":", 1)[1].strip() if head == "SEARCH" and ":" in line else ""
    return "search", (q or question)


def evidence_block(passages):
    return "\n\n".join(f"[{i}] {p['title']}: {p['text']}" if p.get("title") else f"[{i}] {p['text']}" for i, p in enumerate(passages, 1))


def _stream(url, body):
    with _post(url, body) as r:
        for raw in r:
            line = raw.decode("utf8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            delta = (json.loads(data)["choices"] or [{}])[0].get("delta", {}).get("content")
            if delta:
                yield delta


def answer(url, model, history, question, passages, max_tokens=1024, unrelated=False, followup=False):
    """Yields the answer text in pieces as the model writes it. unrelated: the search judged no passage relevant.
    followup: the passages are the previous turn's, and the user asks to go further into that answer."""
    note = ("\n\nNote: the search judged none of these passages relevant to the question; unless one clearly answers it, "
            "say the library has nothing on it.") if unrelated else ""
    if followup:
        note += ("\n\nThese are the passages behind your previous answer. The user asks you to go further: give more detail "
                 "from them than before (what each passage adds, how the facts connect), not a repeat. Write in the "
                 "language of the user's last message.")
    user = f"Evidence:\n{evidence_block(passages)}{note}\n\nUser's last message: {question}{_language(question)}"
    body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens, "stream": True, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": ANSWER_SYSTEM}] + _history(history) + [{"role": "user", "content": user}]}
    yield from _stream(url, body)


def nothing_found(question):
    """The search found nothing on it: say so, without a model call (the 4B base model, told the passages are
    unrelated, still stitches an answer from them)."""
    if re.search(r"[\u4e00-\u9fff]", question):
        return "资料库里没有找到与这个问题相关的段落，所以无法根据资料回答。可以换个说法，或者换一个索引再试。"
    return "The document library has no passages about this, so I can't answer it from the library. Try rephrasing, or another index."


def reply(url, model, history, question, max_tokens=400):
    """A turn that needs no documents."""
    body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens, "stream": True, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": CHAT_SYSTEM}] + _history(history) + [{"role": "user", "content": question + _language(question)}]}
    yield from _stream(url, body)

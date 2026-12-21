"""Page transcription for the file library: a PDF page without a text layer (a scan) is read by the base model (Qwen3.5-4B
without the MAG LoRA, the "base" LoRA the chat answers use), which writes its text in reading order and one line per figure /
chart / table; the transcript is then searched like any text. No extra model: the served vLLM does it, so it needs image
input (vLLM --limit-mm-per-prompt '{"image":1,...}').
Measured offline (runs/abtest, 100 English Double-Bench docs): first stage @1/@3/@5 .634/.818/.900 with these
transcripts vs .678/.852/.904 with OCR text and .630/.799/.854 with a separate page-image retriever.
"""
import base64, io, json, urllib.error, urllib.request

PROMPT = ("Transcribe all the text on this page in reading order, as plain text. "
          "For each figure, chart or table, add one line starting with [Figure] or [Table] that says what it shows.")
LONG_SIDE = 1600      # pages are rendered this large on their longest side for transcription
MAX_TOKENS = 1536
PRIORITY = 10         # vLLM --scheduling-policy priority: lower is served first; searches keep the default 0


def _post(url, body, timeout):
    req = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def _uri(im):
    buf = io.BytesIO(); im.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def make(url, model, timeout=600):
    """-> fn(PIL image) -> transcript (str). url: the vLLM OpenAI base (…/v1); model: served name of the base model.
    Requests go at low priority so live searches are scheduled first; a server without priority scheduling rejects
    the field, and from then on it is left out."""
    state = {"priority": True}

    def fn(im):
        body = {"model": model, "temperature": 0, "max_tokens": MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _uri(im)}},
                                                          {"type": "text", "text": PROMPT}]}]}
        if state["priority"]:
            try:
                return (_post(url, {**body, "priority": PRIORITY}, timeout)["choices"][0]["message"]["content"] or "").strip()
            except urllib.error.HTTPError as ex:
                if ex.code != 400 or "priority" not in ex.read().decode(errors="ignore").lower():
                    raise
                state["priority"] = False   # fcfs server: transcribe without it
        return (_post(url, body, timeout)["choices"][0]["message"]["content"] or "").strip()
    return fn


def probe(url, model):
    """None when the server takes an image for this model, else why not."""
    from PIL import Image
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"{url}/models", timeout=10) as r:
            names = [m["id"] for m in json.loads(r.read())["data"]]
        if model not in names:
            return f"model {model!r} is not served (served: {', '.join(names)}); the base model comes from MAG_ANSWER_ADAPTER"
        body = {"model": model, "max_tokens": 1, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _uri(Image.new("RGB", (64, 64), "white"))}},
                                                          {"type": "text", "text": "ok"}]}]}
        _post(url, body, 60)
        return None
    except urllib.error.HTTPError as ex:
        msg = ex.read().decode(errors="ignore")[:300]
        return f"the model server refuses images ({ex.code}): {msg}. Start the main vLLM with --limit-mm-per-prompt '{{\"image\":1,\"video\":0}}'"
    except Exception as ex:   # noqa: BLE001
        return f"model server unreachable: {ex}"[:300]

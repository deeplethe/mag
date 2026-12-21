# passage search with the t4hn model (first 4 layers of hp8 + LoRA + MaxSim heads)
import json,sys,threading,torch,torch.nn as nn,torch.nn.functional as F,numpy as np
import os as _os; B=_os.environ.get("MAG_BASE","Qwen/Qwen3.5-4B"); A=_os.environ.get("MAG_LATE_ADAPTER","runs/agent/hp8_grpo/adapter_40"); K=4; DP=2560
class L(nn.Module):
    def __init__(s,b,r=32):
        super().__init__(); s.b=b; s.a=nn.Parameter(torch.zeros(b.in_features,r)); s.u=nn.Parameter(torch.zeros(r,b.out_features))
    def forward(s,x): return s.b(x)+((x.float()@s.a)@s.u).to(x.dtype)
class Head(nn.Module):
    def __init__(s):
        super().__init__(); f=lambda:nn.Sequential(nn.LayerNorm(DP),nn.Linear(DP,512),nn.GELU(),nn.Linear(512,128)); s.p=f(); s.q=f(); s.t=nn.Parameter(torch.tensor(3.))
class Late:
    def __init__(s,ckpt=None):
        import os; ckpt=ckpt or os.environ.get("LATE_CKPT","runs/vision_probe/t4hn/best.pt"); print("late ckpt",ckpt,flush=True)
        from transformers import AutoModelForImageTextToText,AutoTokenizer
        from peft import PeftModel
        m=AutoModelForImageTextToText.from_pretrained(B,dtype=torch.bfloat16).eval(); m=PeftModel.from_pretrained(m,A).merge_and_unload().eval()
        lm=m.model.language_model; lm.layers=lm.layers[:K]
        for p in lm.parameters(): p.requires_grad_(False)
        for ly in lm.layers:
            for par in list(ly.modules()):
                for n,c in list(par.named_children()):
                    if isinstance(c,nn.Linear): setattr(par,n,L(c))
        c=torch.load(ckpt,map_location="cpu"); lora=[p for p in lm.parameters() if p.requires_grad]; assert len(lora)==len(c["lora"])
        for p,q in zip(lora,c["lora"]): assert p.shape==q.shape; p.data.copy_(q)
        s.hd=Head(); s.hd.load_state_dict(c["head"]); s.hd.cuda().eval(); s.lm=lm.cuda().eval(); s.tk=AutoTokenizer.from_pretrained(B); s.tk.padding_side="right"; s.lock=threading.Lock()
    @torch.inference_mode()
    def enc(s,ts,head,n):
        x=s.tk(ts,return_tensors="pt",padding=True,truncation=True,max_length=n); h=s.lm(input_ids=x.input_ids.cuda(),use_cache=False).last_hidden_state
        return F.normalize(head(h.float()),dim=-1).half(),x.attention_mask.cuda().bool()
    @torch.inference_mode()
    def build(s,docs):
        s.n=len(docs); order=sorted(range(s.n),key=lambda i:len(docs[i])); s.ch=[]
        for i in range(0,s.n,16):
            ix=order[i:i+16]; e,k=s.enc([docs[j] or " " for j in ix],s.hd.p,1200); s.ch.append((torch.tensor(ix).cuda(),e,k))
        torch.cuda.empty_cache()
    @torch.inference_mode()
    def scores(s,q):
        with s.lock:
            e,k=s.enc([q or " "],s.hd.q,96); e=e[0][k[0]]; out=torch.empty(s.n,device="cuda")
            for ix,d,dk in s.ch: out[ix]=torch.einsum("td,pud->ptu",e,d).masked_fill(~dk[:,None],-1.).amax(-1).float().mean(-1)
            return out
    def retrieve(s,qs,k,show_progress=False):
        return np.array([s.scores(q).topk(k).indices.tolist() for q in qs]),None


class LateShared(Late):
    """First stage read off the shared MAG weights: first K layers of the merged model (+ final norm) and a small MaxSim head.
    ckpt = "MERGED_DIR|ret_head.pt"."""
    def __init__(s, ckpt):
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        path, head = ckpt.split("|"); print("late shared", path, head, flush=True)
        m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).eval(); lm = m.model.language_model; lm.layers = lm.layers[:K]
        s.lm = lm.cuda().eval(); del m; s.hd = Head(); s.hd.load_state_dict(torch.load(head, map_location="cpu")); s.hd.cuda().eval()
        s.tk = AutoTokenizer.from_pretrained(B); s.tk.padding_side = "right"; s.lock = threading.Lock()


def make(ckpt):
    return LateShared(ckpt) if "|" in ckpt else Late(ckpt)


# ---------------------------------------------------------------- batched exact MaxSim (packed index layout)
# The index used to be scored as a Python loop over ~n/16 blocks of 16 passages (one einsum + mask + max per block):
# kernel-launch bound (123 ms at 11.7k passages, 1.2 s at 115k).  pack() regroups the same per-token vectors once at load
# time into a few large padded blocks (passages sorted by token length; a block grows while the padding overhead stays
# under SLACK and its size under MAX_TOK tokens), and maxsim() scores a query with one GEMM per block slice (slices keep the
# similarity buffer under BUDGET elements).  Same arithmetic (fp16 dot products, pad -> -1, max over passage tokens,
# fp32 mean over query tokens), so scores match the loop up to fp16 accumulation order.  The packed layout replaces the
# block list: the old blocks are only ever on the CPU (they are read from the cache file and freed block by block).
PACK_SLACK = float(_os.environ.get("MAXSIM_SLACK", "0.08")); PACK_MAX_TOK = int(_os.environ.get("MAXSIM_MAX_TOK", str(1 << 21)))
MAXSIM_BUDGET = int(_os.environ.get("MAXSIM_BUDGET", str(1 << 26)))


class Packed:
    def __init__(s, n, order, blocks):
        s.n, s.order, s.blocks = n, order, blocks   # order: passage index of each packed row (concatenated over blocks)

    def nbytes(s):
        return s.order.numel() * s.order.element_size() + sum(E.numel() * E.element_size() + M.numel() * M.element_size() for E, M in s.blocks)


@torch.inference_mode()
def pack(ch, n, device="cuda", full=True):
    """ch: list of (ix [b], emb [b, L, d] fp16, mask [b, L] bool) on the CPU (the late cache) -> Packed on `device`.
    full: the chunks cover every passage id 0..n-1 once; else a subset (the rest score -1)."""
    rows = []   # (token length, chunk id, row in chunk)
    for c, (ix, e, k) in enumerate(ch):
        for r, ln in enumerate(k.sum(1).tolist()):
            rows.append((int(ln), c, r))
    rows.sort()
    groups, cur, tok = [], [], 0
    for ln, c, r in rows:
        if cur and ((len(cur) + 1) * ln > (1 + PACK_SLACK) * (tok + ln) or (len(cur) + 1) * ln > PACK_MAX_TOK):
            groups.append(cur); cur, tok = [], 0
        cur.append((ln, c, r)); tok += ln
    if cur:
        groups.append(cur)
    d = ch[0][1].shape[-1] if ch else 128; order, blocks = [], []
    for g in groups:
        L = max(1, g[-1][0]); E = torch.zeros(len(g), L, d, dtype=ch[0][1].dtype); M = torch.ones(len(g), L, dtype=torch.bool)   # M: pad
        for j, (ln, c, r) in enumerate(g):
            ix, e, k = ch[c]; v = e[r][k[r]]; assert len(v) == ln
            E[j, :ln] = v; M[j, :ln] = False; order.append(int(ix[r]))
        blocks.append((E.to(device), M.to(device)))
    if full:
        assert sorted(order) == list(range(n)), "packed index does not cover every passage once"
    else:
        assert len(set(order)) == len(order) and all(0 <= o < n for o in order), "packed index: duplicate or out-of-range passage id"
    return Packed(n, torch.tensor(order, dtype=torch.long, device=device), blocks)


@torch.inference_mode()
def maxsim(q, P):
    """q: [t, d] fp16 query token vectors -> [n] fp32 MaxSim scores (mean over query tokens of the max over passage tokens)."""
    t = q.shape[0]; qt = q.t().contiguous(); parts = []
    for E, M in P.blocks:
        b, L, d = E.shape; step = max(1, MAXSIM_BUDGET // max(1, L * t))
        for i in range(0, b, step):
            s = (E[i:i + step].view(-1, d) @ qt).view(-1, L, t)
            parts.append(s.masked_fill_(M[i:i + step, :, None], -1.).amax(1).float().mean(-1))
    out = torch.full((P.n,), -1., device=q.device)
    if parts:
        out[P.order] = torch.cat(parts)
    return out

# ---------------------------------------------------------------- query/passage encoders (one interface for every first stage)
# enc.query(text) -> [t, 128] fp16 cuda (L2-normalised token vectors);  enc.passages(texts) -> list of [L_i, 128] fp16 CPU.
def _late_query(s, q):
    with s.lock:
        e, k = s.enc([q or " "], s.hd.q, 96)
    return e[0][k[0]]


def _late_passages(s, texts, bs=16):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])); out = [None] * len(texts)
    for b in range(0, len(order), bs):
        jx = order[b:b + bs]
        with s.lock:
            e, k = s.enc([texts[j] or " " for j in jx], s.hd.p, 1200)
        for r, j in enumerate(jx):
            out[j] = e[r][k[r]].cpu()
    torch.cuda.empty_cache()
    return out


Late.query = _late_query; Late.passages = _late_passages


class _Read(nn.Module):
    """Parameter-free read-out of the layer-4 state (after the final norm): slice = first 128 dims; proj = fixed orthonormal
    2560->128 projection from seed 1234 (the vLLM plugin uses the same projection)."""
    def __init__(s, kind):
        super().__init__(); s.kind = kind
        if kind == "proj":
            g = torch.Generator().manual_seed(1234); q, _ = torch.linalg.qr(torch.randn(DP, 128, generator=g)); s.register_buffer("P", q, persistent=False)

    def forward(s, h):
        return h[..., :128] if s.kind == "slice" else h @ s.P.to(h.dtype)


class LateFree(Late):
    """In-process torch first stage on the shared weights: first 4 layers of the merged model (HF, bf16) + final norm +
    parameter-free read-out. ckpt = "MERGED_DIR|slice" (or |proj). A second copy of those 4 layers on the GPU (~1.5 GB);
    the default is EngineLate (the same layers inside the vLLM engine, no copy)."""
    def __init__(s, ckpt):
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        path, read = ckpt.split("|"); print("late free", path, read, flush=True)
        m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).eval(); lm = m.model.language_model; lm.layers = lm.layers[:K]
        s.lm = lm.cuda().eval(); del m; r = _Read(read).cuda()
        s.hd = type("FreeHead", (), {"q": r, "p": r})()
        s.tk = AutoTokenizer.from_pretrained(B); s.tk.padding_side = "right"; s.lock = threading.Lock()


class EngineLate:
    """First stage inside the one vLLM engine (plugin mag_exit, model "ret4"): the prompt runs layers 1..4 + final norm
    and the per-token read-out is written to /dev/shm/mag_ret/<key>.npy. No weights in this process; thread-safe."""
    def __init__(s, ckpt, url):
        from transformers import AutoTokenizer
        import urllib.request
        s.read = ckpt.split("|")[-1]; s.url = url.rstrip("/"); s.ur = urllib.request; s.dir = _os.environ.get("MAG_RET_DIR", "/dev/shm/mag_ret")
        s.tk = AutoTokenizer.from_pretrained(B); s.lock = threading.Lock()
        print("late engine", s.url, s.read, flush=True)

    def _one(s, ids):
        import uuid
        k = uuid.uuid4().hex
        body = {"model": "ret4", "prompt": [ids], "max_tokens": 1, "temperature": 0.0, "vllm_xargs": {"mag_ret": K, "mag_key": k, "mag_read": s.read}}
        s.ur.urlopen(s.ur.Request(f"{s.url}/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600).read()
        f = _os.path.join(s.dir, f"{k}.npy"); a = np.load(f); _os.remove(f)
        return torch.from_numpy(a)

    def ids(s, texts, n):
        return s.tk([t or " " for t in texts], truncation=True, max_length=n)["input_ids"]

    def query(s, q):
        return s._one(s.ids([q], 96)[0]).cuda()

    def passages(s, texts, workers=32):
        from concurrent.futures import ThreadPoolExecutor
        ids = []
        for b in range(0, len(texts), 4096):
            ids += s.ids(texts[b:b + 4096], 1200)
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(s._one, ids))


def encoder(ckpt, url=""):
    """The first-stage encoder for a --late-ckpt value. "MERGED|slice" / "MERGED|proj": EngineLate when url is given
    (the default), else LateFree; "MERGED|ret_head.pt": LateShared (trained head); "best.pt": Late (own LoRA + head)."""
    if ckpt.split("|")[-1] in ("slice", "proj"):
        return EngineLate(ckpt, url) if url else LateFree(ckpt)
    return LateShared(ckpt) if "|" in ckpt else Late(ckpt)


# ---------------------------------------------------------------- packed index: save / load / spot check
FORMAT = "mag-packed-1"


def pack_vectors(pids, vecs, n, device="cuda", full=True):
    """pids [m], vecs [m] x [L_i, d] fp16 (CPU) -> Packed over n passage ids (full: every id 0..n-1 exactly once; else
    a subset, the others score -1 = below every real score)."""
    ch = [(torch.tensor([p]), v[None], torch.ones(1, len(v), dtype=torch.bool)) for p, v in zip(pids, vecs)]
    return pack(ch, n, device, full=full)


def save_packed(P, path, tag):
    torch.save({"format": FORMAT, "tag": tag, "n": P.n, "order": P.order.cpu(),
                "blocks": [(E.cpu(), M.cpu()) for E, M in P.blocks]}, path + ".tmp")
    _os.replace(path + ".tmp", path)


def load_cache(path, device="cuda"):
    """-> (Packed, tag, was_old_layout). The old layout ({"n", "ch": [(ix, emb, mask)]}, blocks of 16 passages) is packed
    here (no model change: the same vectors)."""
    c = torch.load(path, map_location="cpu")
    if c.get("format") == FORMAT:
        P = Packed(c["n"], c["order"].to(device), [(E.to(device), M.to(device)) for E, M in c["blocks"]])
        return P, c.get("tag"), False
    if "ch" in c:
        n, ch = c["n"], c["ch"]; del c
        return pack([(x.cpu(), y.cpu(), z.cpu()) for x, y, z in ch], n, device), None, True
    raise ValueError(f"{path}: not a first-stage index (neither {FORMAT} nor the old block layout)")


def stored_vectors(P, pids):
    """The packed vectors of these passage ids (CPU fp16 [L, d] each)."""
    pos = {int(p): i for i, p in enumerate(P.order.tolist())}; out = []; starts = []; s0 = 0
    for E, M in P.blocks:
        starts.append(s0); s0 += E.shape[0]
    for p in pids:
        i = pos[int(p)]; b = max(j for j, s in enumerate(starts) if s <= i); E, M = P.blocks[b]; r = i - starts[b]
        out.append(E[r][~M[r]].cpu())
    return out


def agreement(a, b):
    """Mean token cosine of two lists of [L, d] vectors (0 when any length differs)."""
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return 0.0
    return float(torch.cat([(x.float() * y.float()).sum(-1) for x, y in zip(a, b)]).mean())


def check(enc, docs, P, k=4, need=0.9):
    """Re-encode k passages and compare with the stored vectors: is this index from the current first-stage model?
    -> (ok, mean cosine). fp8 engine vs bf16 torch vectors agree at ~0.997; another model's at ~0."""
    ids = [i for i in (P.n // 7, P.n // 3, P.n // 2, (4 * P.n) // 5, P.n - 1)[:k] if docs[i]] or [0]
    cos = agreement(enc.passages([docs[i] for i in ids]), stored_vectors(P, ids))
    return cos >= need, cos

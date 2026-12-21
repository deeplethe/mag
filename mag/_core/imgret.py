"""Page-image retriever for PDF pages in the file library (from runs/imgret/src/common.py, model runs/imgret/full_k16):
Qwen3.5-4B with the hp8 adapter merged, the vision tower and the first K language layers, a rank-32 LoRA on every Linear of
those layers and a MaxSim head (128-d). A page = 800x1024 image -> one vector per image token; a query = up to 96 text
tokens -> one vector per token; score = mean over query tokens of the max over page tokens.
Double-Bench first stage (5,162 questions): z(text hybrid) + 1.0 z(this) beats text alone at @1/@3/@5 in every language."""
import os
import torch, torch.nn as nn, torch.nn.functional as F
from late import L, Head

W, H, QLEN = 800, 1024, 96
TPL_MSG = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read this page."}]}]


class _Stop(Exception):
    pass


class PageRetriever(nn.Module):
    def __init__(self, ckpt, device="cuda:0", base=None, adapter=None):
        super().__init__()
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from peft import PeftModel
        base = base or os.environ.get("MAG_BASE", "Qwen/Qwen3.5-4B"); adapter = adapter or os.environ.get("MAG_LATE_ADAPTER")
        c = torch.load(ckpt, map_location="cpu"); K = int(c.get("K", 16))
        m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16).eval()
        if adapter:
            m = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()
        lm = m.model.language_model; lm.layers = lm.layers[:K]; m.lm_head = None
        for p in m.parameters():
            p.requires_grad_(False)
        for ly in lm.layers:
            for par in list(ly.modules()):
                for n, ch in list(par.named_children()):
                    if isinstance(ch, nn.Linear):
                        setattr(par, n, L(ch))
        lora = [p for p in lm.parameters() if p.requires_grad]; assert len(lora) == len(c["lora"]), (len(lora), len(c["lora"]))
        for p, q in zip(lora, c["lora"]):
            p.data.copy_(q)
        self.hd = Head(); self.hd.load_state_dict(c["head"]); del c
        self.dev = torch.device(device); self.m = m.to(self.dev).eval(); self.lm = lm; self.hd.to(self.dev).eval(); self.K = K
        self.img_tok = m.config.image_token_id; self.cap = {}; self.grab = False
        lm.register_forward_pre_hook(self._pre, with_kwargs=True)
        self.proc = AutoProcessor.from_pretrained(base); self.proc.tokenizer.padding_side = "right"
        self.tpl = self.proc.apply_chat_template(TPL_MSG, tokenize=False, add_generation_prompt=True)

    def _pre(self, mod, a, kw):   # the language model's input embeddings (image tokens filled in), then stop
        if self.grab:
            self.cap.clear(); self.cap.update(kw); raise _Stop

    @torch.inference_mode()
    def pages(self, images):
        """PIL images -> [b, u, 128] float16 page vectors (u image tokens, the same for every page at 800x1024)."""
        ims = [im.convert("RGB").resize((W, H), 3) for im in images]   # 3 = bicubic
        x = dict(self.proc(text=[self.tpl] * len(ims), images=ims, return_tensors="pt"))
        x = {k: (v.to(self.dev).to(torch.bfloat16) if v.is_floating_point() else v.to(self.dev)) for k, v in x.items()}
        self.grab = True
        try:
            self.m.model(**x, use_cache=False)
        except _Stop:
            pass
        finally:
            self.grab = False
        E = self.cap["inputs_embeds"]; pid = self.cap.get("position_ids"); mk = x["input_ids"][0] == self.img_tok
        h = self.lm(inputs_embeds=E, position_ids=pid, use_cache=False).last_hidden_state
        return F.normalize(self.hd.p(h[:, mk].float()), dim=-1).half()

    @torch.inference_mode()
    def query(self, text):
        """-> [t, 128] float16 query token vectors."""
        z = self.proc.tokenizer([text or " "], return_tensors="pt", truncation=True, max_length=QLEN)
        h = self.lm(input_ids=z.input_ids.to(self.dev), use_cache=False).last_hidden_state
        return F.normalize(self.hd.q(h.float()), dim=-1)[0].half()

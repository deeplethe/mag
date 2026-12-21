"""MAG single-engine relevance exit: a vLLM general plugin (vLLM 0.33, V2 GPU model runner, Qwen3.5 hybrid).

One vLLM engine, one copy of the weights. A request marked as an exit request is scored from the layer-EXIT
(default 12) hidden state passed through the model's final norm and lm_head, exactly like a truncated
EXIT-layer copy of the model; every other request (agent generation with MTP, full-depth judge, list, fix) runs
the full model unchanged.

How a request becomes an exit request (either):
  * model name "point12" (any served-model-name alias listed in MAG_EXIT_NAMES), or
  * body field  "vllm_xargs": {"mag_exit": 12}
The engine core then forces a cache salt on the request ("mag_exit12" or "mag_exit12|<client salt>"), so blocks
written by exit requests (their GDN/attention state above layer EXIT is not computed) are never shared with
full-depth requests.

Execution:
  * batch made only of exit requests -> eager forward of layers 1..EXIT + final norm (fast path; no CUDA graph);
  * mixed batch, or any CUDA-graph replay -> the full compiled model; inside it the layer-EXIT stream is normed and
    spliced into the rows of exit-request tokens (per-token mask in a static buffer), so scores stay correct.
Env: MAG_EXIT_LAYER (12), MAG_EXIT_FAST (1 = eager fast path for all-exit batches), MAG_EXIT_NAMES ("point12").

First-stage query encoding (v2 of the plugin): a request with model name "ret4" (MAG_RET_NAMES) or
"vllm_xargs": {"mag_ret": 4} plus "mag_key": <unique id> (and optionally "mag_read": "proj"|"slice") runs layers
1..RET (MAG_RET_LAYER, 4) + final norm; the per-token states of the whole prompt are read out parameter-free
(proj = fixed orthonormal 2560->128 from seed 1234, slice = first 128 dims; L2-normalised, fp16) and written to
MAG_RET_DIR/<mag_key>.npy (default /dev/shm/mag_ret) before the response is returned; the client reads the file.
Each ret request gets a unique cache salt (no prefix-cache hits: every prompt token is computed, nothing is shared).
  * batch of only ret requests -> compiled 4-layer trunk (no CUDA graph);
  * ret requests mixed with others -> that step runs the full model eagerly (skip_compiled) and taps layer RET.
Loaded through the entry point in ../mag_exit-0.1.dist-info (put the plugin dir on PYTHONPATH); nothing in the
venv is modified. mag.engine does this for the one-engine configuration (MAG_ENGINE=one) and sets
VLLM_PLUGINS=mag_exit,mag_score MAG_NOSPEC_BLOCKS=1 MAG_SWITCH_INTERVAL=0.0001 MAG_SEGREGATE=1.

The two compiled trunks (layers 1..12 and 1..4) are distinct classes (MagExitTrunk12 / MagExitTrunk4): vLLM's AOT
compile cache key includes the forward's qualified name, so they no longer share (and overwrite) one cache entry and
VLLM_USE_AOT_COMPILE can stay on.
"""
import inspect
import os
from itertools import islice

import torch

EXIT_L = int(os.environ.get("MAG_EXIT_LAYER", "12"))
FAST = os.environ.get("MAG_EXIT_FAST", "1") != "0"
COMPILE = os.environ.get("MAG_EXIT_COMPILE", "1") != "0"   # fast path through its own torch.compile'd trunk (no CUDA graphs)
NAMES = set(os.environ.get("MAG_EXIT_NAMES", "point12").split(","))
SALT = f"mag_exit{EXIT_L}"
RET_L = int(os.environ.get("MAG_RET_LAYER", "4"))
RET_NAMES = set(os.environ.get("MAG_RET_NAMES", "ret4").split(","))
RET_DIR = os.environ.get("MAG_RET_DIR", "/dev/shm/mag_ret")
RET_READ = os.environ.get("MAG_RET_READ", "proj")
NODETOK = set(x for x in os.environ.get("MAG_NODETOK_NAMES", "point,point12,ret4").split(",") if x)
SKIP_SPEC = os.environ.get("MAG_SKIP_SPEC", "1") != "0"   # no MTP draft prefill in steps made only of one-token scoring requests
JUDGE_NAMES = set(x for x in os.environ.get("MAG_JUDGE_NAMES", "point").split(",") if x)
FAST_ROPE = os.environ.get("MAG_FAST_ROPE", "1") != "0"   # text-only prompts: M-RoPE positions are arange on every axis
JUDGE_IDS = set()
NOSPEC_BLOCKS = os.environ.get("MAG_NOSPEC_BLOCKS", "0") == "1"   # one-token scoring requests reserve no MTP speculative mamba blocks
SCORE_REQ = set()
RET = {}   # req_id -> {"key", "read", "plen", "parts"}
STATE = {"so": None, "dummy": True, "all": False, "any": False, "fast": False, "dirty": False,
         "n_fast": 0, "n_mixed": 0, "n_steps": 0, "ret_any": False, "cap_ret": False, "h_ret": None, "meta": None,
         "n_ret_fast": 0, "n_ret_eager": 0, "skip_spec": False, "n_skip_spec": 0}
EXIT_IDS = set()
_done = set()


def _is_exit(sp):
    ea = getattr(sp, "extra_args", None) if sp is not None else None
    return bool(ea and ea.get("mag_exit"))


def _is_ret(sp):
    ea = getattr(sp, "extra_args", None) if sp is not None else None
    return bool(ea and ea.get("mag_ret"))


def _log(msg):
    try:
        from vllm.logger import init_logger
        init_logger("vllm.mag_exit").info(msg)
    except Exception:
        print("[mag_exit]", msg, flush=True)


# ---------------------------------------------------------------- API server: model-name alias -> extra_args
def _patch_api():
    from vllm.entrypoints.openai.completion import protocol as P
    orig = P.CompletionRequest.to_sampling_params

    def to_sampling_params(self, *a, **k):
        sp = orig(self, *a, **k)
        if NODETOK and getattr(self, "model", None) in NODETOK and sp.max_tokens == 1 and not sp.stop:
            sp.detokenize = False   # one-token scoring: skip the per-request incremental detokenizer (prompt tail decode);
                                    # the completions response still decodes the returned logprob tokens with the tokenizer
        if getattr(self, "model", None) in JUDGE_NAMES and sp.max_tokens == 1:
            ea = dict(sp.extra_args or {})
            ea.setdefault("mag_judge", 1)
            sp.extra_args = ea
        if getattr(self, "model", None) in NAMES:
            ea = dict(sp.extra_args or {})
            ea.setdefault("mag_exit", EXIT_L)
            sp.extra_args = ea
        elif getattr(self, "model", None) in RET_NAMES:
            ea = dict(sp.extra_args or {})
            ea.setdefault("mag_ret", RET_L)
            sp.extra_args = ea
        return sp
    P.CompletionRequest.to_sampling_params = to_sampling_params


# ---------------------------------------------------------------- engine core: forced cache salt
def _patch_request():
    from vllm.v1 import request as R
    orig = R.Request.__init__
    sig = inspect.signature(orig)

    def __init__(self, *args, **kwargs):
        if args:   # positional call: generic (slow) path
            ba = sig.bind(self, *args, **kwargs)
            _salt(ba.arguments)
            orig(*ba.args, **ba.kwargs)
        else:      # Request.from_engine_core_request passes keywords only
            _salt(kwargs)
            orig(self, **kwargs)
        sp = kwargs.get("sampling_params") if not args else None
        if NOSPEC_BLOCKS and sp is not None and sp.max_tokens == 1 and (getattr(sp, "extra_args", None) or {}).keys() & {"mag_exit", "mag_judge", "mag_ret"}:
            SCORE_REQ.add(self.request_id)

    def _salt(d):
        sp = d.get("sampling_params")
        if _is_ret(sp):   # unique salt: no prefix-cache hit, so every prompt token's state is computed and read out
            import uuid
            s = d.get("cache_salt")
            u = f"mag_ret{RET_L}|{sp.extra_args.get('mag_key') or uuid.uuid4().hex}|{uuid.uuid4().hex[:8]}"
            d["cache_salt"] = u if not s else f"{u}|{s}"
        elif _is_exit(sp):
            s = d.get("cache_salt")
            d["cache_salt"] = SALT if not s else f"{SALT}|{s}"
    R.Request.__init__ = __init__


# ---------------------------------------------------------------- model: splice inside the compiled forward, eager fast path
def _patch_model():
    from vllm.model_executor.models import qwen3_5 as Q
    from vllm.distributed import get_pp_group
    inner_cls, outer_cls = Q.Qwen3_5Model, Q.Qwen3_5ForConditionalGeneration
    orig_inner = inner_cls.forward
    orig_outer = outer_cls.forward

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        mask = getattr(self, "_mag_mask", None)
        pp = get_pp_group()
        if (mask is None or getattr(self, "use_sequence_parallel", False) or self.aux_hidden_state_layers
                or not pp.is_first_rank or not pp.is_last_rank or not (self.start_layer < EXIT_L <= self.end_layer)):
            return orig_inner(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        residual = None
        h_exit = None
        for layer_idx, layer in enumerate(islice(self.layers, self.start_layer, self.end_layer), start=self.start_layer):
            hidden_states, residual = layer(positions=positions, hidden_states=hidden_states, residual=residual)
            if layer_idx + 1 == EXIT_L:
                h_exit, _ = self.norm(hidden_states.clone(), residual.clone())
            if STATE["cap_ret"] and layer_idx + 1 == RET_L:   # eager steps only (constant False when traced)
                STATE["h_ret"], _ = self.norm(hidden_states.clone(), residual.clone())
        hidden_states, _ = self.norm(hidden_states, residual)
        return torch.where(mask[: hidden_states.shape[0]], h_exit, hidden_states)
    inner_cls.forward = forward

    def outer_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if STATE["fast"]:
            ret = STATE["fast"] == "ret"
            tr = getattr(self, "_mag_trunk_ret" if ret else "_mag_trunk", None)
            if tr is not None:
                h = tr(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)
            else:
                lm = self.language_model.model
                h = inputs_embeds if inputs_embeds is not None else lm.embed_input_ids(input_ids)
                r = None
                for layer in lm.layers[:RET_L if ret else EXIT_L]:
                    h, r = layer(positions=positions, hidden_states=h, residual=r)
                h, _ = lm.norm(h, r)
            if ret:
                STATE["h_ret"] = h
            return h
        return orig_outer(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
    outer_cls.forward = outer_forward


def projection(device=None):
    """Fixed orthonormal 2560->128 read-out (seed 1234), the same as mag/_core/late.py's "proj"."""
    g = torch.Generator().manual_seed(1234)
    q, _ = torch.linalg.qr(torch.randn(2560, 128, generator=g))
    return q.to(device) if device else q


def _trunk_class(depth=EXIT_L):
    """Layers 1..depth + final norm of the loaded model (same modules, no copy), compiled on its own (model tag mag_exit).
    One class per depth, named MagExitTrunk<depth>: vLLM keys its AOT compile cache on vllm version + config + the
    forward's __qualname__ and first line, so with a shared class name the 12- and 4-layer trunks collided."""
    from torch import nn
    from vllm.compilation.decorators import support_torch_compile

    def __init__(self, *, vllm_config=None, prefix="", lm=None):
        nn.Module.__init__(self)
        self.embed_tokens = lm.embed_tokens
        self.layers = nn.ModuleList(list(lm.layers[:depth]))
        self.norm = lm.norm

    def forward(self, input_ids, positions, inputs_embeds=None):
        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        r = None
        for layer in self.layers:
            h, r = layer(positions=positions, hidden_states=h, residual=r)
        h, _ = self.norm(h, r)
        return h
    name = f"MagExitTrunk{depth}"
    for fn in (__init__, forward):
        fn.__qualname__ = f"{name}.{fn.__name__}"
    cls = type(name, (nn.Module,), {"__init__": __init__, "forward": forward, "__module__": __name__, "__qualname__": name})
    return support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1, "inputs_embeds": 0})(cls)


# ---------------------------------------------------------------- V2 GPU model runner: flags, mask, eager dispatch
def _patch_runner():
    import numpy as np
    from vllm.v1.worker.gpu import model_runner as MR
    C = MR.GPUModelRunner

    orig_load = C.load_model

    def load_model(self, *a, **k):
        out = orig_load(self, *a, **k)
        m = self.model
        lm = getattr(getattr(m, "language_model", None), "model", None)
        if lm is None:
            _log("model has no language_model.model; exit disabled")
            return out
        n = int(self.max_num_tokens) + 1024
        lm.register_buffer("_mag_mask", torch.zeros(n, 1, dtype=torch.bool, device=self.device), persistent=False)
        self._mag_lm = lm
        if FAST and COMPILE:
            from vllm.compilation.backends import set_model_tag
            from vllm.config import set_current_vllm_config
            Trunk = _trunk_class()
            with set_current_vllm_config(self.vllm_config), set_model_tag("mag_exit"):
                tr = Trunk(vllm_config=self.vllm_config, prefix="mag_exit", lm=lm)
            object.__setattr__(m, "_mag_trunk", tr)   # not a registered submodule: weights/state dict untouched
            with set_current_vllm_config(self.vllm_config), set_model_tag("mag_ret"):
                tr4 = _trunk_class(RET_L)(vllm_config=self.vllm_config, prefix="mag_ret", lm=lm)
            object.__setattr__(m, "_mag_trunk_ret", tr4)
        self._mag_P = projection().to(self.device).float()
        os.makedirs(RET_DIR, exist_ok=True)
        _log(f"exit layer {EXIT_L} fast={FAST} compile={FAST and COMPILE} names={sorted(NAMES)} salt={SALT} mask rows {n}")
        return out
    C.load_model = load_model

    orig_add = C.add_requests

    def add_requests(self, scheduler_output):
        orig_add(self, scheduler_output)
        for r in scheduler_output.scheduled_new_reqs:
            ea0 = getattr(r.sampling_params, "extra_args", None) or {}
            if ea0.get("mag_judge"):
                JUDGE_IDS.add(r.req_id)
            if _is_exit(r.sampling_params):
                EXIT_IDS.add(r.req_id)
            elif _is_ret(r.sampling_params):
                ea = r.sampling_params.extra_args
                pl = r.prompt_len if getattr(r, "prompt_len", None) else len(r.prompt_token_ids or r.prefill_token_ids)
                RET[r.req_id] = {"key": str(ea.get("mag_key") or r.req_id), "read": ea.get("mag_read", RET_READ), "plen": int(pl), "parts": []}
    C.add_requests = add_requests

    orig_rm = C._remove_request

    def _remove_request(self, req_id):
        EXIT_IDS.discard(req_id)
        JUDGE_IDS.discard(req_id)
        RET.pop(req_id, None)
        return orig_rm(self, req_id)
    C._remove_request = _remove_request

    orig_exec = C.execute_model

    def execute_model(self, scheduler_output, *a, **k):
        dummy = k.get("dummy_run", a[1] if len(a) > 1 else False)
        STATE.update(so=scheduler_output, dummy=bool(dummy), skip_spec=False, all=False, any=False, fast=False, ret_any=False, cap_ret=False, h_ret=None, meta=None)
        try:
            out = orig_exec(self, scheduler_output, *a, **k)
            if STATE["ret_any"] and STATE["h_ret"] is not None and STATE["meta"] is not None:
                _emit_ret(self, STATE["h_ret"], *STATE["meta"])
            return out
        finally:
            STATE.update(so=None, dummy=True, all=False, any=False, fast=False, ret_any=False, cap_ret=False, h_ret=None, meta=None)
    C.execute_model = execute_model

    orig_dispatch = MR.dispatch_cg_and_sync_dp

    def dispatch_cg_and_sync_dp(*a, **k):
        so = STATE["so"]
        if so is not None and not STATE["dummy"] and SKIP_SPEC and (EXIT_IDS or RET or JUDGE_IDS):
            ids0 = so.num_scheduled_tokens.keys()
            STATE["skip_spec"] = len(ids0) > 0 and all(i in EXIT_IDS or i in RET or i in JUDGE_IDS for i in ids0)
            if STATE["skip_spec"]:
                STATE["n_skip_spec"] += 1
                if STATE["n_skip_spec"] % 1000 == 1:
                    _log(f"steps without MTP draft prefill: {STATE['n_skip_spec']}")
        if so is not None and not STATE["dummy"] and (EXIT_IDS or RET):
            ids = list(so.num_scheduled_tokens.keys())
            ne = sum(1 for i in ids if i in EXIT_IDS)
            nr = sum(1 for i in ids if i in RET)
            STATE["any"] = ne > 0
            STATE["all"] = ne == len(ids) and ne > 0
            STATE["ret_any"] = nr > 0
            if STATE["all"] and FAST:
                k["need_eager"] = True
                STATE["fast"] = "exit"
            elif nr == len(ids) and nr > 0 and FAST:
                k["need_eager"] = True
                STATE["fast"] = "ret"; STATE["n_ret_fast"] += 1
            elif nr > 0:   # ret mixed with others: whole step eager, layer RET tapped in the Python forward
                k["need_eager"] = True
                STATE["cap_ret"] = True; STATE["n_ret_eager"] += 1
            if nr and (STATE["n_ret_fast"] + STATE["n_ret_eager"]) % 500 == 1:
                _log(f"ret steps fast {STATE['n_ret_fast']} eager-mixed {STATE['n_ret_eager']}")
        return orig_dispatch(*a, **k)
    MR.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp

    orig_sfc = MR.set_forward_context

    def set_forward_context(*a, **k):
        if STATE["cap_ret"]:
            k["skip_compiled"] = True
        return orig_sfc(*a, **k)
    MR.set_forward_context = set_forward_context

    if SKIP_SPEC:
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as SPM
        orig_prop = SPM.TargetDependentARSpeculator.propose

        def propose(self, input_batch, *a, **k):
            if STATE["skip_spec"] and not k.get("dummy_run"):
                return self.draft_tokens[: input_batch.num_reqs].fill_(-1)
            return orig_prop(self, input_batch, *a, **k)
        SPM.TargetDependentARSpeculator.propose = propose

    if FAST_ROPE:
        from vllm.v1.worker.gpu.mm import rope as RP
        orig_rope = RP.RopeState.init_prefill_positions
        chk = {"n": 0}

        def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features):
            if mm_features:
                return orig_rope(self, req_idx, model, prefill_token_ids, mm_features)
            n = len(prefill_token_ids)
            if chk["n"] < 3:   # check against the model's own M-RoPE positions on the first prompts
                chk["n"] += 1
                pp, dl = model.get_mrope_input_positions(prefill_token_ids, mm_features)
                ok = int(dl) == 0 and all(pp[i].tolist() == list(range(n)) for i in range(self.num_dims))
                _log(f"fast rope check n={n}: {'ok' if ok else 'MISMATCH -> fallback'}")
                if not ok:
                    RP.RopeState.init_prefill_positions = orig_rope
                    return orig_rope(self, req_idx, model, prefill_token_ids, mm_features)
            pos = list(range(n))
            self.prefill_delta.np[req_idx] = 0
            for i in range(self.num_dims):
                self.prefill_positions.stage_write(self.num_dims * req_idx + i, 0, pos)
        RP.RopeState.init_prefill_positions = init_prefill_positions

    orig_prep = C.prepare_inputs

    def prepare_inputs(self, *a, **k):
        ib = orig_prep(self, *a, **k)
        lm = getattr(self, "_mag_lm", None)
        if lm is None:
            return ib
        STATE["n_steps"] += 1
        if STATE["ret_any"]:
            STATE["meta"] = (list(ib.req_ids[: ib.num_reqs]), np.array(ib.query_start_loc_np[: ib.num_reqs + 1]))
        if STATE["any"]:
            n = ib.num_tokens_after_padding
            mc = np.zeros((n, 1), dtype=np.bool_)   # fresh pageable buffer: the H2D copy is done with it on return
            q = ib.query_start_loc_np
            for i, rid in enumerate(ib.req_ids[: ib.num_reqs]):
                if rid in EXIT_IDS:
                    mc[int(q[i]):int(q[i + 1])] = True
            lm._mag_mask[:n].copy_(torch.from_numpy(mc))
            STATE["dirty"] = True
            STATE["n_fast" if STATE["fast"] else "n_mixed"] += 1
            if (STATE["n_fast"] + STATE["n_mixed"]) % 500 == 1:
                _log(f"exit steps fast {STATE['n_fast']} mixed/graph {STATE['n_mixed']} of {STATE['n_steps']}")
        elif STATE["dirty"]:
            lm._mag_mask.zero_()
            STATE["dirty"] = False
        return ib
    C.prepare_inputs = prepare_inputs


def _emit_ret(runner, h, req_ids, q):
    """Read out the tapped layer-RET states of every ret request in this step; write <key>.npy when its prompt is done."""
    import numpy as np
    import torch.nn.functional as F
    for i, rid in enumerate(req_ids):
        st = RET.get(rid)
        if st is None:
            continue
        x = h[int(q[i]):int(q[i + 1])].float()
        v = x[:, :128] if st["read"] == "slice" else x @ runner._mag_P
        st["parts"].append(F.normalize(v, dim=-1).half().cpu().numpy())
        if sum(len(p) for p in st["parts"]) >= st["plen"]:
            arr = np.concatenate(st["parts"])[: st["plen"]]; st["parts"] = []
            tmp = os.path.join(RET_DIR, f".{st['key']}.tmp.npy")
            np.save(tmp, arr); os.replace(tmp, os.path.join(RET_DIR, f"{st['key']}.npy"))


def _patch_kv():
    """Scoring requests (max_tokens 1, never decode, no draft tokens) get num_speculative_blocks = 0 in the mamba block
    manager (align mode), so each one holds ~1 state block per GDN group instead of 1 + num_speculative_tokens."""
    if not NOSPEC_BLOCKS:
        return
    from vllm.v1.core import single_type_kv_cache_manager as M
    MM = M.MambaManager
    n = {"c": 0}

    def wrap(name, pop=False):
        orig = getattr(MM, name)

        def w(self, request_id, *a, **k):
            if request_id in SCORE_REQ and self.num_speculative_blocks:
                saved = self.num_speculative_blocks
                self.num_speculative_blocks = 0
                try:
                    return orig(self, request_id, *a, **k)
                finally:
                    self.num_speculative_blocks = saved
            return orig(self, request_id, *a, **k)
        setattr(MM, name, w)
    for name in ("get_num_blocks_to_allocate", "allocate_new_blocks", "_needs_internal_checkpoint", "remove_skipped_blocks", "pop_blocks_for_free"):
        wrap(name)
    from vllm.v1.core.sched import scheduler as S
    orig_free = S.Scheduler._free_request if hasattr(S.Scheduler, "_free_request") else None
    if orig_free is not None:
        def _free_request(self, request, *a, **k):
            try:
                return orig_free(self, request, *a, **k)
            finally:
                SCORE_REQ.discard(request.request_id)
        S.Scheduler._free_request = _free_request
    _log(f"no speculative mamba blocks for scoring requests (free hook {'on' if orig_free else 'MISSING'})")


def _patch_timing():
    """MAG_TIMING=path: append one line per scheduler/runner call (name, t0, t1, tokens, reqs) for overhead analysis."""
    path = os.environ.get("MAG_TIMING")
    if not path:
        return
    import time
    from vllm.v1.core.sched import scheduler as S
    from vllm.v1.worker.gpu import model_runner as MR
    f = open(path, "a", buffering=1)
    SYNC = os.environ.get("MAG_TIMING_SYNC") == "1"   # execute_model end = GPU done (adds a sync per step); "launch" line = CPU part

    def wrap(cls, name, info):
        orig = getattr(cls, name)

        def w(self, *a, **k):
            t0 = time.perf_counter(); out = orig(self, *a, **k)
            if SYNC and name == "execute_model":
                tc = time.perf_counter(); torch.cuda.synchronize(); t1 = time.perf_counter()
                f.write(f"launch {t0:.6f} {tc:.6f} {info(a, out)}\n")
            else:
                t1 = time.perf_counter()
            f.write(f"{name} {t0:.6f} {t1:.6f} {info(a, out)}\n")
            return out
        setattr(cls, name, w)
    tok = lambda so: f"{so.total_num_scheduled_tokens} {len(so.num_scheduled_tokens)}"
    wrap(S.Scheduler, "schedule", lambda a, out: tok(out))
    wrap(S.Scheduler, "update_from_output", lambda a, out: tok(a[0]))
    wrap(MR.GPUModelRunner, "execute_model", lambda a, out: tok(a[0]))
    wrap(MR.GPUModelRunner, "sample_tokens", lambda a, out: "0 0")
    if os.environ.get("MAG_TIMING_FINE") == "1":   # sub-steps of execute_model
        nreq = lambda a, out: f"{len(getattr(a[0], 'finished_req_ids', []) or [])} {len(a[0].num_scheduled_tokens)}"
        from vllm.v1.engine import core as CORE
        wrap(CORE.EngineCore, "preprocess_add_request", lambda a, out: "0 0")
        for nm in ("finish_requests", "free_states", "add_requests", "update_requests", "prepare_inputs"):
            wrap(MR.GPUModelRunner, nm, (lambda a, out: "0 0") if nm == "prepare_inputs" else nreq)
        from vllm.model_executor.models import qwen3_5 as Q
        wrap(Q.Qwen3_5ForConditionalGeneration, "forward", lambda a, out: "0 0")


def _patch_sched():
    """speed2, MAG_SEGREGATE=1: never mix request kinds in one engine step.  Kinds: ret (first-stage query encoding, layers
    1..4), exit (layer-12 prefilter) and full (everything else).  A mixed step costs the full 32-layer model for every token
    (exit tokens are spliced from layer 12 of the full forward; a ret token forces the whole step eager), so under concurrency
    the cheap prefilter ran at full depth in most steps.  Each step now admits one kind: ret first when pending (tiny, a search
    waits on it), otherwise exit and full alternate.  The other kinds' requests are hidden from the running list / waiting
    queue for that one schedule() call and put back unchanged (running order kept; hidden waiting requests return to the front).
    The running-slot caps are lowered by the number of hidden running requests so the slot limit still holds."""
    if os.environ.get("MAG_SEGREGATE", "0") != "1":
        return
    from vllm.v1.core.sched import scheduler as S
    orig = S.Scheduler.schedule
    st = {"last": None, "n": {"ret": 0, "exit": 0, "full": 0, "single": 0}}

    def kind(r):
        ea = getattr(r.sampling_params, "extra_args", None) if r.sampling_params is not None else None
        if ea:
            if ea.get("mag_ret"):
                return "ret"
            if ea.get("mag_exit"):
                return "exit"
        return "full"

    def schedule(self, *a, **k):
        run = list(self.running); wait = list(self.waiting)
        kinds = {kind(r) for r in run} | {kind(r) for r in wait}
        if len(kinds) <= 1:
            st["n"]["single"] += 1; st["last"] = next(iter(kinds), None)
            return orig(self, *a, **k)
        if "ret" in kinds and st["last"] != "ret":
            pick = "ret"
        else:
            rest = [x for x in ("exit", "full") if x in kinds]
            pick = rest[0] if len(rest) == 1 else ("full" if st["last"] == "exit" else "exit")
        hid_run = [r for r in run if kind(r) != pick]; hid_wait = [r for r in wait if kind(r) != pick]
        keep = set(id(r) for r in run if kind(r) == pick)
        self.running = [r for r in run if id(r) in keep]
        if hid_wait:
            self.waiting.remove_requests(hid_wait)
        m1, m2 = self.max_num_running_reqs, self.max_num_active_reqs
        self.max_num_running_reqs = m1 - len(hid_run); self.max_num_active_reqs = m2 - len(hid_run)
        try:
            out = orig(self, *a, **k)
        finally:
            self.max_num_running_reqs, self.max_num_active_reqs = m1, m2
            now = self.running; now_ids = set(id(r) for r in now); hid_ids = set(id(r) for r in hid_run)
            self.running = [r for r in run if id(r) in now_ids or id(r) in hid_ids] + [r for r in now if id(r) not in keep and id(r) not in hid_ids]
            if hid_wait:
                self.waiting.prepend_requests(hid_wait)
        st["last"] = pick; st["n"][pick] += 1
        tot = sum(st["n"].values())
        if tot % 2000 == 1:
            _log(f"segregated steps {st['n']}")
        return out
    S.Scheduler.schedule = schedule
    _log("scheduler: one request kind per step (MAG_SEGREGATE=1)")


def register():
    if "all" in _done:
        return
    _done.add("all")
    if os.environ.get("MAG_SWITCH_INTERVAL"):   # GIL switch interval (s) in every vLLM process; default Python 0.005
        import sys
        sys.setswitchinterval(float(os.environ["MAG_SWITCH_INTERVAL"]))
    if os.environ.get("MAG_PTRACE"):   # let a non-parent py-spy attach (yama ptrace_scope=1)
        import ctypes
        ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0)
    for name, fn in (("api", _patch_api), ("request", _patch_request), ("model", _patch_model), ("runner", _patch_runner), ("timing", _patch_timing), ("kv", _patch_kv), ("sched", _patch_sched)):
        try:
            fn()
            _done.add(name)
        except Exception as e:  # the API server process has no GPU runner, etc.
            _log(f"patch {name} skipped: {type(e).__name__}: {e}")
    _log(f"mag_exit registered in pid {os.getpid()}: {sorted(_done - {'all'})}")


# ---------------------------------------------------------------- API server: batched scoring route (endpoint plugin)
class MagScorePlugin:
    """POST /mag/score {"model": "point12"|"point", "prefix": [ids], "docs": [[ids], ...], "yes": id, "no": id}
    -> {"scores": [logprob(yes) - logprob(no) per doc], "prompt_tokens": n}. Each doc is one engine request (prefix + doc),
    exactly as one prompt of /v1/completions with max_tokens 1, logprobs 2, allowed_token_ids [yes, no]; the OpenAI
    request/response layer (pydantic, per-prompt JSON, detokenizer) is skipped. Enabled with VLLM_PLUGINS=mag_exit,mag_score."""
    name = "mag_score"
    required_tasks = None

    def attach_router(self, app):
        from fastapi import Request
        from fastapi.responses import JSONResponse

        @app.post("/mag/score")
        async def mag_score(raw: Request):
            import asyncio
            import uuid
            from vllm import SamplingParams
            b = await raw.json()
            ec = raw.app.state.engine_client
            model, pre, docs = b.get("model", "point"), list(b.get("prefix") or []), b["docs"]
            yes, no = int(b["yes"]), int(b["no"])
            ea = {"mag_exit": EXIT_L} if model in NAMES else ({"mag_judge": 1} if model in JUDGE_NAMES else {})
            rid = uuid.uuid4().hex

            async def one(i, d):
                sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=2, allowed_token_ids=[yes, no],
                                    detokenize=False, extra_args=dict(ea))
                last = None
                async for out in ec.generate({"prompt_token_ids": pre + list(d)}, sp, f"mag-{rid}-{i}"):
                    last = out
                lp = last.outputs[0].logprobs[0]
                g = lambda t: max(lp[t].logprob, -9999.0) if t in lp else -30.0   # same as the completions client
                return g(yes) - g(no), len(last.prompt_token_ids)
            if b.get("warm", os.environ.get("MAG_SCORE_WARM", "0") == "1") and len(pre) > 0 and len(docs) > 1:
                # the bare shared prefix first: its state at the block boundary is cached before the passages are
                # scheduled, so no passage request waits for (or recomputes) the prefix
                await one("p", [])
            res = await asyncio.gather(*(one(i, d) for i, d in enumerate(docs)))
            return JSONResponse({"scores": [r[0] for r in res], "prompt_tokens": sum(r[1] for r in res)})

    async def init_state(self, engine_client, state, args):
        return None

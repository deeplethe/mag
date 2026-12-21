"""Paths and pipeline settings. Every path comes from an environment variable so nothing is tied to one machine.

MAG_MODEL         merged MAG weights: agent, pointwise judge, selector, repair writer, the layer-12 prefilter and the
                  first-4-layer first stage - one set of weights in one vLLM engine (default DeepLethe/MAG-4B, a Hugging Face id or a local path)
MAG_ENGINE        one (default): one vLLM engine with the mag_exit plugin (mag/vllm_plugin) serving agent/point/list/fix
                  plus point12 (layer-12 exit = prefilter) and ret4 (layers 1..4 = first-stage encoder)
                  two: the old layout - a second vLLM with a 12-layer copy (MAG_MODEL_L12) and the first stage in the
                  tool server process (torch)
MAG_LATE_CKPT     first stage; default "MAG_MODEL|slice" (layer-4 state after the final norm, first 128 dims, no head).
                  Also "MERGED|proj", "MERGED_DIR|ret_head.pt" (trained head) or a LoRA + heads checkpoint (old models)
MAG_FIRST_STAGE   engine (default with MAG_ENGINE=one and a |slice or |proj read-out): queries and passages are encoded by
                  the engine's model ret4; torch: in the tool server (a second copy of the first 4 layers, ~1.5 GB)
MAG_MODEL_L12     MAG_ENGINE=two only: the first 12 layers of the same weights (see README for how it is made)
MAG_LATE_ADAPTER  adapter the old (LoRA + heads) first-stage scorer was trained on top of
MAG_PLUGIN_DIR    the vLLM plugin folder put on the engine's PYTHONPATH (default: mag/vllm_plugin of this package)
MAG_VCACHE        optional VLLM_CACHE_ROOT for the engine (torch.compile cache); default vLLM's own (~/.cache/vllm)
MAG_BASE          base model id or path, used for the tokenizer (default Qwen/Qwen3.5-4B)
MAG_GPU           GPU index for all services (default 0);  MAG_PORT_BASE  first of the four ports used (default 9600)
MAG_ANSWER_ADAPTER  the MAG LoRA with its B matrices negated (`mag answer-adapter`): served on the merged weights it gives
                  back the base model, which writes the chat answers; searches keep the merged weights at full speed
MAG_ANSWER_MODEL  served name of the model that writes chat answers (default "base": the base weights without the MAG LoRA)
MAG_IMAGE_CKPT    optional, off by default: a page-image retriever for PDF pages in the file library (e.g.
                  runs/imgret/full_k16/best.pt: first 16 layers + vision tower + own LoRA/head, fused into the first stage
                  as z(text) + 1.0 z(image)). An extra model; loaded only when set and the library has PDF pages.
MAG_IMAGE_GPU     GPU for the page-image retriever (default: MAG_GPU). It needs ~7 GB: on one 24 GB card next to the two
                  vLLM services that means lowering their memory shares.
MAG_IMAGE_LOCK    optional lock file held while the page-image retriever is loaded (skipped when another job holds it)
MAG_TRANSCRIBE    1 (default) / 0: scanned PDF pages in the file library are transcribed by the base model (the "base" LoRA
                  of MAG_ANSWER_ADAPTER) and then searched as text. The full model's vLLM then takes one image per request.
MAG_TRANSCRIBE_URL  model server for transcription (default: the full model's vLLM)
MAG_TRANSCRIBE_WORKERS  transcription requests at once (default 6); fewer slows live searches less
"""
import os
from dataclasses import dataclass, field


def env(name, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


@dataclass
class Config:
    model: str = field(default_factory=lambda: env("MAG_MODEL", "DeepLethe/MAG-4B"))
    engine: str = field(default_factory=lambda: env("MAG_ENGINE", "one"))   # one: single vLLM + plugin; two: + a 12-layer copy
    answer_adapter: str = field(default_factory=lambda: env("MAG_ANSWER_ADAPTER", ""))
    model_l12: str = field(default_factory=lambda: env("MAG_MODEL_L12", ""))   # "" -> MAG_MODEL (one engine: the layer-12 exit)
    late_ckpt: str = field(default_factory=lambda: env("MAG_LATE_CKPT", ""))   # "" -> MAG_MODEL|slice
    first_stage: str = field(default_factory=lambda: env("MAG_FIRST_STAGE", "engine"))
    plugin_dir: str = field(default_factory=lambda: env("MAG_PLUGIN_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vllm_plugin")))
    vcache: str = field(default_factory=lambda: env("MAG_VCACHE", ""))
    late_adapter: str = field(default_factory=lambda: env("MAG_LATE_ADAPTER", "runs/agent/hp8_grpo/adapter_40"))
    base: str = field(default_factory=lambda: env("MAG_BASE", "Qwen/Qwen3.5-4B"))
    gpu: str = field(default_factory=lambda: env("MAG_GPU", "0"))
    image_ckpt: str = field(default_factory=lambda: env("MAG_IMAGE_CKPT", ""))
    image_gpu: str = field(default_factory=lambda: env("MAG_IMAGE_GPU", ""))
    image_lock: str = field(default_factory=lambda: env("MAG_IMAGE_LOCK", ""))
    transcribe: bool = field(default_factory=lambda: env("MAG_TRANSCRIBE", "1") not in ("0", "false", "no"))
    transcribe_url: str = field(default_factory=lambda: env("MAG_TRANSCRIBE_URL", ""))
    transcribe_workers: int = field(default_factory=lambda: int(env("MAG_TRANSCRIBE_WORKERS", "6")))   # requests at once: searches share the server
    port_base: int = field(default_factory=lambda: int(env("MAG_PORT_BASE", "9600")))
    vllm: str = field(default_factory=lambda: env("MAG_VLLM", "vllm"))
    mem_main: float = 0.48          # vLLM memory share of the engine (one engine: everything; the rest: index, tool server)
    mem_l12: float = 0.2            # MAG_ENGINE=two only: the 12-layer copy
    mtp: int = 3                    # MTP speculative tokens
    # stages (the reported single-GPU configuration, final_jj.sh MODE two)
    judge_candidates: int = 100     # hybrid first stage -> layer-12 prefilter over this many
    judge_keep: int = 20            # the prefilter's best go to the full model
    hyb_w: float = 0.3              # z(late) + hyb_w * z(BM25)
    select_w: float = 1.0           # selector fusion weight of the pointwise z (0.5 = the zero-cost variant tested later)
    select_tail: str = ""           # "" = seq4 order; "tail_max" = the tail variant tested later
    select_perms: int = 2
    # chat: the answer is written by the base model from the top passages of the search
    answer_model: str = field(default_factory=lambda: env("MAG_ANSWER_MODEL", "base"))
    answer_passages: int = 10       # passages shown to the answer model (at most; fewer when k is smaller)
    answer_max_tokens: int = 1024
    # chat: the search is "unrelated" (the library has nothing on it) when even the best pointwise score of the pool is
    # below this. Scores are the judge's chain-conditioned yes-no logit. Calibrated 12-13 on musique_dev: the best score
    # of 63 answerable questions >= -0.875 (mostly 4-7), of 20 out-of-library questions <= -2.5 (mostly -9..-4)
    unrelated_below: float = -1.5

    def __post_init__(self):
        if self.engine not in ("one", "two"):
            raise ValueError(f"MAG_ENGINE={self.engine}: one or two")
        if not self.model_l12:   # one engine: the prefilter is the layer-12 exit of MAG_MODEL (no separate copy)
            self.model_l12 = self.model if self.engine == "one" else os.path.join(os.path.dirname(self.model.rstrip("/")), "l12_" + os.path.basename(self.model.rstrip("/")).replace("merged_", ""))
        if not self.late_ckpt:
            self.late_ckpt = f"{self.model}|slice"
        if self.engine == "two" or self.late_ckpt.split("|")[-1] not in ("slice", "proj"):
            self.first_stage = "torch"   # the engine's ret4 reads out layer 4 of MAG_MODEL head-free; anything else runs in torch

    @property
    def one(self):
        return self.engine == "one"

    @property
    def model_l(self):   # alias kept for callers that name the prefilter model this way
        return self.model_l12

    def role(self, name):
        """Served name for a pipeline role (agent, point, list, fix)."""
        return name

    @property
    def ports(self):
        b = self.port_base
        return {"main": b, "l12": b + 1, "env": b + 2, "api": b + 3}

    @property
    def url(self):
        return f"http://127.0.0.1:{self.ports['main']}/v1"

    @property
    def url_l12(self):   # the prefilter's server: the engine itself (model point12) unless MAG_ENGINE=two
        return self.url if self.one else f"http://127.0.0.1:{self.ports['l12']}/v1"

    @property
    def prefilter(self):   # URL#model of the layer-12 prefilter
        return f"{self.url}#point12" if self.one else f"{self.url_l12}#point"

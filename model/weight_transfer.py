from typing import Dict, Tuple, Optional, List, Any

import torch
import torch.nn as nn
from .configs import ModelConfig


def _safe_copy_param(target: nn.Parameter, source: torch.Tensor) -> bool:
    if target.shape == source.shape:
        with torch.no_grad():
            target.copy_(source)
        return True
    return False


def _copy_linear(linear: nn.Linear, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> Tuple[bool, bool]:
    ok_w = _safe_copy_param(linear.weight, weight)
    ok_b = True
    if getattr(linear, "bias", None) is not None and bias is not None:
        ok_b = _safe_copy_param(linear.bias, bias)
    return ok_w, ok_b


def extract_llama_state_dict(hf_llama: nn.Module) -> Dict[str, torch.Tensor]:
    """Flatten relevant LLaMA weights into a simple dict for mapping.

    Expected keys from HF LLaMA:
    - model.embed_tokens.weight
    - model.layers.{i}.input_layernorm.weight
    - model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight
    - model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight
    - model.layers.{i}.post_attention_layernorm.weight
    - model.norm.weight
    - lm_head.weight (optional)
    """
    sd = hf_llama.state_dict()
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        # Only keep weights (skip biases)
        if not isinstance(v, torch.Tensor):
            continue
        if any(seg in k for seg in (
            "embed_tokens.weight",
            "input_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "post_attention_layernorm.weight",
            "model.norm.weight",
            "lm_head.weight",
        )):
            out[k] = v
    return out


def init_decoder_from_llama(student: nn.Module, llama_state: Dict[str, torch.Tensor]) -> Dict[str, List[str]]:
    """In-place initialize DecoderModel from an extracted LLaMA state.

    Mapping assumptions:
    - tok_embeddings.weight <- model.embed_tokens.weight
    - block.attn: wq,wk,wv,wo <- self_attn.{q,k,v,o}_proj.weight
    - block.ff: our FFN is SiLU(w1(x)) * w3(x) -> w2
      Map: w1 <- mlp.gate_proj, w3 <- mlp.up_proj, w2 <- mlp.down_proj
    - RMSNorm: attn_norm <- input_layernorm, ffn_norm <- post_attention_layernorm
    - final norm <- model.norm.weight
    - output <- lm_head.weight if present else embed_tokens.weight

    Returns a report dict of successes and skips.
    """
    report: Dict[str, List[str]] = {"copied": [], "skipped": []}

    def _mark(ok: bool, name: str):
        (report["copied"] if ok else report["skipped"]).append(name)

    # Embeddings
    emb_w = llama_state.get("model.embed_tokens.weight")
    if emb_w is not None and hasattr(student, "tok_embeddings") and hasattr(student.tok_embeddings, "weight"):
        ok = _safe_copy_param(student.tok_embeddings.weight, emb_w)
        _mark(ok, "tok_embeddings.weight")
    else:
        _mark(False, "tok_embeddings.weight")

    # Layers
    if not hasattr(student, "layers"):
        return report

    num_student = len(student.layers)
    # find teacher layer indices that exist
    # teacher uses model.layers.{i}.
    for i in range(num_student):
        prefix = f"model.layers.{i}."
        blk = student.layers[i]

        # Norms
        in_norm_w = llama_state.get(prefix + "input_layernorm.weight")
        pa_norm_w = llama_state.get(prefix + "post_attention_layernorm.weight")
        if in_norm_w is not None and hasattr(blk, "attn_norm") and hasattr(blk.attn_norm, "weight"):
            ok = _safe_copy_param(blk.attn_norm.weight, in_norm_w)
            _mark(ok, f"layers.{i}.attn_norm.weight")
        else:
            _mark(False, f"layers.{i}.attn_norm.weight")
        if pa_norm_w is not None and hasattr(blk, "ffn_norm") and hasattr(blk.ffn_norm, "weight"):
            ok = _safe_copy_param(blk.ffn_norm.weight, pa_norm_w)
            _mark(ok, f"layers.{i}.ffn_norm.weight")
        else:
            _mark(False, f"layers.{i}.ffn_norm.weight")

        # Attention
        q_w = llama_state.get(prefix + "self_attn.q_proj.weight")
        k_w = llama_state.get(prefix + "self_attn.k_proj.weight")
        v_w = llama_state.get(prefix + "self_attn.v_proj.weight")
        o_w = llama_state.get(prefix + "self_attn.o_proj.weight")
        attn = getattr(blk, "attn", None)
        if attn is not None and hasattr(attn, "wq") and hasattr(attn, "wk") and hasattr(attn, "wv") and hasattr(attn, "wo"):
            _mark(_copy_linear(attn.wq, q_w)[0] if q_w is not None else False, f"layers.{i}.attn.wq.weight")
            _mark(_copy_linear(attn.wk, k_w)[0] if k_w is not None else False, f"layers.{i}.attn.wk.weight")
            _mark(_copy_linear(attn.wv, v_w)[0] if v_w is not None else False, f"layers.{i}.attn.wv.weight")
            _mark(_copy_linear(attn.wo, o_w)[0] if o_w is not None else False, f"layers.{i}.attn.wo.weight")
        else:
            _mark(False, f"layers.{i}.attn.*")

        # MLP mapping (gate, up, down) -> (w1, w3, w2)
        gate_w = llama_state.get(prefix + "mlp.gate_proj.weight")
        up_w = llama_state.get(prefix + "mlp.up_proj.weight")
        down_w = llama_state.get(prefix + "mlp.down_proj.weight")
        ff = getattr(blk, "ff", None)
        # ff may be FeedForward or AdaptiveFFN; only handle FeedForward with w1,w2,w3
        if ff is not None and hasattr(ff, "w1") and hasattr(ff, "w2") and hasattr(ff, "w3"):
            _mark(_copy_linear(ff.w1, gate_w)[0] if gate_w is not None else False, f"layers.{i}.ff.w1.weight")
            _mark(_copy_linear(ff.w3, up_w)[0] if up_w is not None else False, f"layers.{i}.ff.w3.weight")
            _mark(_copy_linear(ff.w2, down_w)[0] if down_w is not None else False, f"layers.{i}.ff.w2.weight")
        else:
            _mark(False, f"layers.{i}.ff.*")

    # Final norm
    fnorm = llama_state.get("model.norm.weight") or llama_state.get("model.model.norm.weight")
    if fnorm is not None and hasattr(student, "norm") and hasattr(student.norm, "weight"):
        ok = _safe_copy_param(student.norm.weight, fnorm)
        _mark(ok, "norm.weight")
    else:
        _mark(False, "norm.weight")

    # Output head
    lm_head = llama_state.get("lm_head.weight")
    if lm_head is None:
        lm_head = llama_state.get("model.embed_tokens.weight")
    if lm_head is not None and hasattr(student, "output") and hasattr(student.output, "weight"):
        ok = _safe_copy_param(student.output.weight, lm_head)
        _mark(ok, "output.weight")
    else:
        _mark(False, "output.weight")

    return report


def summarize_transfer_report(report: Dict[str, List[str]]) -> str:
    copied = len(report.get("copied", []))
    skipped = len(report.get("skipped", []))
    return f"weights copied: {copied}, skipped: {skipped}"



def _get_hf_llama_config(hf_model: nn.Module) -> Any:
    cfg = getattr(hf_model, "config", None)
    if cfg is None:
        raise ValueError("HF model has no .config; cannot assert compatibility")
    return cfg


def assert_llama_compat(student_cfg: ModelConfig, hf_cfg: Any) -> None:
    # Only enforce architecture knobs required for direct mapping; sizes can differ and will be skipped safely
    if student_cfg.attention_type != "mha":
        raise AssertionError("attention_type must be 'mha' for LLaMA transfer")
    if student_cfg.norm_type != "rms":
        raise AssertionError("norm_type must be 'rms' for LLaMA transfer")
    if student_cfg.use_adaptive_ffn or student_cfg.use_dynamic_routing_ffn or student_cfg.use_smart_dense_ffn:
        raise AssertionError("disable adaptive/dynamic/smart FFN for direct weight transfer")
    # MoE replaces FFN modules and prevents direct mapping
    try:
        if getattr(student_cfg.moe, "enabled", False):
            raise AssertionError("disable MoE for direct weight transfer")
    except Exception:
        pass


@torch.no_grad()
def prepare_student_from_hf_llama(
    student: nn.Module,
    student_cfg: ModelConfig,
    hf_model_or_client: Any,
) -> Dict[str, List[str]]:
    """Assert config compatibility, extract HF LLaMA weights, initialize student, and return report.

    hf_model_or_client: AutoModelForCausalLM, or an object with a `.model` attribute.
    """
    hf_model = getattr(hf_model_or_client, "model", hf_model_or_client)
    cfg = _get_hf_llama_config(hf_model)
    assert_llama_compat(student_cfg, cfg)
    llama_state = extract_llama_state_dict(hf_model)
    report = init_decoder_from_llama(student, llama_state)
    return report


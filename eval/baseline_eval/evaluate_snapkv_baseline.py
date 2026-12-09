#!/usr/bin/env python3
"""Lightweight SnapKV baseline evaluator for AtFree/Qasper JSONL.

This script evaluates full-context inference with SnapKV enabled. It reuses the
AtFree evaluator's prompt construction, generation timing, metrics, resume, and
summary logic, while replacing only the model loading path with SnapKV's
monkeypatch + compression configuration. Upstream SnapKV supports Llama/Mistral/
Mixtral; this script also includes a best-effort Qwen2/Qwen2.5 FlashAttention2
runtime patch to minimize engineering cost.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.atfree_eval.evaluate_atfree_optimized import (  # noqa: E402
    DEFAULT_INPUT,
    SpanPolicyConfig,
    append_jsonl,
    best_reference_scores,
    build_final_prompt,
    clean_generated_answer,
    collect_runtime_diagnostics,
    compute_prediction_homogeneity,
    estimate_source_prompt_tokens,
    evaluate_mode,
    generate_answer,
    load_jsonl,
    log_event,
    maybe_apply_chat_template,
    mean_numeric,
    prepare_items,
    recover_target_texts,
    reset_runtime_diagnostics,
    select_context,
    sint,
    token_count,
    truncate_prompt_middle_official,
    write_json,
)


def parse_number_or_list(raw: str | None, cast=float) -> Any:
    if raw is None or raw == "":
        return None
    raw = raw.strip()
    if raw.startswith("["):
        return json.loads(raw)
    return cast(raw)


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    q = min(max(float(q), 0.0), 1.0)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def replace_qwen2_for_snapkv(snapkv_root: str | Path) -> None:
    """Patch Qwen2FlashAttention2.forward() to apply SnapKV compression at prefill time.

    Works with transformers==4.37.x (snapkv environment).

    Key design:
    - Prefill: compute importance scores, store COMPRESSED KV in cache,
      but run flash_attn on the FULL sequence (correct causal mask).
    - Decode: read compressed KV from cache normally.
    """
    import importlib.util
    import math
    import warnings
    import torch
    import torch.nn.functional as F

    root = Path(snapkv_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    candidate_paths = [
        root / "snapkv" / "monkeypatch" / "snapkv_utils.py",
        root / "snapkv_utils.py",
    ]
    snapkv_utils_path = next((p for p in candidate_paths if p.exists()), None)
    if snapkv_utils_path is None:
        raise FileNotFoundError(
            "Cannot find snapkv_utils.py under SNAPKV_ROOT. Tried: "
            + ", ".join(str(p) for p in candidate_paths)
        )
    spec = importlib.util.spec_from_file_location("snapkv_qwen2_utils", snapkv_utils_path)
    snapkv_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapkv_utils)
    init_snapkv = snapkv_utils.init_snapkv
    replace_qwen2_for_snapkv._init_snapkv = init_snapkv

    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2FlashAttention2,
        apply_rotary_pos_emb,
        repeat_kv,
    )

    def forward_qwen2_snapkv(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        **kwargs,
    ):
        if "padding_mask" in kwargs:
            warnings.warn("Passing `padding_mask` is deprecated, use `attention_mask` instead.")
            attention_mask = kwargs.pop("padding_mask")

        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads,           self.head_dim).transpose(1, 2)
        key_states   = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_seq_length(self.layer_idx)
        rotary_seq_len = max(kv_seq_len, position_ids[:, -1].max().item()) + 1
        cos, sin = self.rotary_emb(value_states, seq_len=rotary_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            is_prefill = (q_len > 1)

            if is_prefill and q_len > self.kv_cluster.max_capacity_prompt:
                window  = self.kv_cluster.window_size
                kernel  = self.kv_cluster.kernel_size
                pooling = self.kv_cluster.pooling
                max_cap = self.kv_cluster.max_capacity_prompt
                nkv     = self.num_key_value_heads
                hdim    = self.head_dim

                key_rep = repeat_kv(key_states, self.num_key_value_groups)
                attn_w = torch.matmul(
                    query_states[..., -window:, :], key_rep.transpose(2, 3)
                ) / math.sqrt(hdim)
                causal = torch.full((window, window), torch.finfo(attn_w.dtype).min, device=attn_w.device)
                cond = torch.arange(window, device=attn_w.device)
                causal.masked_fill_(cond < (cond + 1).view(window, 1), 0)
                attn_w[:, :, -window:, -window:] += causal[None, None]
                attn_w = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(key_states.dtype)
                scores = attn_w[:, :, -window:, :-window].sum(dim=2)

                if pooling == "avgpool":
                    scores = F.avg_pool1d(scores, kernel_size=kernel, padding=kernel // 2, stride=1)
                else:
                    scores = F.max_pool1d(scores, kernel_size=kernel, padding=kernel // 2, stride=1)

                scores = scores.view(bsz, nkv, self.num_key_value_groups, scores.shape[-1]).mean(dim=2)
                keep = max_cap - window
                idx     = scores.topk(keep, dim=-1).indices.sort(dim=-1).values
                idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, hdim)

                k_comp = torch.cat([
                    key_states  [:, :, :-window, :].gather(2, idx_exp).contiguous(),
                    key_states  [:, :, -window:, :].contiguous(),
                ], dim=2).contiguous()
                v_comp = torch.cat([
                    value_states[:, :, :-window, :].gather(2, idx_exp).contiguous(),
                    value_states[:, :, -window:, :].contiguous(),
                ], dim=2).contiguous()
                past_key_value.update(k_comp, v_comp, self.layer_idx, cache_kwargs)

                key_full   = repeat_kv(key_states,   self.num_key_value_groups)
                value_full = repeat_kv(value_states, self.num_key_value_groups)
                attn_output = self._flash_attention_forward(
                    query_states.transpose(1, 2),
                    key_full.transpose(1, 2),
                    value_full.transpose(1, 2),
                    attention_mask, q_len, dropout=0.0,
                )
                attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
                return self.o_proj(attn_output), None, past_key_value

            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states   = repeat_kv(key_states,   self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        attn_output = self._flash_attention_forward(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            attention_mask, q_len, dropout=0.0,
        )
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        return self.o_proj(attn_output), None, past_key_value

    Qwen2FlashAttention2.forward = forward_qwen2_snapkv
    print("[SnapKV] Patched Qwen2FlashAttention2.forward for KV compression", flush=True)




def replace_qwen3_for_snapkv(snapkv_root: str | Path) -> None:
    """Patch Qwen3Attention.forward() to apply SnapKV compression at prefill time.

    In transformers>=4.51, Qwen3 uses a unified ``Qwen3Attention`` class and
    dispatches to eager/flash attention internally. We intercept that class
    directly. Sliding-window layers are skipped because their KV cache is
    already bounded by design.
    """
    import importlib.util
    import math
    import torch
    import torch.nn.functional as F

    root = Path(snapkv_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    candidate_paths = [
        root / "snapkv" / "monkeypatch" / "snapkv_utils.py",
        root / "snapkv_utils.py",
    ]
    snapkv_utils_path = next((p for p in candidate_paths if p.exists()), None)
    if snapkv_utils_path is None:
        raise FileNotFoundError(
            "Cannot find snapkv_utils.py under SNAPKV_ROOT. Tried: "
            + ", ".join(str(p) for p in candidate_paths)
        )
    spec = importlib.util.spec_from_file_location("snapkv_qwen3_utils", snapkv_utils_path)
    snapkv_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapkv_utils)
    init_snapkv = snapkv_utils.init_snapkv
    replace_qwen3_for_snapkv._init_snapkv = init_snapkv

    from transformers.models.qwen3.modeling_qwen3 import (
        Qwen3Attention,
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        eager_attention_forward,
        repeat_kv,
    )

    _original_forward = Qwen3Attention.forward

    def forward_qwen3_snapkv(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        is_sliding = getattr(self, "sliding_window", None) is not None and self.sliding_window > 0
        if is_sliding or not hasattr(self, "kv_cluster"):
            return _original_forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        bsz = input_shape[0]
        q_len = input_shape[1]

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            is_prefill = (q_len > 1)

            if is_prefill and q_len > self.kv_cluster.max_capacity_prompt:
                window = self.kv_cluster.window_size
                kernel = self.kv_cluster.kernel_size
                pooling = self.kv_cluster.pooling
                max_cap = self.kv_cluster.max_capacity_prompt
                nkv = self.config.num_key_value_heads
                hdim = self.head_dim

                key_rep = repeat_kv(key_states, self.num_key_value_groups)
                attn_w = torch.matmul(
                    query_states[..., -window:, :], key_rep.transpose(2, 3)
                ) * self.scaling
                causal = torch.full((window, window), torch.finfo(attn_w.dtype).min, device=attn_w.device)
                cond = torch.arange(window, device=attn_w.device)
                causal.masked_fill_(cond < (cond + 1).view(window, 1), 0)
                attn_w[:, :, -window:, -window:] += causal[None, None]
                attn_w = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(key_states.dtype)
                scores = attn_w[:, :, -window:, :-window].sum(dim=2)

                if pooling == "avgpool":
                    scores = F.avg_pool1d(scores, kernel_size=kernel, padding=kernel // 2, stride=1)
                else:
                    scores = F.max_pool1d(scores, kernel_size=kernel, padding=kernel // 2, stride=1)

                scores = scores.view(bsz, nkv, self.num_key_value_groups, scores.shape[-1]).mean(dim=2)
                keep = max_cap - window
                idx = scores.topk(keep, dim=-1).indices.sort(dim=-1).values
                idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, hdim)

                k_comp = torch.cat([
                    key_states[:, :, :-window, :].gather(2, idx_exp).contiguous(),
                    key_states[:, :, -window:, :].contiguous(),
                ], dim=2).contiguous()
                v_comp = torch.cat([
                    value_states[:, :, :-window, :].gather(2, idx_exp).contiguous(),
                    value_states[:, :, -window:, :].contiguous(),
                ], dim=2).contiguous()
                past_key_values.update(k_comp, v_comp, self.layer_idx, cache_kwargs)

                key_full = repeat_kv(key_states, self.num_key_value_groups)
                value_full = repeat_kv(value_states, self.num_key_value_groups)
                attention_interface = eager_attention_forward
                if self.config._attn_implementation != "eager":
                    attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
                attn_output, attn_weights = attention_interface(
                    self,
                    query_states,
                    key_full,
                    value_full,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    sliding_window=self.sliding_window,
                    **kwargs,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = self.o_proj(attn_output)
                return attn_output, attn_weights

            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    Qwen3Attention.forward = forward_qwen3_snapkv
    print("[SnapKV] Patched Qwen3Attention.forward for KV compression (full-attn layers only)", flush=True)


def replace_llama3_for_snapkv(snapkv_root: str | Path) -> None:
    """Patch LlamaAttention.forward() for SnapKV on transformers >= 4.43 (Llama-3.x).

    New transformers unified LlamaFlashAttention2 into LlamaAttention; the
    forward signature also changed (uses Cache objects, no explicit sin/cos).
    This patch mirrors replace_qwen3_for_snapkv which handles the same pattern.
    """
    import importlib.util
    import math
    import torch
    import torch.nn.functional as F

    root = Path(snapkv_root).resolve()
    candidate_paths = [
        root / "snapkv" / "monkeypatch" / "snapkv_utils.py",
        root / "snapkv_utils.py",
    ]
    snapkv_utils_path = next((p for p in candidate_paths if p.exists()), None)
    if snapkv_utils_path is None:
        raise FileNotFoundError(
            "Cannot find snapkv_utils.py under SNAPKV_ROOT. Tried: "
            + ", ".join(str(p) for p in candidate_paths)
        )
    spec = importlib.util.spec_from_file_location("snapkv_llama3_utils", snapkv_utils_path)
    snapkv_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapkv_utils)
    init_snapkv = snapkv_utils.init_snapkv
    replace_llama3_for_snapkv._init_snapkv = init_snapkv

    from transformers.models.llama.modeling_llama import (
        LlamaAttention,
        apply_rotary_pos_emb,
        repeat_kv,
    )

    def forward_llama3_snapkv(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()

        num_heads     = self.config.num_attention_heads
        num_kv_heads  = self.config.num_key_value_heads
        head_dim      = self.head_dim
        hidden_size   = self.config.hidden_size

        query_states = self.q_proj(hidden_states).view(bsz, q_len, num_heads,    head_dim).transpose(1, 2)
        key_states   = self.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
        else:
            cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        is_prefill = (past_key_values is None or
                      past_key_values.get_seq_length(self.layer_idx) == 0)

        if (is_prefill
                and past_key_values is not None
                and hasattr(self, "kv_cluster")
                and q_len > self.kv_cluster.max_capacity_prompt):
            window  = self.kv_cluster.window_size
            kernel  = self.kv_cluster.kernel_size
            pooling = self.kv_cluster.pooling
            max_cap = self.kv_cluster.max_capacity_prompt
            nkv     = num_kv_heads
            hdim    = head_dim

            key_rep = repeat_kv(key_states, self.num_key_value_groups)
            attn_w = torch.matmul(
                query_states[..., -window:, :], key_rep.transpose(2, 3)
            ) / math.sqrt(hdim)
            causal = torch.full((window, window), torch.finfo(attn_w.dtype).min, device=attn_w.device)
            cond = torch.arange(window, device=attn_w.device)
            causal.masked_fill_(cond < (cond + 1).view(window, 1), 0)
            attn_w[:, :, -window:, -window:] += causal[None, None]
            attn_w = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(key_states.dtype)
            scores = attn_w[:, :, -window:, :-window].sum(dim=2)

            if pooling == "avgpool":
                scores = F.avg_pool1d(scores, kernel_size=kernel, padding=kernel // 2, stride=1)
            else:
                scores = F.max_pool1d(scores, kernel_size=kernel, padding=kernel // 2, stride=1)

            scores = scores.view(bsz, nkv, self.num_key_value_groups, scores.shape[-1]).mean(dim=2)
            keep = max_cap - window
            idx     = scores.topk(keep, dim=-1).indices.sort(dim=-1).values
            idx_exp = idx.unsqueeze(-1).expand(-1, -1, -1, hdim)

            k_comp = torch.cat([
                key_states  [:, :, :-window, :].gather(2, idx_exp).contiguous(),
                key_states  [:, :, -window:, :].contiguous(),
            ], dim=2).contiguous()
            v_comp = torch.cat([
                value_states[:, :, :-window, :].gather(2, idx_exp).contiguous(),
                value_states[:, :, -window:, :].contiguous(),
            ], dim=2).contiguous()

            cache_kwargs = {}
            past_key_values.update(k_comp, v_comp, self.layer_idx, cache_kwargs)
            if hasattr(past_key_values, "_seen_tokens"):
                past_key_values._seen_tokens = q_len

            # Run attention on full (uncompressed) KV for the prefill output,
            # using SDPA to avoid OOM on long sequences.
            key_full   = repeat_kv(key_states,   self.num_key_value_groups)
            value_full = repeat_kv(value_states, self.num_key_value_groups)
            attn_output = F.scaled_dot_product_attention(
                query_states, key_full, value_full,
                attn_mask=attention_mask[:, :, :, :key_full.shape[-2]] if attention_mask is not None else None,
                dropout_p=0.0,
                is_causal=(attention_mask is None),
            )
            attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, hidden_size)
            return self.o_proj(attn_output), None

        elif past_key_values is not None:
            cache_kwargs = {}
            if cache_position is not None:
                cache_kwargs["cache_position"] = cache_position
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states   = repeat_kv(key_states,   self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_output = F.scaled_dot_product_attention(
            query_states, key_states, value_states,
            attn_mask=attention_mask[:, :, :, :key_states.shape[-2]] if attention_mask is not None else None,
            dropout_p=0.0,
            is_causal=(attention_mask is None and q_len > 1),
        )
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, hidden_size)
        return self.o_proj(attn_output), None

    LlamaAttention.forward = forward_llama3_snapkv
    replace_llama3_for_snapkv._init_snapkv = init_snapkv
    print("[SnapKV] Patched LlamaAttention.forward for Llama-3.x KV compression", flush=True)


def enable_snapkv(snapkv_root, family):
    root = Path(snapkv_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if family == "qwen2":
        replace_qwen2_for_snapkv(root)
        return
    if family == "qwen3":
        replace_qwen3_for_snapkv(root)
        return
    import types
    if "snapkv" not in sys.modules:
        pkg = types.ModuleType("snapkv")
        pkg.__path__ = [str(root / "snapkv")]
        sys.modules["snapkv"] = pkg
    if "snapkv.monkeypatch" not in sys.modules:
        subpkg = types.ModuleType("snapkv.monkeypatch")
        subpkg.__path__ = [str(root / "snapkv" / "monkeypatch")]
        sys.modules["snapkv.monkeypatch"] = subpkg
    from snapkv.monkeypatch.monkeypatch import replace_llama, replace_mistral, replace_mixtral
    if family == "llama":
        # Always use the inline patch for Llama; the upstream replace_llama() also
        # hijacks prepare_inputs_for_generation with 4.37-era DynamicCache API calls
        # (get_max_length / seen_tokens) that break on transformers >= 4.38.
        replace_llama3_for_snapkv(root)
    elif family == "mistral":
        replace_mistral()
    elif family == "mixtral":
        replace_mixtral()
    else:
        raise ValueError(f"Unsupported SnapKV family: {family}")
    _patch_dynamic_cache_seen_tokens()


def get_decoder_layers(model):
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None and hasattr(base, "decoder"):
        layers = getattr(base.decoder, "layers", None)
    if layers is None:
        raise ValueError("Could not locate decoder layers.")
    return list(layers)


def expand_per_layer(value, n_layers, name):
    if isinstance(value, list):
        if len(value) != n_layers:
            raise ValueError(f"{name} list length={len(value)} does not match n_layers={n_layers}")
        return value
    return [value] * n_layers


def _patch_dynamic_cache_seen_tokens() -> None:
    """Patch DynamicCache for SnapKV / transformers < 4.38 API compatibility.

    - seen_tokens: renamed to _seen_tokens in transformers 4.38
    - get_max_length: removed in transformers 4.38; SnapKV's llama_hijack_4_37
      calls it from prepare_inputs_for_generation
    """
    try:
        from transformers import DynamicCache
    except ImportError:
        return

    patched = []

    # Check via a throw-away instance: in transformers 4.37 seen_tokens is an
    # instance attribute (set in __init__), so hasattr(DynamicCache, ...) returns
    # False even though it exists.  Only add the property shim when the instance
    # truly lacks the attribute (i.e. transformers >= 4.38 renamed it _seen_tokens).
    try:
        _probe = DynamicCache()
        _has_seen = hasattr(_probe, "seen_tokens")
    except Exception:
        _has_seen = hasattr(DynamicCache, "seen_tokens")
    if not _has_seen:
        def _seen_tokens_getter(self):
            return getattr(self, "_seen_tokens", 0)
        DynamicCache.seen_tokens = property(_seen_tokens_getter)
        patched.append("seen_tokens")

    if not hasattr(DynamicCache, "get_max_length"):
        def _get_max_length(self):
            # New API uses get_max_cache_shape(); fall back to None (no hard limit)
            if hasattr(self, "get_max_cache_shape"):
                return self.get_max_cache_shape()
            return None
        DynamicCache.get_max_length = _get_max_length
        patched.append("get_max_length")

    if patched:
        print(f"[SnapKV] Patched DynamicCache: {', '.join(patched)}", flush=True)


def _get_init_snapkv():
    """Return the first available init_snapkv callable across all registered patches."""
    for fn in (replace_llama3_for_snapkv, replace_qwen3_for_snapkv, replace_qwen2_for_snapkv):
        init = getattr(fn, "_init_snapkv", None)
        if init is not None:
            return init
    return None


def apply_snapkv_config(model, window_size, max_capacity_prompt, kernel_size, pooling):
    layers = get_decoder_layers(model)
    n = len(layers)
    window_sizes = expand_per_layer(window_size, n, "window_size")
    capacities   = expand_per_layer(max_capacity_prompt, n, "max_capacity_prompt")
    kernel_sizes = expand_per_layer(kernel_size, n, "kernel_size")
    init_snapkv  = _get_init_snapkv()
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "config"):
            raise ValueError(f"Layer {i} has no self_attn.config; SnapKV monkeypatch may not be active.")
        attn.config.window_size         = int(window_sizes[i])
        attn.config.max_capacity_prompt = int(capacities[i])
        attn.config.kernel_size         = int(kernel_sizes[i])
        attn.config.pooling             = pooling
        if init_snapkv is not None:
            init_snapkv(attn)


def _set_snapkv_capacity(model, capacity: int) -> None:
    capacity = max(1, int(capacity))
    layers = get_decoder_layers(model)
    init_snapkv = _get_init_snapkv()
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "config"):
            continue
        attn.config.max_capacity_prompt = capacity
        if init_snapkv is not None:
            init_snapkv(attn)


def evaluate_snapkv_dynamic_budget(
    rows: List[Dict[str, Any]],
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    out_jsonl: Path,
    log_file: Path,
) -> Dict[str, Any]:
    if out_jsonl.exists() and args.overwrite:
        out_jsonl.unlink()
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    processed_ids: set[str] = set()
    if out_jsonl.exists():
        try:
            with out_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    cid = str(rec.get("conversation_id", ""))
                    if cid:
                        existing_by_id[cid] = rec
            processed_ids = set(existing_by_id.keys())
        except Exception:
            existing_by_id.clear()
            processed_ids.clear()
    pending: List[Dict[str, Any]] = []
    total = min(len(rows), args.max_samples) if args.max_samples > 0 else len(rows)
    for i, row in enumerate(rows):
        if args.max_samples > 0 and i >= args.max_samples:
            break
        cid = str(row.get("conversation_id", ""))
        if cid in processed_ids:
            continue
        try:
            items = prepare_items(row, "full", tokenizer)
            raw_context_tokens = sum(max(0, sint(it.get("_text_token_cost", 0), 0)) for it in items)
            target_capacity = max(1, int(round(raw_context_tokens * float(args.kv_budget_ratio))))
            if args.snapkv_capacity_floor > 0:
                target_capacity = max(target_capacity, int(args.snapkv_capacity_floor))
            if args.snapkv_capacity_ceiling > 0:
                target_capacity = min(target_capacity, int(args.snapkv_capacity_ceiling))
            _set_snapkv_capacity(model, target_capacity)

            context_text, kept_chunks, context_tokens, _, _ = select_context(
                row,
                items,
                tokenizer,
                "full",
                args.full_max_prompt_tokens,
                None,
                [],
                1.0,
                1.0,
                1.0,
                SpanPolicyConfig(),
                prompt_template=args.prompt_template,
                stage2_fallback_action="stage1",
                llmlingua_compressor=None,
                longbench_dataset=args.longbench_dataset,
                longbench_official_mode=args.longbench_official,
            )
            prompt = build_final_prompt(row, context_text, "full", args.prompt_template, args.longbench_dataset)
            prompt = maybe_apply_chat_template(prompt, tokenizer, args.chat_template_mode)
            longbench_middle_truncated = False
            longbench_tokens_before_middle = 0
            longbench_tokens_after_middle = 0
            if args.longbench_official and args.longbench_max_length > 0:
                prompt, longbench_tokens_before_middle, longbench_tokens_after_middle, longbench_middle_truncated = truncate_prompt_middle_official(
                    prompt, tokenizer, args.longbench_max_length
                )
            elif args.full_max_prompt_tokens > 0:
                prompt, longbench_tokens_before_middle, longbench_tokens_after_middle, longbench_middle_truncated = truncate_prompt_middle_official(
                    prompt, tokenizer, args.full_max_prompt_tokens
                )
            gold_refs = recover_target_texts(row)
            reset_runtime_diagnostics(model)
            t0 = time.perf_counter()
            pred, lat, ttft, prefill, prompt_tokens, gen_tokens, mem, timeout_hit, gen_error = generate_answer(
                model,
                tokenizer,
                prompt,
                args.max_new_tokens,
                args.temperature,
                sample_timeout_s=args.sample_timeout_s,
                measure_prefill_time=args.measure_prefill_time,
            )
            select_context_s = time.perf_counter() - t0 - lat
            pred = clean_generated_answer(pred)
            skipped = bool(timeout_hit or gen_error)
            source_prompt_tokens_est = estimate_source_prompt_tokens(row, tokenizer)
            rec = {
                "mode": "full",
                "conversation_id": cid,
                "prompt_template": args.prompt_template,
                "chat_template_mode": args.chat_template_mode,
                "source_prompt_tokens_est": source_prompt_tokens_est,
                "raw_context_tokens": raw_context_tokens,
                "target_context_tokens": target_capacity,
                "final_budget_ratio": float(args.kv_budget_ratio) if args.kv_budget_ratio > 0 else 1.0,
                "effective_stage2_budget_ratio": float(args.kv_budget_ratio) if args.kv_budget_ratio > 0 else 1.0,
                "stage1_keep_ratio": 1.0,
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_est": token_count(prompt, tokenizer),
                "generated_tokens": gen_tokens,
                "kept_chunks": kept_chunks,
                "context_tokens": context_tokens,
                "select_context_s": max(0.0, select_context_s),
                "end_to_end_latency_s": max(0.0, select_context_s) + lat,
                "end_to_end_ttft_s": max(0.0, select_context_s) + ttft,
                "latency_s": lat,
                "ttft_s": ttft,
                "prefill_time_s": prefill,
                "peak_gpu_mem_mb": mem,
                "generation_timeout_hit": timeout_hit,
                "generation_error": gen_error,
                "skipped": skipped,
                "longbench_middle_truncated": longbench_middle_truncated,
                "longbench_tokens_before_middle": longbench_tokens_before_middle,
                "longbench_tokens_after_middle": longbench_tokens_after_middle,
                "prediction": pred,
                "target_text": gold_refs[0] if gold_refs else "",
                "reference_answers": gold_refs,
                "answers": gold_refs,
                "num_reference_answers": len(gold_refs),
                "all_classes": row.get("all_classes", []),
                "length": row.get("length", row.get("prompt_length", row.get("source_length", 0))),
                "snapkv_target_capacity": target_capacity,
                "snapkv_budget_ratio": float(args.kv_budget_ratio),
                "snapkv_capacity_floor": int(args.snapkv_capacity_floor),
                "snapkv_capacity_ceiling": int(args.snapkv_capacity_ceiling),
            }
            rec.update(collect_runtime_diagnostics(model))
            if skipped:
                rec["skip_reason"] = "generation_timeout" if timeout_hit else "generation_error"
                rec["exact_match"] = rec["token_f1"] = rec["rouge_l_f1"] = None
            else:
                em, f1, rouge, best_ref = best_reference_scores(pred, gold_refs)
                rec.update({"exact_match": em, "token_f1": f1, "rouge_l_f1": rouge, "best_reference_text": best_ref})
            status = "DONE_SKIPPED" if skipped else "DONE"
            extra = f" reason={rec.get('skip_reason')} gen_error={bool(gen_error)} timeout={timeout_hit}" if skipped else ""
            log_event(
                f"[{status}] SnapKV(dynamic) {i + 1}/{total} id={cid} raw={raw_context_tokens} target={target_capacity} prompt={prompt_tokens} ttft_s={ttft:.3f} f1={rec.get('token_f1')}{extra}",
                log_file,
            )
        except Exception as e:
            rec = {
                "mode": "full",
                "conversation_id": cid,
                "skipped": True,
                "skip_reason": "exception",
                "exception": repr(e),
            }
            log_event(f"[SKIP] SnapKV(dynamic) {i + 1}/{total} id={cid} err={repr(e)}", log_file)
        existing_by_id[cid] = rec
        pending.append(rec)
        if len(pending) >= max(1, args.write_batch_size):
            append_jsonl(out_jsonl, pending)
            pending.clear()
    if pending:
        append_jsonl(out_jsonl, pending)
    final = list(existing_by_id.values())
    completed = [r for r in final if not r.get("skipped", False)]
    prompt_lengths = [float(r.get("prompt_tokens", 0.0)) for r in completed if isinstance(r.get("prompt_tokens"), (int, float))]
    summary = {
        "num_records": len(final),
        "num_samples": len(completed),
        "num_skipped": sum(1 for r in final if r.get("skipped", False)),
        "skip_rate": sum(1 for r in final if r.get("skipped", False)) / max(1, len(final)),
        "avg_source_prompt_tokens_est": mean_numeric(final, "source_prompt_tokens_est"),
        "avg_raw_context_tokens": mean_numeric(final, "raw_context_tokens"),
        "avg_target_context_tokens": mean_numeric(final, "target_context_tokens"),
        "avg_prompt_tokens": mean_numeric(final, "prompt_tokens"),
        "median_prompt_tokens": median(prompt_lengths) if prompt_lengths else 0.0,
        "p90_prompt_tokens": percentile(prompt_lengths, 0.90),
        "p95_prompt_tokens": percentile(prompt_lengths, 0.95),
        "max_prompt_tokens": max(prompt_lengths) if prompt_lengths else 0.0,
        "avg_kept_chunks": mean_numeric(final, "kept_chunks"),
        "avg_context_tokens": mean_numeric(final, "context_tokens"),
        "avg_select_context_s": mean_numeric(final, "select_context_s"),
        "avg_latency_s": mean_numeric(final, "latency_s"),
        "avg_ttft_s": mean_numeric(final, "ttft_s"),
        "avg_end_to_end_latency_s": mean_numeric(final, "end_to_end_latency_s"),
        "avg_end_to_end_ttft_s": mean_numeric(final, "end_to_end_ttft_s"),
        "avg_prefill_time_s": mean_numeric(final, "prefill_time_s"),
        "avg_peak_gpu_mem_mb": mean_numeric(final, "peak_gpu_mem_mb"),
        "avg_context_compression_ratio": mean_numeric(final, "context_tokens") / max(1.0, mean_numeric(final, "source_prompt_tokens_est")),
        "avg_prompt_compression_ratio": mean_numeric(final, "prompt_tokens") / max(1.0, mean_numeric(final, "source_prompt_tokens_est")),
        "avg_context_tokens_saved_est": max(0.0, mean_numeric(final, "source_prompt_tokens_est") - mean_numeric(final, "context_tokens")),
        "avg_prompt_tokens_saved_est": max(0.0, mean_numeric(final, "source_prompt_tokens_est") - mean_numeric(final, "prompt_tokens")),
        "exact_match": mean_numeric(final, "exact_match"),
        "token_f1": mean_numeric(final, "token_f1"),
        "rouge_l_f1": mean_numeric(final, "rouge_l_f1"),
        **compute_prediction_homogeneity(final),
    }
    return summary


def load_snapkv_model(args):
    enable_snapkv(args.snapkv_root, args.snapkv_family)
    hf_model_path = args.hf_model

    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_kwargs = {
        "low_cpu_mem_usage": True,
        "use_cache": True,
        "trust_remote_code": True,
    }
    if args.load_in_4bit:
        compute_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.bnb_4bit_compute_dtype]
        base_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
        )
    else:
        base_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    if torch.cuda.is_available():
        base_kwargs["device_map"] = "auto"

    if args.attn_implementation == "auto":
        attn_candidates = [None]
    else:
        attn_candidates = [args.attn_implementation]
        if args.attn_implementation == "flash_attention_2":
            attn_candidates += ["sdpa", "eager"]

    model = None
    for attn in attn_candidates:
        kwargs = dict(base_kwargs)
        if attn is not None:
            kwargs["attn_implementation"] = attn
        try:
            model = AutoModelForCausalLM.from_pretrained(hf_model_path, **kwargs).eval()
            print(f"[SnapKV] Loaded model with attn_implementation={attn!r}", flush=True)
            break
        except (ValueError, RuntimeError, ImportError) as e:
            print(f"[SnapKV] attn_implementation={attn!r} failed ({e}), trying next...", flush=True)
    if model is None:
        raise RuntimeError("Failed to load model with any attn_implementation candidate.")

    apply_snapkv_config(
        model,
        window_size=parse_number_or_list(args.window_size, int),
        max_capacity_prompt=parse_number_or_list(args.max_capacity_prompt, int),
        kernel_size=parse_number_or_list(args.kernel_size, int),
        pooling=args.pooling,
    )
    return model, tokenizer


def maybe_override_prompt_limit_for_model(hf_model: str, full_max_prompt_tokens: int) -> int:
    model_name = Path(hf_model).name.lower()
    if model_name == "llama-2-7b-chat-ms":
        return min(int(full_max_prompt_tokens), 4096) if full_max_prompt_tokens > 0 else 4096
    return int(full_max_prompt_tokens)


def main():
    ap = argparse.ArgumentParser(description="Evaluate SnapKV baseline on AtFree grouped QA JSONL.")
    ap.add_argument("--input_jsonl", default=str(DEFAULT_INPUT))
    ap.add_argument("--hf_model", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--snapkv_root", default=str(WORKSPACE / "snapkv"))
    ap.add_argument("--snapkv_family", choices=["qwen2", "qwen3", "llama", "mistral", "mixtral"], required=True)
    ap.add_argument("--window_size", default="32")
    ap.add_argument("--max_capacity_prompt", default="2048")
    ap.add_argument("--kernel_size", default="7")
    ap.add_argument("--pooling", default="maxpool", choices=["maxpool", "avgpool"])
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--warmup_samples", type=int, default=0, help="Run untimed warm-up samples after model loading and before formal measurement.")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--kv_budget_ratio", type=float, default=0.0, help="If >0, use sample-level dynamic SnapKV capacity = raw_context_tokens * kv_budget_ratio.")
    ap.add_argument("--snapkv_capacity_floor", type=int, default=32, help="Minimum dynamic SnapKV capacity when --kv_budget_ratio > 0.")
    ap.add_argument("--snapkv_capacity_ceiling", type=int, default=0, help="Optional maximum dynamic SnapKV capacity when --kv_budget_ratio > 0; 0 disables the ceiling.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--full_max_prompt_tokens", type=int, default=32768)
    ap.add_argument("--prompt_template", default="auto_longbench", choices=["grounded_qa", "short_answer_qa", "summary_qa", "retrieval_qa", "classification_qa", "code_completion", "chinese_grounded_qa", "auto_longbench", "longbench_official", "legacy"])
    ap.add_argument("--chat_template_mode", default="user_only", choices=["none", "user_only"])
    ap.add_argument("--longbench_official", action="store_true")
    ap.add_argument("--longbench_root", default=str(ROOT / "datasets" / "LongBench"))
    ap.add_argument("--longbench_dataset", default="")
    ap.add_argument("--longbench_max_length", type=int, default=0, help="Official LongBench input prompt max length. If 0 with --longbench_official, falls back to --full_max_prompt_tokens.")
    ap.add_argument("--attn_implementation", default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager", "auto"])
    ap.add_argument("--write_batch_size", type=int, default=20)
    ap.add_argument("--max_write_interval_s", type=float, default=600.0)
    ap.add_argument("--sample_timeout_s", type=float, default=600.0)
    ap.add_argument("--log_file", default="")
    ap.add_argument("--rerun_skipped", action="store_true")
    ap.add_argument("--precheck_max_prompt_tokens", type=int, default=0)
    ap.add_argument("--precheck_action", default="truncate", choices=["truncate", "skip"])
    ap.add_argument("--oom_retry_with_truncation", action="store_true")
    ap.add_argument("--oom_retry_prompt_tokens", type=int, default=16384)
    ap.add_argument("--measure_prefill_time", action="store_true")
    ap.add_argument("--load_in_4bit", action="store_true", help="Load the model with bitsandbytes 4-bit quantization.")
    ap.add_argument("--bnb_4bit_quant_type", default="nf4", choices=["nf4", "fp4"])
    ap.add_argument("--bnb_4bit_compute_dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--bnb_4bit_use_double_quant", action="store_true")
    args = ap.parse_args()
    args.full_max_prompt_tokens = maybe_override_prompt_limit_for_model(args.hf_model, args.full_max_prompt_tokens)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = Path(args.log_file) if args.log_file else out_dir / "eval_progress.log"

    log_event(
        f"[START] SnapKV baseline family={args.snapkv_family} model={args.hf_model} "
        f"window_size={args.window_size} max_capacity_prompt={args.max_capacity_prompt} "
        f"kernel_size={args.kernel_size} pooling={args.pooling}",
        log_file,
    )

    rows = load_jsonl(args.input_jsonl, limit=args.max_samples)
    model, tokenizer = load_snapkv_model(args)
    span_cfg = SpanPolicyConfig()

    if args.longbench_official:
        if args.longbench_max_length <= 0:
            args.longbench_max_length = int(args.full_max_prompt_tokens)
        if args.longbench_max_length <= 0:
            raise ValueError("--longbench_official requires --longbench_max_length or positive --full_max_prompt_tokens")

    if args.longbench_official:
        from eval.atfree_eval.evaluate_atfree_optimized import load_longbench_official_eval_module
        load_longbench_official_eval_module(args.longbench_root)

    if args.warmup_samples > 0:
        warmup_rows = rows[: int(args.warmup_samples)]
        warmup_dir = out_dir / "warmup"
        warmup_dir.mkdir(parents=True, exist_ok=True)
        warmup_jsonl = warmup_dir / "warmup_predictions_snapkv.jsonl"
        if warmup_jsonl.exists():
            warmup_jsonl.unlink()
        log_event(f"[WARMUP_START] SnapKV samples={len(warmup_rows)}", log_file)
        if args.kv_budget_ratio > 0:
            _ = evaluate_snapkv_dynamic_budget(
                rows=warmup_rows,
                model=model,
                tokenizer=tokenizer,
                args=args,
                out_jsonl=warmup_jsonl,
                log_file=log_file,
            )
        else:
            _ = evaluate_mode(
                rows=warmup_rows,
                mode="full",
                model=model,
                tokenizer=tokenizer,
                stage2_model=None,
                feature_names=[],
                max_samples=len(warmup_rows),
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                full_max_prompt_tokens=args.full_max_prompt_tokens,
                out_jsonl=warmup_jsonl,
                final_budget_ratio=1.0,
                effective_stage2_budget_ratio=1.0,
                stage1_keep_ratio=1.0,
                stage2_span_budget_scale=1.0,
                span_cfg=span_cfg,
                write_batch_size=args.write_batch_size,
                max_write_interval_s=args.max_write_interval_s,
                sample_timeout_s=args.sample_timeout_s,
                log_file=log_file,
                rerun_skipped=True,
                precheck_max_prompt_tokens=args.precheck_max_prompt_tokens,
                precheck_action=args.precheck_action,
                oom_retry_with_truncation=args.oom_retry_with_truncation,
                oom_retry_prompt_tokens=args.oom_retry_prompt_tokens,
                prompt_template=args.prompt_template,
                chat_template_mode=args.chat_template_mode,
                stage2_fallback_action="stage1",
                measure_prefill_time=args.measure_prefill_time,
                disable_runtime_diagnostics=False,
                llmlingua_compressor=None,
                longbench_official=args.longbench_official,
                longbench_dataset=args.longbench_dataset,
                longbench_max_length=args.longbench_max_length,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        log_event(f"[WARMUP_DONE] SnapKV samples={len(warmup_rows)}", log_file)

    if args.kv_budget_ratio > 0:
        snapkv_summary = evaluate_snapkv_dynamic_budget(
            rows=rows,
            model=model,
            tokenizer=tokenizer,
            args=args,
            out_jsonl=out_dir / "predictions_snapkv.jsonl",
            log_file=log_file,
        )
    else:
        snapkv_summary = evaluate_mode(
            rows=rows,
            mode="full",
            model=model,
            tokenizer=tokenizer,
            stage2_model=None,
            feature_names=[],
            max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            full_max_prompt_tokens=args.full_max_prompt_tokens,
            out_jsonl=out_dir / "predictions_snapkv.jsonl",
            final_budget_ratio=1.0,
            effective_stage2_budget_ratio=1.0,
            stage1_keep_ratio=1.0,
            stage2_span_budget_scale=1.0,
            span_cfg=span_cfg,
            write_batch_size=args.write_batch_size,
            max_write_interval_s=args.max_write_interval_s,
            sample_timeout_s=args.sample_timeout_s,
            log_file=log_file,
            rerun_skipped=args.rerun_skipped,
            precheck_max_prompt_tokens=args.precheck_max_prompt_tokens,
            precheck_action=args.precheck_action,
            oom_retry_with_truncation=args.oom_retry_with_truncation,
            oom_retry_prompt_tokens=args.oom_retry_prompt_tokens,
            prompt_template=args.prompt_template,
            chat_template_mode=args.chat_template_mode,
            stage2_fallback_action="stage1",
            measure_prefill_time=args.measure_prefill_time,
            disable_runtime_diagnostics=False,
            llmlingua_compressor=None,
            longbench_official=args.longbench_official,
            longbench_dataset=args.longbench_dataset,
            longbench_max_length=args.longbench_max_length,
        )

    summary = {
        "baseline": "snapkv",
        "input_jsonl": args.input_jsonl,
        "hf_model": args.hf_model,
        "max_samples": args.max_samples,
        "max_new_tokens": args.max_new_tokens,
        "full_max_prompt_tokens": args.full_max_prompt_tokens,
        "prompt_template": args.prompt_template,
        "chat_template_mode": args.chat_template_mode,
        "longbench_dataset": args.longbench_dataset,
        "attn_implementation": args.attn_implementation,
        "snapkv_root": args.snapkv_root,
        "snapkv_family": args.snapkv_family,
        "snapkv_window_size": args.window_size,
        "snapkv_max_capacity_prompt": args.max_capacity_prompt,
        "snapkv_kernel_size": args.kernel_size,
        "snapkv_pooling": args.pooling,
        "kv_budget_ratio": args.kv_budget_ratio,
        "snapkv_capacity_floor": args.snapkv_capacity_floor,
        "snapkv_capacity_ceiling": args.snapkv_capacity_ceiling,
        "log_file": str(log_file),
        "snapkv_compressed": snapkv_summary,
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

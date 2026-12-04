"""gfx950 ROCm Muse Spark: thin adapters from the decode / prefill path to the TLX kernels of ``triton.tlx.ops``
(facebookexperimental/triton). Every switch is off by default; a hook only runs when the op accepts the operands and otherwise
falls back to the stock kernel.

Switches (``SGLANG_TLX_*``; each section below documents its kernel, call site and row range):
- ``PAGED_DECODE``: one-token decode on sliding-window layers via ``tlx.ops.paged_attention_decode`` (FP8 KV, int64 or
  int32 lengths), with the attention output's per-head RMSNorm x sigmoid gate folded into its split-K reduce.
  ``PAGED_DECODE_MIN_ROWS`` (default 1) / ``PAGED_DECODE_MAX_ROWS`` (default 1 << 30) bound the batch rows.
- ``QKV`` / ``QK_NORM_ROPE``: QKV projection on ``tlx.ops.mm`` and q/k norm, RoPE and the FP8 KV write on
  ``tlx.ops.qk_norm_rope_kv_cache``.
- ``RMSNORM_GATE``: ``tlx.ops.rmsnorm_gate`` for prefill-sized attention outputs.
- ``ROUTER_GEMM``: ``tlx.ops.router_gemm`` for router logits outside the joint router / pooler.
- ``MOE_SORT_QUANT``: the A4W4 MoE prologue on ``tlx.ops.moe_mxfp4_sort_quant``.
- ``MOE_A16W4``: the MXFP4 experts on tlx.ops' gfx950 A16W4 MoE (BF16 activations).
- ``MOE_FRONT``: router + top-k + expert alignment on ``tlx.ops.moe_router_topk_align``.
- ``PREFILL_ATTN``: extend attention on ``tlx.ops.paged_attention_prefill``.
- ``NORM_RESIDUAL_NORM``: layer boundaries on ``tlx.ops.norm_residual_norm``, the pre-expert norm on ``tlx.ops.rmsnorm``.
- ``MM``: decode-sized BF16 projections on ``tlx.ops.mm``.
- ``ALL_REDUCE``: the attention all-reduce and boundary on ``tlx.ops.all_reduce_norm_residual_norm``.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

logger = logging.getLogger(__name__)
_noted: set = set()


def note(name: str, rows: int) -> None:
    """Log the first engagement of each TLX hook (per process)."""
    if name not in _noted:
        _noted.add(name)
        logger.info("TLX hook engaged: %s, rows=%d", name, rows)


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


@functools.cache
def tlx_ops():
    """``triton.tlx.ops``, or None when the installed Triton has no tlx.ops."""
    try:
        import triton.tlx.ops as ops  # noqa: F401
    except Exception:
        return None
    return ops


def _gfx950() -> bool:
    try:
        return (
            torch.version.hip is not None
            and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
        )
    except Exception:
        return False


@functools.cache
def available() -> bool:
    return _gfx950() and tlx_ops() is not None


PAGED_DECODE = _env_bool("SGLANG_TLX_PAGED_DECODE")
PAGED_DECODE_MIN_ROWS = _env_int("SGLANG_TLX_PAGED_DECODE_MIN_ROWS", 1)
PAGED_DECODE_MAX_ROWS = _env_int("SGLANG_TLX_PAGED_DECODE_MAX_ROWS", 1 << 30)
# Full-attention layers too, up to this many rows (0 = sliding-window layers only).
PAGED_DECODE_FULL_MAX_ROWS = _env_int("SGLANG_TLX_PAGED_DECODE_FULL_MAX_ROWS", 0)


class PagedDecodeNormGate:
    """Hand-off between the model and the attention backend: while ``gate`` is set, a decode that runs
    ``paged_attention_decode`` applies the attention output's weightless per-head RMSNorm times sigmoid(``gate``) in
    its split-K reduce and sets ``done``; otherwise the model applies the norm-gate itself."""

    def __init__(self):
        self.gate = None
        self.eps = 0.0
        self.done = False


NORM_GATE = PagedDecodeNormGate()

_PAGED_DECODE_WORKSPACES: dict = {}
_SCALES: dict = {}


def _scale_1(s, device) -> torch.Tensor:
    """A ``[1]`` FP32 dequant scale tensor for a Python float or a 0-/1-element tensor."""
    if isinstance(s, torch.Tensor):
        return (
            s
            if s.dtype == torch.float32 and s.dim() == 1 and s.numel() == 1
            else s.reshape(1).float()
        )
    key = (float(s), device)
    t = _SCALES.get(key)
    if t is None:
        t = _SCALES[key] = torch.full(
            (1,), float(s), dtype=torch.float32, device=device
        )
    return t


def paged_decode_supported(q3, k_cache, v_cache, block_table, seq_lens) -> bool:
    """Host-only: one-token decode, q ``[T, HQ, D]`` BF16, page-major FP8 caches ``[blocks, page, HK, D]``."""
    rows = q3.shape[0]
    return (
        PAGED_DECODE_MIN_ROWS <= rows <= PAGED_DECODE_MAX_ROWS
        and q3.dim() == 3
        and k_cache.dim() == 4
        and v_cache.shape == k_cache.shape
        and q3.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and q3.stride(2) == 1
        and q3.shape[2] == k_cache.shape[3] == 64
        and q3.shape[1] % k_cache.shape[2] == 0
        and block_table.dtype in (torch.int32, torch.int64)
        and block_table.dim() == 2
        and block_table.stride(1) == 1
        and seq_lens.shape[0] == rows
        and available()
    )


def paged_decode(
    q3,
    k_cache,
    v_cache,
    out3,
    seq_lens,
    block_table,
    sm_scale,
    sliding_window,
    max_context_len,
    k_descale,
    v_descale,
    out_gate=None,
    out_norm_eps=1e-6,
):
    """Decode attention into ``out3`` ``[T, HQ, D]``; with ``out_gate`` the result is ``rmsnorm_gate(attn, gate)``.
    The split plan (and its workspace) is keyed by the CUDA-graph shape, so a captured graph replays the same
    buffers."""
    ops = tlx_ops()
    norm_gate = out_gate is not None
    note(
        "paged_decode"
        + ("+norm_gate" if norm_gate else "")
        + (f"/window{sliding_window}"),
        q3.shape[0],
    )
    key = (
        q3.shape[0],
        q3.shape[1],
        k_cache.shape[2],
        sliding_window,
        max_context_len,
        block_table.shape[0],
        block_table.shape[1],
        norm_gate,
        q3.device,
    )
    ws = _PAGED_DECODE_WORKSPACES.get(key)
    if ws is None:
        ws = _PAGED_DECODE_WORKSPACES[key] = ops.paged_attention_decode_workspace(
            q3,
            k_cache,
            v_cache,
            block_table,
            query_length=1,
            sliding_window=sliding_window,
            max_context_len=max_context_len,
            kv_layout="NHD",
            norm_gate=norm_gate,
        )
    kwargs = {}
    if norm_gate:
        kwargs = dict(out_gate=out_gate, out_norm_eps=float(out_norm_eps))
    return ops.paged_attention_decode(
        q3,
        k_cache,
        v_cache,
        seq_lens,
        block_table,
        sm_scale=sm_scale,
        query_length=1,
        sliding_window=sliding_window,
        max_context_len=max_context_len,
        out=out3,
        workspace=ws,
        kv_layout="NHD",
        k_descale=_scale_1(k_descale, q3.device),
        v_descale=_scale_1(v_descale, q3.device),
        **kwargs,
    )


# ---- QKV projection + QK norm / RoPE / FP8 KV write (decode / verify rows) ----
# ``SGLANG_TLX_QKV``: rows in SGLANG_TLX_QKV_ROWS run tlx.ops.mm (decode plans) on the BF16 QKV + output-gate
# weight and tlx.ops.qk_norm_rope_kv_cache in place of the stock fused / FP8 projection + qk_norm_rope_cache.
QKV = _env_bool("SGLANG_TLX_QKV")


def _rows_spec(text: str) -> frozenset:
    """'1,17-32' -> {1, 17, ..., 32}."""
    rows = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        rows.update(range(int(lo), int(hi or lo) + 1))
    return frozenset(rows)


# MI350X TP8 (graph replay, mm + qk_norm_rope_kv_cache vs the stock fused BF16 split-K projection + epilogue):
# 8.5 vs 11.5 us at 1 row, 12.1-12.5 vs 10.6-12.2 at 2-16, 14.4 vs 19.6 at 32; above 32 rows the stock FP8
# projection (11.5-12.4 us with the boundary's FP8 copy) wins, the BF16 projection (18-21 us) ties.
QKV_ROWS = _rows_spec(os.environ.get("SGLANG_TLX_QKV_ROWS", "1,17-32"))
# ``SGLANG_TLX_QK_NORM_ROPE``: only the QK norm / RoPE / KV write runs tlx.ops.qk_norm_rope_kv_cache (rows up to
# QK_NORM_ROPE_MAX_ROWS), after the stock projection.
QK_NORM_ROPE = _env_bool("SGLANG_TLX_QK_NORM_ROPE")
QK_NORM_ROPE_MAX_ROWS = _env_int("SGLANG_TLX_QK_NORM_ROPE_MAX_ROWS", 512)


def _qk_norm_rope_kv(attention, target, positions, q, k, v):
    """tlx.ops.qk_norm_rope_kv_cache into the backend's FP8 pages; returns the normalized, rotated BF16 q."""
    ops = tlx_ops()
    return ops.qk_norm_rope_kv_cache(
        q,
        k,
        v,
        target.k_cache,
        target.v_cache,
        target.locations,
        eps=attention.norm_eps,
        q_scale=float(attention.scale_query_by),
        positions=positions if target.cos_sin is not None else None,
        cos_sin_cache=target.cos_sin,
        rope_bf16=True,
        slot_remap=target.swa_mapping,
        k_scale=target.k_scale.reshape(1).float(),
        v_scale=target.v_scale.reshape(1).float(),
    )


def _kv_target_4d(attention, forward_batch):
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.rocm_muse_spark import attention_kv_write as akw

    if not akw._attention_shape_ok(attention, forward_batch):
        return None
    target = akw._kv_write_target(attention, forward_batch)
    if target is None:
        return None
    page = get_attn_backend().page_size
    hk, d = attention.num_kv_heads, attention.head_dim
    return target._replace(
        k_cache=target.k_cache.view(-1, page, hk, d),
        v_cache=target.v_cache.view(-1, page, hk, d),
    )


def qkv_norm_rope_kv_write(attention, positions, x, forward_batch):
    """(q, k, v, o_gate) with K/V already in the cache, or None when the TLX path does not apply."""
    rows = x.shape[0]
    proj = attention.qkv_proj
    if not (
        rows in QKV_ROWS
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and proj.weight.dtype == torch.bfloat16
        and proj.weight.is_contiguous()
        and proj.bias is None
        and attention.use_o_gate
        and attention.use_qk_norm
        and available()
    ):
        return None
    target = _kv_target_4d(attention, forward_batch)
    if target is None:
        return None
    note("qkv_mm+qk_norm_rope_kv_cache", rows)
    qkv = tlx_ops().mm(x, proj.weight.t(), b_static=True)
    qs, kvs = attention.q_size, attention.kv_size
    q, k, v, o_gate = qkv.split([qs, kvs, kvs, qs], dim=-1)
    q = _qk_norm_rope_kv(attention, target, positions, q, k, v)
    return q, k, v, o_gate


def qk_norm_rope_kv_write(attention, positions, q, k, v, forward_batch):
    """(q, k) after the TLX QK norm / RoPE / KV write, or None when it does not apply."""
    if not (
        0 < q.shape[0] <= QK_NORM_ROPE_MAX_ROWS
        and q.dtype == torch.bfloat16
        and available()
    ):
        return None
    target = _kv_target_4d(attention, forward_batch)
    if target is None:
        return None
    return _qk_norm_rope_kv(attention, target, positions, q, k, v), k


# ---- FP32 router logits outside the shared router / pooler front ----
# ``SGLANG_TLX_ROUTER_GEMM``: tlx.ops.router_gemm on an [E, K] FP32 copy of the router weight (8 MiB per MoE layer) for
# rows >= ROUTER_GEMM_MIN_ROWS that miss the stock joint router / pooler (prefill shards, rows above its cap).
ROUTER_GEMM = _env_bool("SGLANG_TLX_ROUTER_GEMM")
ROUTER_GEMM_MIN_ROWS = _env_int("SGLANG_TLX_ROUTER_GEMM_MIN_ROWS", 1)

# ``SGLANG_TLX_RMSNORM_GATE``: the attention output's weightless per-head RMSNorm x sigmoid gate on tlx.ops.rmsnorm_gate
# from RMSNORM_GATE_MIN_ROWS rows (prefill outside the Ulysses token-major path).
RMSNORM_GATE = _env_bool("SGLANG_TLX_RMSNORM_GATE")
RMSNORM_GATE_MIN_ROWS = _env_int("SGLANG_TLX_RMSNORM_GATE_MIN_ROWS", 512)


# ---- A4W4 MoE prologue (stock EP experts) ----
# ``SGLANG_TLX_MOE_SORT_QUANT``: the expert-aligned sort, MXFP4 row quant and scale sort of ``run_a4w4`` in one
# tlx.ops.moe_mxfp4_sort_quant launch (bit-exact with aiter's moe_sorting + quant + moe_mxfp4_sort on every byte the
# stage kernels read), 1-64 rows, int32 ids, up to 64 local experts.
SORT_QUANT = _env_bool("SGLANG_TLX_MOE_SORT_QUANT")


def sort_quant_applies(x, ids, e_local, quantized) -> bool:
    ok = (
        SORT_QUANT
        and quantized is None
        and 1 <= x.shape[0] <= 64
        and e_local <= 64
        and ids.dtype == torch.int32
        and ids.is_contiguous()
        and x.dtype == torch.bfloat16
        and x.shape[1] % 256 == 0
        and available()
    )
    if ok:
        note("moe_mxfp4_sort_quant", x.shape[0])
    return ok


def _rows_ok(rows: int, lo: int, hi: int) -> bool:
    return lo <= rows <= hi


# ---- MXFP4 experts with BF16 activations (A16W4) ----
# ``SGLANG_TLX_MOE_A16W4``: the routed experts of the Quark MXFP4 layers on tlx.ops' gfx950 A16W4 MoE (BF16 activations
# x MXFP4 weights in the checkpoint's natural layout; the decode engine serves up to 64 tokens, tl.dot_scaled above), with
# the post-expert RMSNorm (input-scale form) and the routing-weighted sum in its finalize. The stock MXFP4 paths quantize
# the expert input to MXFP4 (A4W4) or run FlyDSL's A16W4 experts; this keeps the activations in BF16, so it is a
# different activation contract from the A4W4 kernels. It needs the natural-layout weights, so the stored layout is kept
# beside aiter's preshuffled copy (one more copy of the expert weights per GPU).
MOE_A16W4 = _env_bool("SGLANG_TLX_MOE_A16W4")
MOE_A16W4_MIN_ROWS = _env_int("SGLANG_TLX_MOE_A16W4_MIN_ROWS", 1)
MOE_A16W4_MAX_ROWS = _env_int("SGLANG_TLX_MOE_A16W4_MAX_ROWS", 1 << 30)


def moe_a16w4_applies(experts, x, topk_ids, target_verify: bool) -> bool:
    """Host-only: Quark MXFP4 experts with their natural-layout weights still resident."""
    w13 = getattr(experts, "w13_weight", None)
    return (
        MOE_A16W4
        and not target_verify
        and x is not None
        and w13 is not None
        and w13.dtype == torch.uint8
        and w13.dim() == 3
        and w13.numel() > 0
        and not getattr(experts, "native_dropped", False)
        and _rows_ok(x.shape[0], MOE_A16W4_MIN_ROWS, MOE_A16W4_MAX_ROWS)
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and topk_ids.dim() == 2
        and topk_ids.shape[0] == x.shape[0]
        and available()
    )


def moe_a16w4(
    x, topk_weights, topk_ids, experts, local_expert_start, norm_weight, eps, gain
):
    """Finalized expert output of this rank's experts (``[T, H]`` BF16, before the TP reduction)."""
    from triton.tlx.ops.kernels.moe_mxfp.gfx950_a16w4 import moe_mxfp4_a16w4

    note("moe_mxfp4_a16w4", x.shape[0])
    return moe_mxfp4_a16w4(
        x,
        topk_weights,
        topk_ids,
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
        expert_start=int(local_expert_start),
        post_norm_weight=norm_weight,
        post_norm_eps=float(eps),
        post_norm_gain=float(gain),
    )


# ---- MoE routing front end ----
# ``SGLANG_TLX_MOE_FRONT``: router logits, sigmoid top-k with the selection-only expert bias, and the local experts'
# expert-aligned slot order in three launches of tlx.ops.moe_router_topk_align (rows MOE_FRONT_MIN_ROWS..MAX_ROWS). It
# takes the place of the stock router + routing where the stock path runs them separately; it does not compute the
# pooler, so on the rows it serves the stock joint router / pooler kernel is not used and the pooler runs on its own.
# The slot order is the one the A16W4 decode engine builds (16-row blocks), so SGLANG_TLX_MOE_A16W4 reuses it.
MOE_FRONT = _env_bool("SGLANG_TLX_MOE_FRONT")
MOE_FRONT_MIN_ROWS = _env_int("SGLANG_TLX_MOE_FRONT_MIN_ROWS", 1)
MOE_FRONT_MAX_ROWS = _env_int("SGLANG_TLX_MOE_FRONT_MAX_ROWS", 64)
_MOE_FRONT_BLOCK_M = 16


def moe_front_applies(moe, x) -> bool:
    weight_ek = getattr(moe, "router_weight_ek", None)
    return (
        MOE_FRONT
        and weight_ek is not None
        and moe.router_in_fp32
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and _rows_ok(x.shape[0], MOE_FRONT_MIN_ROWS, MOE_FRONT_MAX_ROWS)
        and weight_ek.shape[0] % 16 == 0
        and weight_ek.shape[1] % 1024 == 0
        and moe.expert_bias.dtype == torch.float32
        and available()
    )


def moe_front(moe, x):
    """(topk_weights fp32, topk_ids int32, alignment) for ``moe``'s local experts; ``alignment`` = (sorted_ids,
    expert_ids, num_tokens_post_padded) in 16-row blocks."""
    note("moe_router_topk_align", x.shape[0])
    weights, ids, sorted_ids, expert_ids, num_post = tlx_ops().moe_router_topk_align(
        x,
        moe.router_weight_ek,
        moe.expert_bias,
        moe.top_k,
        num_local_experts=moe.num_local_experts,
        local_expert_start=moe.local_expert_start,
        block_m=_MOE_FRONT_BLOCK_M,
        router_multiplier=1.0
        if moe.router_multiplier is None
        else float(moe.router_multiplier),
        route_scale=float(moe.route_scale),
        eps=float(moe.route_eps),
    )
    return weights, ids, (sorted_ids, expert_ids, num_post)


def moe_a16w4_aligned(
    x,
    topk_weights,
    topk_ids,
    alignment,
    experts,
    local_expert_start,
    norm_weight,
    eps,
    gain,
):
    """The A16W4 MoE on a slot order from ``moe_front`` (decode engine, up to its token cap); None when the engine does
    not apply to these shapes, in which case the caller runs ``moe_a16w4``."""
    import triton
    from triton.tlx.ops.kernels.moe.gfx950 import _finalize_kernel
    from triton.tlx.ops.kernels.moe_mxfp import gfx950_a16w4 as a16

    w13, s13, w2, s2 = (
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
    )
    T, K = x.shape
    I, H = w13.shape[1] // 2, w2.shape[1]
    if not (
        T <= a16.DECODE_MAX_TOKENS
        and K % 256 == 0
        and I % 256 == 0
        and H % 16 == 0
        and a16._word_strided(w13)
        and a16._word_strided(w2)
        and a16._DECODE_BLOCK_M == _MOE_FRONT_BLOCK_M
    ):
        return None
    a16._check_inputs(x, topk_weights, topk_ids, w13, s13, w2, s2)
    note("moe_mxfp4_a16w4(front slot order)", T)
    sorted_ids, expert_ids, num_post = alignment
    topk = topk_ids.shape[1]
    num_valid = T * topk
    c1, c2 = a16._decode.pick_config(T, I)
    inter = torch.empty((num_valid, I), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((num_valid, H), dtype=torch.bfloat16, device=x.device)
    a16._decode.launch(
        x.contiguous(),
        w13,
        s13,
        inter,
        sorted_ids,
        expert_ids,
        num_post,
        num_valid,
        I,
        K,
        topk,
        True,
        c1,
        _MOE_FRONT_BLOCK_M,
    )
    a16._decode.launch(
        inter,
        w2,
        s2,
        y,
        sorted_ids,
        expert_ids,
        num_post,
        num_valid,
        H,
        I,
        topk,
        False,
        c2,
        _MOE_FRONT_BLOCK_M,
    )
    out = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
    has_norm = norm_weight is not None
    _finalize_kernel[(T,)](
        y,
        norm_weight.contiguous() if has_norm else out,
        topk_weights.to(torch.float32).contiguous(),
        topk_ids.contiguous(),
        out,
        H,
        int(local_expert_start),
        w13.shape[0],
        float(eps),
        float(gain),
        0,
        TOP_K=topk,
        TOP_K_BLOCK=triton.next_power_of_2(topk),
        HAS_NORM=has_norm,
        BLOCK_H=triton.next_power_of_2(H),
        SPLIT_K=1,
        num_warps=4,
    )
    return out


# ---- Prefill attention ----
# ``SGLANG_TLX_PREFILL_ATTN``: extend (prefill) attention on tlx.ops.paged_attention_prefill, a drop-in for aiter's
# unified_attention over the paged KV cache: causal, BF16 q, BF16 or FP8 (e4m3fn, one-element descales) K/V, sliding
# window (W - 1, 0) or none, no softcap or sinks. Taken before the stock FP8-q extend kernels, so with the switch on the
# query stays BF16.
PREFILL_ATTN = _env_bool("SGLANG_TLX_PREFILL_ATTN")


def prefill_attn_supported(
    q, k, v, block_table, cu_seqlens_q, window, logit_cap, sinks, k_descale, v_descale
) -> bool:
    if not (PREFILL_ATTN and available()):
        return False
    kv_fp8 = k.dtype == torch.float8_e4m3fn
    if kv_fp8:
        if not all(
            isinstance(s, torch.Tensor) and s.numel() == 1
            for s in (k_descale, v_descale)
        ):
            return False

        def loadable(t):
            last = sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            return (
                t.data_ptr() % 16 == 0
                and all(s % 16 == 0 for s in t.stride()[:3])
                and last < 2**31
            )

        if not (loadable(k) and loadable(v)):
            return False
    elif k.dtype != q.dtype:
        return False
    return (
        q.dim() == 3
        and k.dim() == 4
        and v.shape == k.shape
        and v.dtype == k.dtype
        and q.dtype == torch.bfloat16
        and q.stride(2) == 1
        and k.stride(3) == 1
        and v.stride(3) == 1
        and k.shape[3] == q.shape[2]
        and q.shape[1] % k.shape[2] == 0
        and block_table.dtype == torch.int32
        and block_table.dim() == 2
        and cu_seqlens_q.dtype == torch.int32
        and not logit_cap
        and sinks is None
        and (tuple(window) == (-1, -1) or (window[0] >= 0 and window[1] == 0))
    )


def prefill_attn(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seq_lens,
    max_seqlen_k,
    sm_scale,
    window,
    block_table,
    k_descale,
    v_descale,
):
    note(
        "paged_attention_prefill"
        + ("/fp8kv" if k.dtype == torch.float8_e4m3fn else ""),
        q.shape[0],
    )
    fp8 = k.dtype == torch.float8_e4m3fn
    return tlx_ops().paged_attention_prefill(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        int(max_seqlen_q),
        seq_lens,
        int(max_seqlen_k),
        float(sm_scale),
        True,
        tuple(window),
        block_table,
        0.0,
        None,
        _scale_1(k_descale, q.device) if fp8 else None,
        _scale_1(v_descale, q.device) if fp8 else None,
    )


# ---- Residual-stream boundaries and plain RMSNorms ----
# ``SGLANG_TLX_NORM_RESIDUAL_NORM``: the BF16 boundary (post-norm, gated residual add, next pre-norm) on
# tlx.ops.norm_residual_norm where the stock Triton boundary kernel runs (hidden sizes 4096 / 8192 / 16384; not the
# FP8-copy or router-copy variants), and the weighted pre-expert RMSNorm outside the joint router / pooler on
# tlx.ops.rmsnorm (FP32 statistics and weight product, one rounding to BF16, as torch's rms_norm up to the order of the
# FP32 reduction).
NORM_RESIDUAL_NORM = _env_bool("SGLANG_TLX_NORM_RESIDUAL_NORM")
_BOUNDARY_HIDDEN_SIZES = (4096, 8192, 16384)


def boundary_supported(stream, branch) -> bool:
    return (
        stream.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and stream.dim() == 2
        and stream.shape == branch.shape
        and stream.shape[0] > 0
        and stream.shape[1] in _BOUNDARY_HIDDEN_SIZES
        and stream.is_contiguous()
        and branch.is_contiguous()
        and available()
    )


def norm_residual_norm(stream, branch, kwargs):
    note("norm_residual_norm", branch.shape[0])
    return tlx_ops().norm_residual_norm(stream, branch, **kwargs)


def rmsnorm_applies(x, weight) -> bool:
    return (
        NORM_RESIDUAL_NORM
        and weight is not None
        and x.dim() == 2
        and x.shape[0] > 0
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.shape[1] <= 16384
        and weight.shape == (x.shape[1],)
        and available()
    )


def rmsnorm(x, weight, eps):
    note("rmsnorm", x.shape[0])
    return tlx_ops().rmsnorm(x, weight, eps=float(eps))[0]


# ---- Decode-sized BF16 projections ----
# ``SGLANG_TLX_MM``: BF16 linears without bias of the decode path (o_proj, and the pre- / post-expert projections where
# they run in BF16) on tlx.ops.mm for the (N, K) shapes that have measured gfx950 decode plans, up to MM_MAX_ROWS rows.
MM = _env_bool("SGLANG_TLX_MM")
MM_MAX_ROWS = _env_int("SGLANG_TLX_MM_MAX_ROWS", 64)
# (N, K) of W[N, K] with gfx950 decode plans in tlx.ops.mm (Muse Spark TP8: QKV + output gate, o_proj, pre- and
# post-expert projections).
_MM_PLANNED = frozenset({(2304, 8192), (8192, 1024), (4096, 8192), (8192, 4096)})


def mm_shape_planned(x, weight, bias, max_rows: int = 64) -> bool:
    """Host-only: a BF16 ``x @ weight.T`` without bias whose (N, K) has a gfx950 decode plan, up to ``max_rows``."""
    return (
        bias is None
        and x.dim() == 2
        and 0 < x.shape[0] <= max_rows
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and tuple(weight.shape) in _MM_PLANNED
        and x.shape[1] == weight.shape[1]
        and available()
    )


def mm_applies(x, weight, bias) -> bool:
    return MM and mm_shape_planned(x, weight, bias, MM_MAX_ROWS)


def mm(x, weight, out=None):
    note(f"mm{tuple(weight.shape)}", x.shape[0])
    return tlx_ops().mm(x, weight.t(), out=out, b_static=True)


# ---- Attention all-reduce + boundary ----
# ``SGLANG_TLX_ALL_REDUCE``: up to ALL_REDUCE_MAX_ROWS decode rows, the attention output projection writes its partial
# into the symmetric input of a tlx.ops all-reduce workspace and tlx.ops.all_reduce_norm_residual_norm sums the ranks'
# partials (FP32, rank order, one rounding) and runs the attention boundary in the same launch. The workspace is
# collective and allocating: made once after loading, never under graph capture. The fused boundary has no FP8 copy of
# its output, so these rows take the BF16 router / pooler path afterwards.
ALL_REDUCE = _env_bool("SGLANG_TLX_ALL_REDUCE")
ALL_REDUCE_MAX_ROWS = _env_int("SGLANG_TLX_ALL_REDUCE_MAX_ROWS", 8)
_AR_WORKSPACE = None


def make_all_reduce_workspace(hidden_size: int, group) -> None:
    """Collective over ``group`` (the attention TP group); call on every rank after loading."""
    global _AR_WORKSPACE
    if ALL_REDUCE and available() and _AR_WORKSPACE is None:
        _AR_WORKSPACE = tlx_ops().all_reduce_workspace(
            ALL_REDUCE_MAX_ROWS * hidden_size, group=group
        )
        logger.info(
            "TLX all-reduce workspace: %d x %d BF16 on %d ranks",
            ALL_REDUCE_MAX_ROWS,
            hidden_size,
            _AR_WORKSPACE.world,
        )


def all_reduce_applies(rows: int, hidden_size: int) -> bool:
    return (
        ALL_REDUCE
        and _AR_WORKSPACE is not None
        and 0 < rows <= ALL_REDUCE_MAX_ROWS
        and hidden_size in _BOUNDARY_HIDDEN_SIZES
    )


def all_reduce_input(rows: int, hidden_size: int):
    """The symmetric buffer the output projection writes its partial into."""
    return _AR_WORKSPACE.input(rows, hidden_size)


def all_reduce_norm_residual_norm(stream, partial, kwargs):
    note("all_reduce_norm_residual_norm", partial.shape[0])
    return tlx_ops().all_reduce_norm_residual_norm(
        stream, partial, _AR_WORKSPACE, **kwargs
    )

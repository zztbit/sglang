"""Decode MoE layer on internal fbtriton TLX kernels: tensor-parallel MXFP4 experts in one launch (K3) and the
attention output projection, its all-reduce, the attention boundary and the MoE routing in another (K2).

Switches (default off; read once at import):

- ``SGLANG_MUSE_TLX_TPMOE=1``: at load time every rank also keeps 1/TP of every expert (gate/up rows of its
  ``I / TP`` intermediate columns, down rows of its ``H / TP`` output columns), gathered from the EP layout with one
  all-to-all per layer; prefill and wider batches keep the EP experts. Decode steps of
  ``SGLANG_MUSE_TLX_TPMOE_MIN_ROWS``..``SGLANG_MUSE_TLX_TPMOE_MAX_ROWS`` rows then run ``tpmoe_mxfp4`` with
  ``boundary=``: MXFP4 quantization, both expert stages, the intermediate all-gather, the sharded finalize, the
  K-sharded unpooler, its all-reduce and the FFN boundary (post-FFN norm, gated residual, next pre-attention norm).
- ``SGLANG_MUSE_TLX_K2=1``: those decode steps (``SGLANG_MUSE_TLX_K2_MAX_ROWS``) run
  ``mm_all_reduce_norm_residual_norm(route=)``: o_proj, its all-reduce, the attention boundary, the FP8 pooler
  (sharded over the ranks), the router, the sigmoid top-8 and the pre-expert norm.
- ``SGLANG_MUSE_TLX_K2_ROUTE_MIN_ROWS`` (default 1): below it K2 runs without ``route=`` and the stock routing front
  (BF16 pooler) follows; 17 keeps stock's numerics at 1-16 rows, where stock does not use the FP8 pooler.
- ``SGLANG_MUSE_TLX_UNIT_ORDER=count``: ``tpmoe_mxfp4`` deals the busiest experts' units first.
- ``SGLANG_MUSE_TLX_QKV_FP8=1``: also hand the next layer an FP8 copy of its attention input (rows > 32, where the
  stock QKV projection runs on its FP8 weight).
- ``SGLANG_MUSE_TLX_CHECK=N``: for the first N eager calls per (layer, rows) also run the stock layer tail on the same
  inputs and log the largest differences (debug; needs --disable-cuda-graph to see real decode steps).
"""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").lower() in ("1", "true", "yes")


TPMOE = _flag("SGLANG_MUSE_TLX_TPMOE")
K2 = _flag("SGLANG_MUSE_TLX_K2")
TPMOE_MIN_ROWS = int(os.environ.get("SGLANG_MUSE_TLX_TPMOE_MIN_ROWS", "1"))
TPMOE_MAX_ROWS = min(64, int(os.environ.get("SGLANG_MUSE_TLX_TPMOE_MAX_ROWS", "64")))
K2_MIN_ROWS = int(os.environ.get("SGLANG_MUSE_TLX_K2_MIN_ROWS", "1"))
K2_MAX_ROWS = min(64, int(os.environ.get("SGLANG_MUSE_TLX_K2_MAX_ROWS", "64")))
# Below this many rows K2 stops after the boundary and the stock router / BF16 pooler route (stock runs its FP8
# joint router / pooler, whose bits route= reproduces, only from 17 rows).
K2_ROUTE_MIN_ROWS = int(os.environ.get("SGLANG_MUSE_TLX_K2_ROUTE_MIN_ROWS", "1"))
UNIT_ORDER = os.environ.get("SGLANG_MUSE_TLX_UNIT_ORDER", "") or None
QKV_FP8 = _flag("SGLANG_MUSE_TLX_QKV_FP8")
TIMEOUT_S = float(os.environ.get("SGLANG_MUSE_TLX_TIMEOUT_S", "120"))
CHECK = int(os.environ.get("SGLANG_MUSE_TLX_CHECK", "0"))
ENABLED = TPMOE or K2

_shared = {}  # workspaces, one per process (calls run in layer order on one stream)


class TlxTpLayer:
    """Per-layer operands of the TLX decode MoE layer, built in ``prepare``."""

    def __init__(self):
        self.tp_weights = None  # (w13, s13, w2, s2) in tpmoe_mxfp4 layout
        self.unpool = None  # BF16 (8192, H / TP): this rank's K slice of the unpooler
        self.route = None  # route= operands of K2
        self.check_counts = {}

    def k3(self, rows: int) -> bool:
        return self.tp_weights is not None and TPMOE_MIN_ROWS <= rows <= TPMOE_MAX_ROWS

    def k2(self, rows: int) -> bool:
        return self.route is not None and K2_MIN_ROWS <= rows <= K2_MAX_ROWS


def _parallel():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel()


def _layer_ok(layer) -> bool:
    moe = layer.mlp
    from sglang.srt.rocm_muse_spark.model import MuseSpark1xMoE, MuseSpark1xMxfp4Experts

    return (
        isinstance(moe, MuseSpark1xMoE)
        and isinstance(moe.experts, MuseSpark1xMxfp4Experts)
        and not moe.experts.native_dropped
        and moe.experts.w13_weight.numel() > 0
        and moe.expert_hidden_size == 4096
        and moe.intermediate_size == 4096
        and moe.hidden_size == 8192
        and moe.num_experts == 256
        and moe.top_k == 8
        and moe.post_expert_proj is not None
        and moe.pre_expert_proj is not None
    )


@torch.no_grad()
def _gather_tp_experts(experts, group, world: int, rank: int):
    """EP layout (this rank's whole experts) -> this rank's 1/world slice of every expert, natural layout."""
    w13, s13 = experts.w13_weight.data, experts.w13_weight_scale.data
    w2, s2 = experts.w2_weight.data, experts.w2_weight_scale.data
    e_loc, two_i, hh = w13.shape
    i = two_i // 2
    h = w2.shape[1]
    ir, c = i // world, h // world
    parts = []
    for j in range(world):
        gate = w13[:, j * ir : (j + 1) * ir]
        up = w13[:, i + j * ir : i + (j + 1) * ir]
        sg = s13[:, j * ir : (j + 1) * ir]
        su = s13[:, i + j * ir : i + (j + 1) * ir]
        parts.append(
            torch.cat(
                [
                    torch.cat([gate, up], 1).reshape(e_loc, -1),
                    torch.cat([sg, su], 1).reshape(e_loc, -1),
                    w2[:, j * c : (j + 1) * c].reshape(e_loc, -1),
                    s2[:, j * c : (j + 1) * c].reshape(e_loc, -1),
                ],
                1,
            )
        )
    send = torch.stack(parts).contiguous()  # [world, e_loc, per_expert_bytes]
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    del send, parts
    recv = recv.view(world * e_loc, -1)  # global expert order (rank-major EP placement)
    n13, ns13, n2 = 2 * ir * hh, 2 * ir * s13.shape[2], c * w2.shape[2]
    tw13 = recv[:, :n13].reshape(-1, 2 * ir, hh)
    ts13 = recv[:, n13 : n13 + ns13].reshape(-1, 2 * ir, s13.shape[2])
    tw2 = recv[:, n13 + ns13 : n13 + ns13 + n2].reshape(-1, c, w2.shape[2])
    ts2 = recv[:, n13 + ns13 + n2 :].reshape(-1, c, s2.shape[2])
    from triton.tlx import ops

    out = ops.tpmoe_mxfp4_prepare_weights(
        tw13.contiguous(), ts13.contiguous(), tw2.contiguous(), ts2.contiguous()
    )
    del recv
    return tuple(t.contiguous() for t in out)


@torch.no_grad()
def prepare(model) -> None:
    """Build the TLX operands of every eligible MoE layer; call from post_load_weights before the a4w4 copies drop
    the stored expert layout. Collective over the TP group."""
    if not ENABLED:
        return
    par = _parallel()
    group = par.tp_group
    world = dist.get_world_size(group.device_group)
    rank = dist.get_rank(group.device_group)
    if world != 8 or par.moe_ep_size != world or par.moe_ep_rank != rank or par.attn_tp_size != world:
        logger.warning(
            "TLX decode MoE needs TP8 = EP8 = attention TP8 with matching ranks; leaving it off"
        )
        return
    from triton.tlx import ops
    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    layers = [layer for layer in model.model.layers if _layer_ok(layer)]
    before = torch.cuda.memory_allocated()
    for layer in layers:
        st = TlxTpLayer()
        moe = layer.mlp
        if TPMOE:
            st.tp_weights = _gather_tp_experts(moe.experts, group.device_group, world, rank)
            c = moe.expert_hidden_size // world
            st.unpool = moe.post_expert_proj.weight.data[:, rank * c : (rank + 1) * c].contiguous()
        if K2:
            packed = getattr(moe, "router_pooler_packed_weight", None)
            fp8 = getattr(moe, "router_pooler_fp8_weight", None)
            if packed is None or fp8 is None:
                from sglang.kernels.ops.moe.router_pooler_topk import (
                    pack_joint_router_pooler_weight,
                    quantize_joint_pooler,
                )

                packed = pack_joint_router_pooler_weight(moe.router.weight, moe.pre_expert_proj.weight)
                fp8w, fp8s = quantize_joint_pooler(packed)
            else:
                fp8w, fp8s = fp8, moe.router_pooler_fp8_scale
            st.route = dict(
                pooler_fp8=(fp8w, fp8s),
                router=packed[4096:].contiguous(),
                bias=moe.expert_bias.float().contiguous(),
                norm_weight=None,  # set in finalize_prepare (needs the cached effective weight)
                multiplier=float(moe.router_multiplier),
                scale=float(moe.route_scale),
                eps=float(moe.pre_expert_norm.eps),
            )
        layer._tlx_tp = st
    torch.cuda.synchronize()
    cpu = group.cpu_group
    if TPMOE:
        _shared["k3"] = tb.TpExpertsWorkspace(4096, 4096 // world, group=cpu, boundary_cols=8192)
    if K2:
        _shared["k2"] = ops.mm_all_reduce_norm_residual_norm_workspace(8192, group=cpu, route=True)
    logger.info(
        "TLX decode MoE: %d layers, tpmoe=%s (rows %d-%d) k2=%s (rows %d-%d, route from %d) unit_order=%s qkv_fp8=%s; "
        "extra weights %.1f GB per GPU",
        len(layers), TPMOE, TPMOE_MIN_ROWS, TPMOE_MAX_ROWS, K2, K2_MIN_ROWS, K2_MAX_ROWS, K2_ROUTE_MIN_ROWS, UNIT_ORDER,
        QKV_FP8,
        (torch.cuda.memory_allocated() - before) / 1e9,
    )  # fmt: skip


def finalize_prepare(model) -> None:
    """After the norms cached their effective weights (end of post_load_weights)."""
    for layer in model.model.layers:
        st = getattr(layer, "_tlx_tp", None)
        if st is not None and st.route is not None:
            w = layer.mlp.pre_expert_norm._get_effective_weight()
            st.route["norm_weight"] = w.contiguous()


def _opt(t):
    return None if t is None or t.numel() == 0 else t


def applies(layer, rows: int, forward_batch, sp, ffn_boundary) -> bool:
    st = getattr(layer, "_tlx_tp", None)
    return (
        st is not None
        and sp is None
        and ffn_boundary is not None
        and forward_batch.forward_mode.is_decode()
        and (st.k3(rows) or st.k2(rows))
    )


def _post_expert_norm(moe):
    from sglang.srt.rocm_muse_spark.model import _post_expert_norm_args

    w, gain, _ = _post_expert_norm_args(moe.post_expert_norm)
    w = None if w is None else w.detach()
    return w, float(gain), float(moe.post_expert_norm.eps)


def _k2(layer, st, core, stream, route=True):
    from triton.tlx import ops

    bnd = layer._fused_attn_boundary
    bnd._ensure_cached_weights(torch.bfloat16)
    alpha = _opt(bnd._cc_alpha) if bnd._use_residual_gate else None
    beta = _opt(bnd._cc_beta) if bnd._use_residual_gate else None
    res = ops.mm_all_reduce_norm_residual_norm(
        core, layer.self_attn.o_proj.weight.detach(), stream, _shared["k2"],
        post_weight=_opt(bnd._cc_post_weight) if bnd._post_norm.has_weight else None,
        post_norm_input_scale=bnd._post_norm_is_input_scale,
        pre_weight=_opt(bnd._cc_pre_weight) if bnd._pre_norm.has_weight else None,
        alpha=alpha, beta=beta, post_eps=bnd._post_norm.eps, pre_eps=bnd._pre_norm.eps,
        fp8_out=route, timeout_s=TIMEOUT_S, route=st.route if route else None,
    )  # fmt: skip
    if not route:
        return res[0], res[1], None, None, None, None
    out, new_stream, xq, xs, expert_input, scores, ids = res
    return out, new_stream, (xq, xs), expert_input, scores, ids


def _k3(layer, st, expert_input, ids, scores, stream, ffn_boundary, pre_norm_dtype):
    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    moe = layer.mlp
    ffn_boundary._ensure_cached_weights(torch.bfloat16)
    gated = ffn_boundary._use_residual_gate
    bnd = tb.TpBoundary(
        st.unpool,
        stream,
        _opt(ffn_boundary._cc_post_weight) if ffn_boundary._post_norm.has_weight else None,
        _opt(ffn_boundary._cc_pre_weight) if ffn_boundary._pre_norm.has_weight else None,
        _opt(ffn_boundary._cc_alpha) if gated else None,
        _opt(ffn_boundary._cc_beta) if gated else None,
        float(ffn_boundary._post_norm.eps),
        float(ffn_boundary._pre_norm.eps),
        bool(ffn_boundary._post_norm_is_input_scale),
        pre_norm_dtype is torch.bfloat16,
    )
    w, gain, eps = _post_expert_norm(moe)
    return tb.tpmoe_mxfp4(
        expert_input.contiguous(), ids.to(torch.int32).contiguous(), scores.float().contiguous(), *st.tp_weights,
        _shared["k3"], norm_weight=w, eps=eps, gain=gain, mids_quant="flydsl", accumulate="fp32",
        boundary=bnd, unit_order=UNIT_ORDER, timeout_s=TIMEOUT_S,
    )  # fmt: skip


def k3_applies(layer, rows: int) -> bool:
    st = getattr(layer, "_tlx_tp", None)
    return st is not None and st.k3(rows)


def forward_k3(layer, stream, ffn_input, ffn_input_fp8, ffn_boundary, pre_norm_dtype):
    """The MoE half of a decode layer after the attention boundary: stock (or TLX front) routing, then K3;
    returns (stream, next attention input, its FP8 copy or None)."""
    st = layer._tlx_tp
    rows = ffn_input.shape[0]
    scores, ids, expert_input, _ = layer.mlp.route(ffn_input, x_fp8=ffn_input_fp8, allow_tlx_front=True)
    nxt, stream = _k3(layer, st, expert_input, ids, scores, stream, ffn_boundary, pre_norm_dtype)
    fp8_next = None
    if QKV_FP8 and rows > 32:
        from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_rows

        fp8_next = quantize_rows(nxt)
    return stream, nxt, fp8_next


def _rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _check(layer, st, positions, in_stream, core, forward_batch, ffn_boundary, pre_norm_dtype, use_k2, use_k3,
           stream, nxt, k2_stream, expert_input, scores, ids):  # fmt: skip
    """Stage by stage against the stock ops on the same inputs (debug): the attention boundary + routing, then the
    MoE tail from the TLX routing."""
    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    from sglang.srt.rocm_muse_spark import model as m

    moe = layer.mlp
    rows = core.shape[0]
    msg = [f"layer={layer.layer_idx} rows={rows} k2={use_k2} k3={use_k3}"]
    if use_k2:
        attn_output = layer.self_attn.o_proj(core)[0]
        if m._DENSE_FP8 and 0 < rows <= m.router_pooler.FP8_JOINT_MAX_M:
            ffn_input, s_stream, _, xq, xs = layer._fused_attn_boundary.forward_fp8(in_stream, attn_output)
            fp8 = (xq, xs)
        else:
            ffn_input, s_stream, _ = layer._fused_attn_boundary.forward(in_stream, attn_output)
            fp8 = None
        s_scores, s_ids, s_x, _ = moe.route(ffn_input, x_fp8=fp8)
        same_ids = float((torch.sort(s_ids.long(), 1)[0] == torch.sort(ids.long(), 1)[0]).float().mean())
        msg.append(
            f"K2: stream_eq={torch.equal(k2_stream, s_stream)} stream_rel={_rel(k2_stream, s_stream):.2e} "
            f"ids_same={same_ids:.4f} expert_in_rel={_rel(expert_input, s_x):.2e}"
        )
    if use_k3:
        out = moe.run_experts(expert_input, scores, ids, False, moe.uses_a4w4(rows, False))
        out = tensor_model_parallel_all_reduce(out)
        r_next, r_stream, _ = ffn_boundary.forward(
            k2_stream, moe.unpool(out), branch_dtype=torch.bfloat16, pre_norm_dtype=pre_norm_dtype
        )
        msg.append(f"K3: next_rel={_rel(nxt, r_next):.2e} stream_rel={_rel(stream, r_stream):.2e}")
    logger.info("TLX_CHECK %s", " | ".join(msg))


def forward(layer, positions, stream, attn_input, forward_batch, ffn_boundary, pre_norm_dtype, attn_input_fp8):
    """The decode layer with K2 and/or K3; returns (stream, next attention input, its FP8 copy or None)."""
    st = layer._tlx_tp
    rows = attn_input.shape[0]
    use_k2, use_k3 = st.k2(rows), st.k3(rows)
    moe = layer.mlp
    in_stream = stream
    core = None
    if use_k2:
        core = layer.self_attn(positions, attn_input, forward_batch, x_fp8=attn_input_fp8, skip_o_proj=True)
        core = core.reshape(rows, -1).contiguous()
        if rows >= K2_ROUTE_MIN_ROWS:
            _, stream, _, expert_input, scores, ids = _k2(layer, st, core, stream)
        else:
            ffn_input, stream, _, _, _, _ = _k2(layer, st, core, stream, route=False)
            scores, ids, expert_input, _ = moe.route(ffn_input)
    else:
        from sglang.srt.rocm_muse_spark import model as m

        attn_output = layer.self_attn(positions, attn_input, forward_batch, x_fp8=attn_input_fp8)
        core = attn_output
        if m._DENSE_FP8 and m.router_pooler.FP8_JOINT_MIN_M <= rows <= m.router_pooler.FP8_JOINT_MAX_M:
            ffn_input, stream, _, xq, xs = layer._fused_attn_boundary.forward_fp8(stream, attn_output)
            fp8 = (xq, xs)
        else:
            ffn_input, stream, _ = layer._fused_attn_boundary.forward(stream, attn_output)
            fp8 = None
        scores, ids, expert_input, _ = moe.route(ffn_input, x_fp8=fp8)
    k2_stream = stream
    if use_k3:
        nxt, stream = _k3(layer, st, expert_input, ids, scores, stream, ffn_boundary, pre_norm_dtype)
    else:
        output = moe.run_experts(expert_input, scores, ids, False, moe.uses_a4w4(rows, False))
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        output = tensor_model_parallel_all_reduce(output)
        nxt, stream, _ = ffn_boundary.forward(
            stream, moe.unpool(output), branch_dtype=torch.bfloat16, pre_norm_dtype=pre_norm_dtype
        )
    if CHECK and not torch.cuda.is_current_stream_capturing():
        n = st.check_counts.get(rows, 0)
        if n < CHECK:
            st.check_counts[rows] = n + 1
            _check(layer, st, positions, in_stream, core, forward_batch, ffn_boundary, pre_norm_dtype, use_k2,
                   use_k3, stream, nxt, k2_stream, expert_input, scores, ids)  # fmt: skip
    fp8_next = None
    if QKV_FP8 and rows > 32:
        from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_rows

        fp8_next = quantize_rows(nxt)
    return stream, nxt, fp8_next

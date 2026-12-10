# Muse Spark Open on MI350X / MI355X with fbtriton TLX kernels

Reproduces stock SGLang vs SGLang with the gfx950 TLX kernels of
[facebookexperimental/triton](https://github.com/facebookexperimental/triton) (`triton.tlx.ops`)
for `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` on one node of 8 GPUs (TP8/EP8).

## What changes from stock

| | Stock | TLX |
|---|---|---|
| Image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203` (`sha256:2648b731…`, SGLang `22b626be16`) | the same image, built by `Dockerfile` |
| Triton | ROCm Triton 3.8.0 | facebookexperimental/triton `6f4f919e` (3.9.0+fb, provides TLX and `triton.tlx.ops`) |
| SGLang | `22b626be16` | this branch: `22b626be16` + `rocm_muse_spark/tlx_ops.py`, `tlx_tp_moe.py`, `tlx_monokernel.py` and one branch per kernel call site |
| Environment | none | the `SGLANG_TLX_*` / `SGLANG_MUSE_TLX_*` switches below |
| `--mem-fraction-static` | 0.85 | 0.86 |

ROCm, PyTorch, AITER, FlyDSL, the server flags and the benchmark client are the same in both.
With no switch set, the TLX image runs stock SGLang compiled by the TLX build of Triton
(the `control` configuration).

## Run

```bash
docker build -f benchmark/muse_fbtriton_tlx/Dockerfile -t muse-fbtriton-tlx .   # from the repo root, ~40 min
export MODEL_DIR=/path/to/Muse-Spark-Open-816B-A42B-Quark-MXFP4   # revision 17159bf7
export DATA_DIR=/path/to/data      # holds ShareGPT_V3_unfiltered_cleaned_split.json
benchmark/muse_fbtriton_tlx/serve.sh tlx        # or: stock | control
docker exec -i muse-tlx bash -s -- tlx < benchmark/muse_fbtriton_tlx/bench.sh
docker rm -f muse-tlx
```

`serve.sh` prints the TLX kernels that ran (`TLX hook engaged: <op>` in the server log).
`bench.sh` runs a warm-up, three runs per batch size (1–64, IL 8192 / OL 1024, prefix cache flushed
before each run) and five cold 8K prefills, then prints median TPOT and tokens/s per GPU.

## Kernels of the post and their switches

`serve.sh tlx` turns on every TLX kernel of the measured configuration (all rows but `moe_mxfp4_a16w4`):

| Kernel (tlx.ops) | Upstream PR | Switch |
|---|---|---|
| `moe_mxfp4_a16w4` (prefill) and its decode engine (up to 64 tokens) | facebookexperimental/triton#5109, #5203 | `SGLANG_TLX_MOE_A16W4` |
| `moe_router_topk_align` | #5192 | `SGLANG_TLX_MOE_FRONT` |
| `moe_routing`, `router_gemm` | #5013, #5128 | `SGLANG_TLX_MOE_FRONT`, `SGLANG_TLX_ROUTER_GEMM` |
| Paged attention with FP8 K/V (prefill) | #4987, #5036, #5111 | `SGLANG_TLX_PREFILL_ATTN` |
| Paged decode plans for 2 KV heads, int64 lengths, output norm × gate | #5228, #5672, #5711 | `SGLANG_TLX_PAGED_DECODE` |
| `qk_norm_rope_kv_cache` | #5114 | `SGLANG_TLX_QK_NORM_ROPE`, `SGLANG_TLX_QKV` |
| `rmsnorm`, `norm_residual_norm`, `rmsnorm_gate` | #5062, #5069, #5126 | `SGLANG_TLX_NORM_RESIDUAL_NORM`, `SGLANG_TLX_RMSNORM_GATE` |
| `mm` decode plans | #5229, #4720 | `SGLANG_TLX_MM`, `SGLANG_TLX_QKV` |
| `all_reduce` + cooperative boundary (up to 8 rows) | #5232 | `SGLANG_TLX_ALL_REDUCE` |
| `tpmoe_mxfp4` (with `moe_finalize_sharded`, `moe_mxfp4_mids_all_gather`) | #5558, #5559, #5560, #5561, #5673, #5741 | `SGLANG_MUSE_TLX_TPMOE`, `SGLANG_MUSE_TLX_UNIT_ORDER=count` |
| `mm_all_reduce_norm_residual_norm` with `route=` (o_proj, all-reduce, boundary norms, pooler, router, top-8 in one launch) | #5620, #5712 | `SGLANG_MUSE_TLX_K2` |
| `moe_mxfp4_sort_quant` | #5356 | `SGLANG_TLX_MOE_SORT_QUANT` |
| `muse_decode_monokernel` (layers 1–60 in one launch per GPU, batch sizes 1, 2, 4, 8) | #5665 | `SGLANG_TLX_MONOKERNEL`, `SGLANG_TLX_MONOKERNEL_WIDTHS=1,2,4,8` |

`SGLANG_TLX_MOE_A16W4` is not set by `serve.sh tlx`: `tpmoe_mxfp4` serves the decode experts and prefill
experts stay on the stock A4W4 path, which is faster at prefill sizes. `serve.sh tlx` also sets
`SGLANG_TLX_QKV_ROWS=1-64`, `SGLANG_TLX_PAGED_DECODE_FULL_MAX_ROWS=1073741824`, `SGLANG_TLX_RMSNORM_GATE_MIN_ROWS=1`
and `SGLANG_TLX_ALL_REDUCE_MAX_ROWS=64`. The monokernel also supports batch size 16, but there it was slower than
the kernels above on MI350X, so `serve.sh` limits it to 1–8.

## Switches

All off by default, read once when the server starts. A hook runs only on gfx950 with
`triton.tlx.ops` installed and for shapes its kernel supports; otherwise the stock kernel runs.

| Switch | `tlx.ops` kernel | Replaces | Applies to |
|---|---|---|---|
| `SGLANG_TLX_PAGED_DECODE` | `paged_attention_decode` (output RMSNorm × gate in its reduce) | AITER decode attention + norm-gate | decode, sliding-window layers, FP8 KV |
| `SGLANG_TLX_QKV` | `mm` + `qk_norm_rope_kv_cache` | QKV projection + QK norm / RoPE / KV write | rows in `SGLANG_TLX_QKV_ROWS` (`1,17-32`) |
| `SGLANG_TLX_QK_NORM_ROPE` | `qk_norm_rope_kv_cache` | QK norm / RoPE / FP8 KV write | ≤ `SGLANG_TLX_QK_NORM_ROPE_MAX_ROWS` (512) |
| `SGLANG_TLX_RMSNORM_GATE` | `rmsnorm_gate` | attention output norm-gate | ≥ `SGLANG_TLX_RMSNORM_GATE_MIN_ROWS` (512) |
| `SGLANG_TLX_PREFILL_ATTN` | `paged_attention_prefill` | extend attention | BF16 q, BF16/FP8 K/V |
| `SGLANG_TLX_MM` | `mm` | o_proj, BF16 pooler / unpooler | ≤ `SGLANG_TLX_MM_MAX_ROWS` (64), shapes with a plan |
| `SGLANG_TLX_NORM_RESIDUAL_NORM` | `norm_residual_norm`, `rmsnorm` | layer-boundary and pre-expert norms | BF16 outputs |
| `SGLANG_TLX_ALL_REDUCE` | `all_reduce_norm_residual_norm` | attention all-reduce + boundary | decode, ≤ `SGLANG_TLX_ALL_REDUCE_MAX_ROWS` (8) |
| `SGLANG_TLX_ROUTER_GEMM` | `router_gemm` | router GEMV | outside the joint router / pooler |
| `SGLANG_TLX_MOE_FRONT` | `moe_router_topk_align` | router + top-k + expert alignment | 1–64 rows |
| `SGLANG_TLX_MOE_SORT_QUANT` | `moe_mxfp4_sort_quant` | A4W4 MoE sort + MXFP4 quantization | 1–64 rows |
| `SGLANG_TLX_MOE_A16W4` | `moe_mxfp4_a16w4` | A4W4 experts | MXFP4 layers |
| `SGLANG_MUSE_TLX_TPMOE` | `tpmoe_mxfp4` | decode MoE block: sort/quant, expert GEMMs, finalize, unpooler, all-reduce, next norm boundary | decode, 1–64 rows (`SGLANG_MUSE_TLX_TPMOE_{MIN,MAX}_ROWS`), layers 1–60 |
| `SGLANG_MUSE_TLX_K2` | `mm_all_reduce_norm_residual_norm` with `route=` | o_proj, all-reduce, boundary norms, pooler, router, top-k and sort | with `TPMOE`, decode rows ≤ `SGLANG_MUSE_TLX_K2_MAX_ROWS`, layers 1–60 |
| `SGLANG_TLX_MONOKERNEL` | `muse_decode_monokernel` | the whole decoder layer | plain decode at the widths in `SGLANG_TLX_MONOKERNEL_WIDTHS` (`1,2,4,8,16`), layers 1–60, FP8 KV |

Numerics: `MOE_A16W4` keeps expert activations in BF16 (stock A4W4 quantizes them to MXFP4) and
keeps a second, natural-layout copy of the expert weights; `MOE_FRONT` may differ from stock routing
weights in the last bit; `ALL_REDUCE` and `NORM_RESIDUAL_NORM` produce no FP8 copy of the boundary
output; `PREFILL_ATTN` keeps the query in BF16. `TPMOE` keeps a tensor-parallel copy of the experts next to the
expert-parallel one that prefill uses (about 51 GB more weights per GPU, smaller KV-cache pool) and sums each
expert's partial outputs across GPUs before the per-expert norm.

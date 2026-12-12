"""fla's gated ``chunk_bwd_dqkwg`` (per-token gate ``g``, no delta-rule ``w``) as a Triton kernel that Hopper compiles
correctly under Triton in [3.4, 3.7.1).

fla's kernel computes the intra-chunk score gradient ``ds = do @ v^T`` once and feeds ``tl.trans(ds)`` to the ``dk``
dot. ``ds`` is a dot result, held in the wgmma accumulator layout; Triton 3.4+ on SM90 emits wrong code for the
transpose of a tensor in that layout, which corrupts ``dk`` and through it ``dg`` (fla #640, root cause in fla PR #826).
This kernel never transposes a dot result: it accumulates ``ds^T = v @ do^T`` as a second dot from the loaded tiles,
which costs one ``[BT, BV] x [BV, BT]`` product per value block, and applies the transposed causal mask and gate to it.

Derived from fla-org/flash-linear-attention (MIT), ``fla/ops/common/chunk_o.py`` at v0.6.0. Registered as an fla
backend ahead of Halo's torch replacement (``gated_delta_backward.py``), so ``chunk_simple_gla``'s backward reaches it
with no change to fla."""

import torch
import triton
import triton.language as tl
from fla.backends import BaseBackend, register
from fla.ops.utils import prepare_chunk_indices

from halo.kernels.gated_delta_backward import TorchGatedBackwardBackend, uses_torch_gated_backward


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=s) for w in (2, 4, 8) for s in (1, 2, 3, 4)],
    key=["H", "HV", "K", "V", "BT", "BK", "BV", "STATE_V_FIRST", "FP32_DOT", "DS_PRECISION"],
)
@triton.jit(do_not_specialize=["T"])
def _chunk_bwd_dqkg_kernel(
    q,
    k,
    v,
    g,
    h,
    do,
    dh,
    dq,
    dk,
    dg,
    cu_seqlens,
    chunk_indices,
    scale,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    FP32_DOT: tl.constexpr,
    DS_PRECISION: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """One (key block, chunk) x (batch, value head) tile. Writes ``dq``, ``dk`` per value head and ``dg`` per key
    block; ``g`` is the chunk-local cumulative log2 gate."""
    pid = tl.program_id(0).to(tl.int64)
    i_k, i_t = pid % tl.cdiv(K, BK), pid // tl.cdiv(K, BK)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV

    total = (B * T).to(tl.int64)
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        i_tg = i_b * tl.cdiv(T, BT) + i_t
        bos = i_b * T

    v += (bos * HV + i_h) * V
    do += (bos * HV + i_h) * V
    h += (i_tg * HV + i_h).to(tl.int64) * K * V
    dh += (i_tg * HV + i_h).to(tl.int64) * K * V
    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    dq += (bos * HV + i_h) * K
    dk += (bos * HV + i_h) * K
    g += bos * HV + i_h
    dg += i_k * total * HV + bos * HV + i_h

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = i_k * BK + tl.arange(0, BK)
    m_qk = m_t[:, None] & (o_k < K)[None, :]

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)  # ds[t, s]  = do_t . v_s
    b_dst = tl.zeros([BT, BT], dtype=tl.float32)  # dst[s, t] = v_s . do_t, its own dot: never trans(ds)
    b_dg_last = tl.zeros([1], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        b_v = tl.load(v + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
        b_do = tl.load(do + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
        m_h = m_v[:, None] & (o_k < K)[None, :]
        o_h = o_v[:, None] * K + o_k[None, :] if STATE_V_FIRST else o_v[:, None] + o_k[None, :] * V
        b_h = tl.load(h + o_h, mask=m_h, other=0.0)
        b_dh = tl.load(dh + o_h, mask=m_h, other=0.0)
        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))
        b_ds = tl.dot(b_do, tl.trans(b_v), b_ds)
        b_dst = tl.dot(b_v, tl.trans(b_do), b_dst)
        b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
        b_dk = tl.dot(b_v, b_dh.to(b_v.dtype), b_dk)

    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_g = tl.load(g + o_t * HV, mask=m_t, other=0.0)
    i_last = tl.minimum(i_t * BT + BT, T) - 1
    b_g_last = tl.load(g + i_last * HV)

    b_dg_last *= tl.math.exp2(b_g_last)
    b_dq = b_dq * tl.math.exp2(b_g)[:, None] * scale
    b_dk = b_dk * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0)[:, None]
    b_dg_last += tl.sum(b_dk * b_k)

    # Validity on both sides: a padding row's zero gate against a strongly decayed one overflows exp2.
    m_valid = m_t[:, None] & m_t[None, :]
    m_low = (o_t[:, None] >= o_t[None, :]) & m_valid  # ds[t, s]: s <= t
    m_up = (o_t[:, None] <= o_t[None, :]) & m_valid  # dst[s, t]: s <= t
    b_ds = tl.where(m_low, b_ds * tl.math.exp2(b_g[:, None] - b_g[None, :]), 0) * scale
    b_dst = tl.where(m_up, b_dst * tl.math.exp2(b_g[None, :] - b_g[:, None]), 0) * scale
    b_ds = b_ds.to(b_k.dtype)
    b_dst = b_dst.to(b_q.dtype)
    if FP32_DOT:
        if DS_PRECISION == "default":
            b_dq = tl.dot(b_ds, b_k, b_dq)
            b_dk = tl.dot(b_dst, b_q, b_dk)
        else:
            b_dq = tl.dot(b_ds, b_k, b_dq, input_precision=DS_PRECISION)
            b_dk = tl.dot(b_dst, b_q, b_dk, input_precision=DS_PRECISION)
    else:
        b_dq = tl.dot(b_ds, b_k, b_dq)
        b_dk = tl.dot(b_dst, b_q, b_dk)

    b_dg = tl.sum(b_dq * b_q, axis=1) - tl.sum(b_dk * b_k, axis=1)
    b_dg = tl.where(o_t < i_last, b_dg, b_dg + b_dg_last)
    tl.store(dq + o_t[:, None] * (HV * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_qk)
    tl.store(dk + o_t[:, None] * (HV * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_qk)
    tl.store(dg + o_t * HV, b_dg, mask=m_t)


def chunk_bwd_dqkwg_ssd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    ds_precision: str = "default",
) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """fla's ``chunk_bwd_dqkwg`` for a per-token gate: ``(dq, dk, None, dg)``, ``dq``/``dk`` summed over the value
    heads that share a key head. Raises on the delta-rule (``w``) or constant-gate (``g_gamma``) forms.
    ``ds_precision`` is the fp32 inputs' precision on the two score-gradient dots; ``default`` takes Triton's fp32
    default, as fla's other scan kernels do, so ``TRITON_F32_DEFAULT=tf32x3`` moves every fp32 dot of the scan."""
    if g is None or g_gamma is not None or w is not None:
        raise ValueError("chunk_bwd_dqkwg_ssd covers the per-token gate only: g set, g_gamma and w None")
    B, T, H, K = k.shape
    V, HV = v.shape[-1], v.shape[2]
    BT = chunk_size
    scale = K**-0.5 if scale is None else scale
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = min(max(triton.next_power_of_2(K), 16), 128)
    BV = min(max(triton.next_power_of_2(V), 16), 128)
    NK = triton.cdiv(K, BK)

    dq = q.new_empty(B, T, HV, K)
    dk = k.new_empty(B, T, HV, K)
    dg = torch.empty(NK, *g.shape, dtype=torch.float32, device=g.device)
    _chunk_bwd_dqkg_kernel[(NK * NT, B * HV)](
        q,
        k,
        v,
        g,
        h,
        do,
        dh,
        dq,
        dk,
        dg,
        cu_seqlens,
        chunk_indices,
        scale,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        STATE_V_FIRST=state_v_first,
        FP32_DOT=q.dtype == torch.float32,
        DS_PRECISION=ds_precision,
    )
    if H != HV:
        dq = dq.view(B, T, H, HV // H, K).sum(3)
        dk = dk.view(B, T, H, HV // H, K).sum(3)
    return dq, dk, None, dg.sum(0)


class SsdDqkwgBackend(BaseBackend):
    """fla backend for the gated ``chunk_bwd_dqkwg``: this kernel, ahead of Halo's torch replacement."""

    backend_type = "halo_ssd_triton"
    priority = TorchGatedBackwardBackend.priority - 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, dv=None, **kwargs):
        if g is None or g_gamma is not None or w is not None or dv is not None:
            return False, "the SSD kernel covers the per-token gate without the delta rule only"
        if not uses_torch_gated_backward():
            return False, "fla runs its own Triton kernel on this device and Triton release"
        return True, None

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_ssd)


def register_ssd_dqkwg() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(SsdDqkwgBackend)

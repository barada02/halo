#!/usr/bin/env python
"""Halo's Triton gated ``chunk_bwd_dqkwg`` against the torch kernel run in fp64, at the shapes that reach it: Nemotron-H's
scan (64 heads of key width 128 and value width 64) and Ring's Lightning Attention (16 heads of 128), plus grouped key
heads; one row with a partial last chunk and a packed row, fp32 and bf16 inputs, Mamba2's init decay and strong decay.
Then ``chunk_simple_gla``'s backward through fla's dispatch: it must reach this kernel and match fla's recurrence.
"""

import math
import sys

import torch
import triton
from fla.ops.simple_gla import chunk_simple_gla
from fla.ops.simple_gla.naive import naive_recurrent_simple_gla
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2

from halo.kernels import ssd_dqkwg
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_torch, uses_torch_gated_backward
from halo.kernels.ssd_dqkwg import SsdDqkwgBackend, chunk_bwd_dqkwg_ssd
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err
from tests.common.rank_log import log

SEED = 1234
CHUNK = 64
# (key heads, value heads, key width, value width).
SHAPES = {"nemotron": (64, 64, 128, 64), "ring": (16, 16, 128, 128), "grouped": (8, 64, 128, 64)}
LENGTH = 4000
# Partial chunks and a document shorter than one chunk.
CU_SEQLENS = (0, 700, 2048, 2111, 4000)
# Largest per-step dt: Mamba2's init range, then a decay strong enough that dg is a near-cancelling difference.
DT_MAX = {"init_decay": 1e-1, "strong_decay": 1.0}
# fla's own kernel sits at 1.1e-3 to 1.5e-3 (fp32, TF32 dots) and 2.9e-3 (bf16) from fp64 at these shapes.
TOL = {torch.float32: 5e-3, torch.bfloat16: 1e-2}
OP_INPUTS = ("q", "k", "v", "g")
# bf16 inputs against the fp32 recurrence, as Ring's op test bars it.
TOL_OP_GRAD_COS = 0.9999
TOL_OP_GRAD_FRO = 2e-2


def _kernel_call(shape, dtype, dt_max, cu_seqlens, device) -> dict:
    """A backward call as ``chunk_simple_gla`` makes it: ``g`` the chunk-local cumsum of the log decay in log2 units,
    one state per chunk."""
    heads, value_heads, key_width, value_width = shape
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    rand = lambda *size, scale=1.0: (scale * torch.randn(*size, generator=gen)).to(device, dtype)  # noqa: E731
    decay = -torch.empty(value_heads).uniform_(1, 16, generator=gen)
    dt = torch.empty(1, LENGTH, value_heads).uniform_(math.log(1e-3), math.log(dt_max), generator=gen).exp()
    cu = None if cu_seqlens is None else torch.tensor(cu_seqlens, device=device, dtype=torch.long)
    chunks = triton.cdiv(LENGTH, CHUNK) if cu is None else len(prepare_chunk_indices(cu, CHUNK))
    return {
        "q": rand(1, LENGTH, heads, key_width),
        "k": rand(1, LENGTH, heads, key_width),
        "v": rand(1, LENGTH, value_heads, value_width, scale=0.1),
        "do": rand(1, LENGTH, value_heads, value_width),
        "h": rand(1, chunks, value_heads, key_width, value_width),
        "dh": rand(1, chunks, value_heads, key_width, value_width, scale=0.1),
        "g": chunk_local_cumsum((decay * dt).to(device), chunk_size=CHUNK, scale=RCP_LN2, cu_seqlens=cu),
        "scale": 1.0,
        "cu_seqlens": cu,
        "chunk_size": CHUNK,
    }


def _check_kernel_against_fp64(shape, dtype, dt_max, cu_seqlens, device) -> None:
    call = _kernel_call(shape, dtype, dt_max, cu_seqlens, device)
    wide = {
        name: value.double() if torch.is_tensor(value) and value.is_floating_point() else value
        for name, value in call.items()
    }
    reference = chunk_bwd_dqkwg_torch(**wide)
    got = chunk_bwd_dqkwg_ssd(**call)
    for name, have, want in zip(
        ("dq", "dk", "dg"), (got[0], got[1], got[3]), (reference[0], reference[1], reference[3]), strict=True
    ):
        assert have.shape == want.shape, f"{name} shape {tuple(have.shape)}, the torch kernel's {tuple(want.shape)}"
        assert torch.isfinite(have).all(), f"{name} is not finite"
        error = fro_rel_err(have.double(), want)
        log(f"    {name} {error:.2e}")
        assert error < TOL[dtype], f"{name} is {error:.2e} from fp64, over {TOL[dtype]:.0e}"
    assert got[2] is None, "the kernel returned a dw for a call without the delta rule"


def _op_inputs(device) -> dict[str, torch.Tensor]:
    """Nemotron-H's scan as it calls the op: key heads repeated per value head, ``g = A dt`` per token and head."""
    heads, _, key_width, value_width = SHAPES["nemotron"]
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1)
    decay = -torch.empty(heads).uniform_(1, 16, generator=gen)
    dt = torch.empty(1, LENGTH, heads).uniform_(math.log(1e-3), math.log(1e-1), generator=gen).exp()
    leaves = {
        "q": torch.randn(1, LENGTH, heads, key_width, generator=gen).to(torch.bfloat16),
        "k": torch.randn(1, LENGTH, heads, key_width, generator=gen).to(torch.bfloat16),
        "v": (0.1 * torch.randn(1, LENGTH, heads, value_width, generator=gen)).to(torch.bfloat16),
        "g": decay * dt,
        "do": torch.randn(1, LENGTH, heads, value_width, generator=gen),
    }
    return {name: tensor.to(device) for name, tensor in leaves.items()}


def _fresh(leaves, dtype=None) -> dict[str, torch.Tensor]:
    return {name: leaves[name].detach().to(dtype or leaves[name].dtype).clone().requires_grad_() for name in OP_INPUTS}


def _check_op_reaches_the_kernel(leaves) -> None:
    calls = []
    counted = lambda *args, **kwargs: calls.append(1) or chunk_bwd_dqkwg_ssd(*args, **kwargs)  # noqa: E731
    SsdDqkwgBackend.chunk_bwd_dqkwg = staticmethod(counted)
    try:
        inputs = _fresh(leaves)
        cu_seqlens = torch.tensor(CU_SEQLENS, device=leaves["q"].device, dtype=torch.long)
        o, _ = chunk_simple_gla(inputs["q"], inputs["k"], inputs["v"], g=inputs["g"], scale=1.0, cu_seqlens=cu_seqlens)
        (o.float() * leaves["do"]).sum().backward()
    finally:
        SsdDqkwgBackend.chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkwg_ssd)
    assert calls, "fla dispatched chunk_simple_gla's gated backward elsewhere: the SSD kernel never ran"
    reference = _fresh(leaves, torch.float32)
    outputs = [
        naive_recurrent_simple_gla(*(reference[name][:, s:e] for name in OP_INPUTS), scale=1.0)[0]
        for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)
    ]
    (torch.cat(outputs, dim=1) * leaves["do"]).sum().backward()
    for name in OP_INPUTS:
        cosine = cos_sim(inputs[name].grad, reference[name].grad, label=f"d{name}")
        error = fro_rel_err(inputs[name].grad.float(), reference[name].grad)
        log(f"    d{name}: cosine {cosine:.6f}, relative error {error:.2e} vs the fp32 recurrence")
        assert cosine > TOL_OP_GRAD_COS, f"d{name} cosine {cosine:.6f} under {TOL_OP_GRAD_COS}"
        assert error < TOL_OP_GRAD_FRO, f"d{name} is {error:.2e} from the recurrence, over {TOL_OP_GRAD_FRO:.0e}"


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="ssd_dqkwg")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    for shape_name, shape in SHAPES.items():
        for dtype in (torch.float32, torch.bfloat16):
            for decay_name, dt_max in DT_MAX.items():
                for row_name, cu_seqlens in (("one_row", None), ("packed", CU_SEQLENS)):
                    label = f"{shape_name}-{str(dtype).split('.')[-1]}-{decay_name}-{row_name}"
                    log(f"\n--- kernel vs fp64: {label} ---")
                    record_check(
                        checks,
                        f"kernel_matches_fp64[{label}]",
                        lambda s=shape, d=dtype, t=dt_max, c=cu_seqlens: _check_kernel_against_fp64(
                            s, d, t, c, ctx.device
                        ),
                    )
    apply_fla_launch_options()
    if not uses_torch_gated_backward():
        log("\nfla runs its own kernel here: the dispatch check takes the SSD kernel as if fla refused")
        ssd_dqkwg.uses_torch_gated_backward = lambda: True
    log("\n--- chunk_simple_gla through fla's dispatch, packed row ---")
    record_check(checks, "op_reaches_the_kernel", lambda: _check_op_reaches_the_kernel(_op_inputs(ctx.device)))
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available():
        log("SKIP: needs a CUDA device")
        sys.exit(0)
    run()

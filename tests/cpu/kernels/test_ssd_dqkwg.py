"""The Triton gated chunk backward Halo registers with fla ahead of its torch one: which calls its verifier takes, and
that fla's dispatch tries it before the torch backward and after fla's TileLang backend. The kernel's numbers are
checked on a GPU (``tests/gpu/kernels/test_ssd_dqkwg.py``)."""

import pytest
import torch
from fla import backends as fla_backends
from fla.ops.common import chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import TorchGatedBackwardBackend
from halo.kernels.ssd_dqkwg import SsdDqkwgBackend, chunk_bwd_dqkwg_ssd

# fla's own flags for its #640 check, as on an H100 under the images' Triton 3.6.
HOPPER_TRITON_3_6 = {"IS_NVIDIA_HOPPER": True, "TRITON_ABOVE_3_4_0": True, "TRITON_ABOVE_3_7_1": False}


def _call() -> dict:
    gen = torch.Generator().manual_seed(0)
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    return {
        "q": rand(1, 64, 2, 16),
        "k": rand(1, 64, 2, 16),
        "v": rand(1, 64, 2, 16),
        "do": rand(1, 64, 2, 16),
        "h": rand(1, 1, 2, 16, 16),
        "dh": rand(1, 1, 2, 16, 16),
        "g": -torch.rand(1, 64, 2, generator=gen).cumsum(1),
    }


@pytest.mark.parametrize(
    ("flags", "drop", "extra", "accepted"),
    [
        (HOPPER_TRITON_3_6, (), {}, True),
        (HOPPER_TRITON_3_6, ("g",), {}, False),
        (HOPPER_TRITON_3_6, (), {"g_gamma": torch.zeros(2)}, False),
        (HOPPER_TRITON_3_6, (), {"w": torch.zeros(1, 64, 2, 16)}, False),
        (HOPPER_TRITON_3_6, (), {"dv": torch.zeros(1, 64, 2, 16)}, False),
        ({**HOPPER_TRITON_3_6, "TRITON_ABOVE_3_7_1": True}, (), {}, False),
        ({**HOPPER_TRITON_3_6, "IS_NVIDIA_HOPPER": False}, (), {}, False),
    ],
    ids=[
        "refused_gated_call",
        "no_gate",
        "with_g_gamma",
        "delta_rule_w",
        "delta_rule_dv",
        "triton_3_7_1",
        "not_hopper",
    ],
)
def test_the_verifier_takes_only_refused_calls_without_the_delta_rule(monkeypatch, flags, drop, extra, accepted):
    for name, value in flags.items():
        monkeypatch.setattr(chunk_o, name, value)
    call = {name: value for name, value in _call().items() if name not in drop} | extra
    verdict, reason = SsdDqkwgBackend().chunk_bwd_dqkwg_verifier(**call)
    assert verdict is accepted and (reason is None) is accepted


def test_fla_tries_it_after_tilelang_and_before_the_torch_backward():
    apply_fla_launch_options()
    apply_fla_launch_options()
    registry = fla_backends._get_operation_registry("common")
    assert isinstance(registry._backends[SsdDqkwgBackend.backend_type], SsdDqkwgBackend)
    order = [backend.backend_type for backend in registry._get_sorted_backends()]
    assert order.count(SsdDqkwgBackend.backend_type) == 1
    assert (
        order.index(CommonTileLangBackend.backend_type)
        < order.index(SsdDqkwgBackend.backend_type)
        < order.index(TorchGatedBackwardBackend.backend_type)
    )


@pytest.mark.parametrize("extra", [{"g": None}, {"g_gamma": torch.zeros(2)}, {"w": torch.zeros(1, 64, 2, 16)}])
def test_calls_it_does_not_cover_are_refused(extra):
    with pytest.raises(ValueError, match="per-token gate only"):
        chunk_bwd_dqkwg_ssd(**(_call() | extra))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

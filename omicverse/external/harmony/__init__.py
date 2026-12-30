from __future__ import annotations

"""Vendored harmonypy 2.1.0 (upstream C++ Armadillo backend) for OmicVerse.

The OmicVerse-only MLX/CPU backends of the old 0.2.0 copy are superseded by
harmonypy's upstream `_harmony_cpp` extension. Public API is preserved:
`Harmony`, `run_harmony`, `compute_lisi`, and `get_device`.
"""

from .harmony import Harmony, run_harmony as _run_harmony
from .lisi import compute_lisi

__version__ = "2.1.0"
# Upstream harmonypy release this vendored copy tracks:
__upstream_version__ = "2.1.0"

# Parameters removed upstream that OmicVerse used to accept; dropped with a warning.
_REMOVED_KW = ("reference_values", "cluster_prior", "cluster_fn", "plot_convergence")


def get_device(device=None):
    """Compatibility shim: harmonypy 2.x runs on a C++ CPU backend only."""
    return "cpu"


def run_harmony(data_mat, meta_data, vars_use, *args, device=None, use_gpu=None, **kwargs):
    """OmicVerse-compatible wrapper around harmonypy 2.1.0 `run_harmony`.

    Accepts (and ignores) the legacy `device` / `use_gpu` kwargs — the 2.x C++
    backend is CPU-only, so device selection has no effect. Returns a `Harmony`
    object whose `.result()` is the corrected embedding.
    """
    import warnings

    if use_gpu is not None:
        warnings.warn(
            "harmony 'use_gpu' is deprecated and ignored (harmonypy 2.x C++ backend is CPU-only).",
            FutureWarning, stacklevel=2,
        )
    if device not in (None, "cpu"):
        warnings.warn(
            "harmony 'device=%r' ignored (harmonypy 2.x C++ backend is CPU-only)." % (device,),
            FutureWarning, stacklevel=2,
        )
    for _k in _REMOVED_KW:
        if _k in kwargs:
            warnings.warn(
                "harmony parameter %r is not supported by harmonypy %s and is ignored." % (_k, "2.1.0"),
                FutureWarning, stacklevel=2,
            )
            kwargs.pop(_k)
    return _run_harmony(data_mat, meta_data, vars_use, *args, **kwargs)


__all__ = ["Harmony", "run_harmony", "compute_lisi", "get_device"]

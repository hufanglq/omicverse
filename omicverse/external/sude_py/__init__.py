"""omicverse ``sude_py`` package.

This package vendors upstream **SUDE 0.2.1** (sklearn-style estimator + numba
kernels in ``_sude.py`` / ``_numba_kernels.py``) *and* keeps the legacy
functional API (``no_dims`` / ``k1`` / ``initialize`` / ``T_epoch`` /
``return_neighbors``) that ``omicverse.pp.sude`` was written against.

Order matters: import the upstream 0.2.1 symbols first (``import *`` brings the
upstream ``sude`` with the ``n_components`` signature), then re-export the
legacy ``sude`` **last** so the public ``sude()`` keeps the omicverse-compatible
signature. The upstream estimator is still available as ``SUDE``.
"""

try:  # upstream 0.2.1: SUDE, should_use_numba, memory_budget_for_large, ...
    from ._sude import *  # noqa: F401,F403
except Exception:  # noqa: BLE001
    pass

try:
    from ._sude import SUDE  # noqa: F401
except Exception:  # noqa: BLE001
    pass

try:
    from .learning import should_use_numba, memory_budget_for_large  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# Legacy omicverse functional API used by ``omicverse.pp.sude`` (MUST be last).
try:
    from .sude import sude  # noqa: F401
except Exception:  # noqa: BLE001
    pass

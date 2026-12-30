"""FastCCC: permutation-free cell-cell communication p-values.

Re-implementation of FastCCC 1.1.0 (https://github.com/Svvord/FastCCC, MIT)
by Hou, Ma & Zhou, *Nat Commun* 16, 11428 (2025), without the scanpy and
file-based I/O dependencies of the original package. See ``NOTICE``.

Two keyword arguments carry the 1.1.0 changes: ``small_p_method`` ("acat" by
default, "legacy" for the 1.0.x combination rule) and ``quantile_method``
("closed" by default, "grid" for the 1.0.x tabulated order-statistic null).
"""
from ._core import (
    FastCCCResult,
    cauchy_combine,
    prepare_input,
    run_fastccc_engine,
)
from ._db import CPDBTables, load_cpdb_tables

__all__ = ["CPDBTables", "FastCCCResult", "cauchy_combine", "load_cpdb_tables", "prepare_input",
           "run_fastccc_engine"]

#: official FastCCC release this re-implementation tracks
__upstream_version__ = "1.1.0"

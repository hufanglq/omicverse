"""
SLAT (Spatial-Linked Alignment Tool)

Vendored copy of scSLAT **0.3.0** (https://github.com/gao-lab/SLAT).

Local adaptations kept on top of upstream:

* ``__version__`` is a static string -- upstream calls
  ``importlib.metadata.version("scSLAT")``, which raises
  ``PackageNotFoundError`` for a vendored (non-pip-installed) copy.
* ``model/loaddata.py`` no longer calls the removed
  ``AnnData.concatenate`` (dropped in anndata 0.13; upstream 0.3.0 still
  uses it) and calls ``anndata.concat`` instead.
* ``model/loss.py`` is kept for backwards compatibility even though upstream
  0.3.0 inlined ``feature_reconstruct_loss`` into ``model/train.py``.
"""

from . import model  # noqa: F401
from . import viz  # noqa: F401

name = "scSLAT"
__version__ = "0.3.0"
__upstream_version__ = "0.3.0"
__author__ = "Chen-Rui Xia"

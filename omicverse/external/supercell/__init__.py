"""Pure-Python port of the R **SuperCell** algorithm.

Reference
---------
Bilous et al., *Metacells untangle large and complex single-cell transcriptome
networks*. BMC Bioinformatics 23, 336 (2022).
https://doi.org/10.1186/s12859-022-04861-1

Original R implementation: https://github.com/GfellerLab/SuperCell (tag ``v1.0``).

``supercell.py`` mirrors SuperCell **v1.0**:

* ``scimplify(...)``  — faithful port of ``SCimplify()`` (genes × cells):
  variance-gene selection → per-gene scaling → PCA → kNN (euclidean) → walktrap
  cut to ``round(N / gamma)``.
* ``SuperCell`` / ``supercell_partition(...)`` — embedding-level core used by
  ``omicverse.single.MetaCell`` (same unweighted kNN + walktrap graph as v1.0).

The implementation uses :mod:`igraph` and :mod:`scikit-learn` (both already
omicverse dependencies).
"""

__upstream_version__ = "1.0"

from .supercell import (
    SuperCell,
    SuperCellResult,
    supercell_partition,
    scimplify,
)

__all__ = ["SuperCell", "SuperCellResult", "supercell_partition", "scimplify"]

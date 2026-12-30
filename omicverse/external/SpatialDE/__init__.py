"""SpatialDE (vendored).

Vendored copy of SpatialDE **1.1.3** (https://github.com/Teichlab/SpatialDE,
https://pypi.org/project/SpatialDE/).

Local adaptations kept on top of upstream:

* ``base.py`` imports ``derivative`` from ``.._finite_difference`` and
  ``logsumexp`` from ``scipy.special`` -- upstream 1.1.3's only change over
  1.1.2 was exactly the ``scipy.special.logsumexp`` move, and ``scipy.misc.
  derivative`` no longer exists in modern SciPy.
* ``base.py`` adds ``n_jobs`` / ``use_tqdm`` / ``kernel_space`` /
  ``approx_rank`` / ``approx_seed`` / ``approx_models`` (Nyström low-rank path)
  that ``omicverse.space.svg`` relies on.
* ``util.py`` replaced the removed ``scipy as sp`` numpy aliases with ``numpy``.
"""

__version__ = "1.1.3"
__upstream_version__ = "1.1.3"

from .base import dyn_de  # noqa: E402
from .base import run  # noqa: E402
from .base import model_search  # noqa: E402
from .aeh import fit_patterns  # noqa: E402
from .aeh import spatial_patterns  # noqa: E402

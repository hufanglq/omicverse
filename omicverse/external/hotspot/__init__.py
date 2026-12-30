"""Hotspot (vendored).

Vendored copy of Hotspot **master** (tag ``v1.1.3`` plus the post-tag commits),
https://github.com/YosefLab/Hotspot.

Local adaptations kept on top of upstream:

* ``__version__`` is a static string -- upstream resolves it via
  ``importlib.metadata.version("hotspotsc")``, which raises
  ``PackageNotFoundError`` for a vendored (non-pip-installed) copy.
* ``knn.py`` / ``modules.py`` import ``pynndescent`` / ``statsmodels`` lazily
  inside the functions that need them, to keep ``import omicverse`` light.
* ``plots.py`` / ``hotspot.py`` add a marsilea-based
  ``local_correlation_plot_marsilea`` renderer.
"""

name = "hotspot"
__version__ = "1.1.3"
__upstream_version__ = "1.1.3"
__upstream_ref__ = "master"

from .hotspot import Hotspot  # noqa: E402
from .gpu import is_gpu_available  # noqa: E402

__all__ = ["Hotspot", "is_gpu_available"]

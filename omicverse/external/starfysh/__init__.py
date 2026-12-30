"""Vendored Starfysh 1.2.0.

Upstream's __init__ reconfigures global logging (basicConfig(force=True))
and overwrites NUMEXPR_MAX_THREADS; both are unsafe inside a library, so
only the logger handle and thread hint (when unset) are kept.
"""

import logging
import multiprocessing
import os

__version__ = "1.2.0"

if "NUMEXPR_MAX_THREADS" not in os.environ:
    os.environ["NUMEXPR_MAX_THREADS"] = str(multiprocessing.cpu_count())

LOGGER = logging.getLogger('Starfysh')

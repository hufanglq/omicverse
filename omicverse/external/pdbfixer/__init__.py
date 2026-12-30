"""pdbfixer: fixes problems in PDB files (vendored copy).

Upstream: https://github.com/openmm/pdbfixer (also on PyPI as ``pdbfixer``).
This tree is a verbatim copy of upstream **1.12.0** except for this file,
which omicverse replaces so that importing the package does not require OpenMM:

``pdbfixer.py`` imports ``openmm`` at module scope, so resolving it eagerly
would make ``import omicverse.external.pdbfixer`` fail whenever the ``[md]``
extra is absent - and by extension break any module that merely *mentions*
this package.  Deferring the import keeps the package importable everywhere and
turns a missing backend into the actionable error raised by
:func:`omicverse.mol.md._common.check_md`.
"""

from __future__ import annotations

__all__ = ["PDBFixer"]

# Upstream release this copy was taken from (upstream's own __version__ string
# was never bumped past "1.7" and is therefore not usable as an identifier).
__vendored_version__ = "1.12.0"
__upstream_version__ = "1.12.0"
__upstream_url__ = "https://github.com/openmm/pdbfixer"


def __getattr__(name: str):
    if name == "PDBFixer":
        from .pdbfixer import PDBFixer

        return PDBFixer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(list(globals().keys()) + __all__))

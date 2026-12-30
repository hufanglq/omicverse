from importlib.metadata import version as _version

__all__ = ["__version__"]
__version__ = "0.5.5"  # vendored

from . import preprocessing as pp
from . import tools as tl
from . import plotting as pl

# vendored: omicverse tutorials call fs.ul.* (upstream 0.5.5 dropped the alias)
from . import utilities as ul

# vendored: keep the FlowSig 0.4 flat-keyword API that
# omicverse.space.run_flowsig and the shipped tutorials call.
from . import _compat_legacy  # noqa: F401,E402

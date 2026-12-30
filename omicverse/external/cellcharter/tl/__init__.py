from ._autok import ClusterAutoK
from ._gmm import Cluster, GaussianMixture
try:
    from ._shape import (boundaries, curl, elongation, linearity, purity, relative_component_size_metric)
except Exception:  # vendored: _shape needs optional 'sknw'
    pass
try:
    from ._trvae import TRVAE
except Exception:  # vendored: _trvae needs optional 'scvi-tools'
    pass

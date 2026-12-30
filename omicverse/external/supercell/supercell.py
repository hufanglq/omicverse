"""Pure-Python port of the R **SuperCell** algorithm (GfellerLab/SuperCell, v1.0).

Reference
---------
Bilous et al., *Metacells untangle large and complex single-cell transcriptome
networks*. BMC Bioinformatics 23, 336 (2022).
Original R implementation: https://github.com/GfellerLab/SuperCell (tag ``v1.0``).

This module mirrors the *core* of the official ``SCimplify()`` at v1.0 while
keeping the two entry points omicverse relies on:

``scimplify(...)``
    Faithful re-implementation of ``SCimplify(X, ...)`` operating on a
    **genes × cells** matrix: variance-gene selection → per-gene scaling →
    PCA (``prcomp``/``irlba`` semantics) → kNN graph (``RANN::nn2`` euclidean)
    → ``walktrap`` cut to ``round(N / gamma)`` communities.

``SuperCell(...)`` / ``supercell_partition(...)``
    The embedding-level variant used by ``omicverse.single.MetaCell`` — the
    caller supplies an already-computed representation (e.g. ``X_pca``) and we
    run the *same* graph + walktrap core as v1.0.

Parity notes vs. v1.0 ``R/SCimplify.R`` + ``R/build_knn_graph.R``:

* kNN is built with ``RANN::nn2(k = k.knn)`` which **includes the point itself**
  as its first neighbour; ``igraph::simplify(remove.loops = TRUE)`` then drops
  the self-loop, so each node keeps ``k.knn - 1`` out-neighbours.  We reproduce
  this by requesting ``k`` neighbours and discarding column 0.
* the plain kNN graph is **unweighted** (``igraph::E(graph.knn)$weight <- 1``);
  earlier versions of this file weighted edges by ``1 / distance`` — that is
  fixed here.
* ``cluster_walktrap`` uses ``steps = 4`` (R default) and the dendrogram is cut
  at ``round(N / gamma)`` (``igraph::cut_at``).
* ``do.scale`` standardises each gene with the sample SD (``stats::scale``,
  ``ddof = 1``); ``prcomp(center = FALSE, scale. = FALSE)`` is reproduced with
  a plain SVD (``x = u @ diag(d)``, ``rotation = v``); the fast path
  (``irlba``) is reproduced with ``scipy.sparse.linalg.svds``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# kNN graph (mirrors R/build_knn_graph.R "coordinates" branch)
# --------------------------------------------------------------------------- #
def _build_knn_graph(X: np.ndarray, k: int, metric: str = "euclidean"):
    """Build the *unweighted* kNN graph exactly like ``build_knn_graph``.

    ``RANN::nn2(k = k)`` returns ``k`` neighbours **including the point itself**
    (distance 0 in column 0).  ``igraph::simplify(remove.loops = TRUE)`` then
    removes the self-loop, leaving ``k - 1`` neighbours per node.  Edge weights
    are all ``1`` (``E(graph.knn)$weight <- 1``).
    """
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors

    n = X.shape[0]
    if k < 1:
        raise ValueError("k must be >= 1")
    k_eff = min(int(k), n)  # RANN::nn2 clamps k to n

    nn = NearestNeighbors(n_neighbors=k_eff, metric=metric).fit(X)
    _dist, idx = nn.kneighbors(X)

    # Drop the self column (RANN includes self as 1st neighbour; simplify()
    # removes the resulting self-loop).  Leaves k_eff - 1 real neighbours.
    idx = idx[:, 1:]
    if idx.shape[1] > 0:
        src = np.repeat(np.arange(n), idx.shape[1])
        dst = idx.reshape(-1)
        edges = list(zip(src.tolist(), dst.tolist()))
    else:  # k_eff == 1 -> no edges, same as R after loop removal
        edges = []

    g = ig.Graph(n=n, edges=edges, directed=False)
    g.simplify(multiple=True, loops=True)
    g.es["weight"] = 1.0  # R: unweighted plain-kNN graph
    return g


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class SuperCellResult:
    """Return container for :func:`supercell_partition` / :func:`scimplify`."""

    membership: np.ndarray                     # (n_cells,) int — metacell id per cell
    n_metacells: int                           # number of distinct metacells
    dendrogram: object                         # igraph.clustering.VertexDendrogram
    gamma: Optional[float] = None
    k_knn: Optional[int] = None
    supercell_size: Optional[np.ndarray] = None
    genes_use: Optional[list] = None
    pca_coordinates: Optional[np.ndarray] = None
    rotation: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# PCA helpers (mirror prcomp(center=FALSE, scale.=FALSE) / irlba)
# --------------------------------------------------------------------------- #
def _pca_no_center(Xc: np.ndarray, n_components: int, fast: bool, seed: int = 0):
    """Return (coords, rotation) mirroring R ``prcomp``/``irlba`` semantics.

    ``Xc`` is ``cells × genes`` (already scaled if ``do.scale``).  R uses
    ``prcomp(center = FALSE, scale. = FALSE)`` so this is a plain truncated SVD:
    ``coords = U @ diag(S)`` and ``rotation = V``.
    """
    n, p = Xc.shape
    n_components = int(min(max(n_components, 1), min(n, p) - 1 if min(n, p) > 1 else 1))
    if fast and min(n, p) > n_components + 1:
        try:
            from scipy.sparse.linalg import svds

            # irlba(X, nv = max(n_pc, 25)): use >= n_pc singular vectors
            kk = min(max(n_components, 25), min(n, p) - 1)
            u, s, vt = svds(Xc, k=kk)
            order = np.argsort(s)[::-1]
            u, s, vt = u[:, order], s[order], vt[order]
            coords = u * s
            rotation = vt.T
            return coords[:, :n_components], rotation[:, :n_components]
        except Exception:  # noqa: BLE001 — fall back to exact SVD
            pass
    u, s, vt = np.linalg.svd(np.asarray(Xc, dtype=float), full_matrices=False)
    coords = u * s
    rotation = vt.T
    return coords[:, :n_components], rotation[:, :n_components]


def _standardize_genes(Xc: np.ndarray) -> np.ndarray:
    """Per-gene z-score (``stats::scale``: mean-centre, sample SD, ddof=1)."""
    mu = Xc.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(np.isfinite(sd) & (sd != 0), sd, 1.0)
    out = (Xc - mu) / sd
    return out


def _cut(dendro, k: int, X_n: int):
    k = max(1, min(int(k), X_n))
    clustering = dendro.as_clustering(n=k)
    membership = np.asarray(clustering.membership, dtype=np.int64)
    return membership


# --------------------------------------------------------------------------- #
# Embedding-level core (used by omicverse MetaCell backend)
# --------------------------------------------------------------------------- #
def supercell_partition(
    X: np.ndarray,
    n_metacells: Optional[int] = None,
    gamma: Optional[float] = None,
    k_knn: int = 5,
    metric: str = "euclidean",
    walktrap_steps: int = 4,
    seed: int = 0,
) -> SuperCellResult:
    """Partition cells into SuperCell metacells from an embedding.

    Parameters
    ----------
    X
        Cell × feature embedding (e.g. PCA coordinates), shape ``(n_cells, d)``.
    n_metacells
        Target number of metacells.  Either this or ``gamma`` must be set.
    gamma
        Graining factor (``n_cells / n_metacells``); used when ``n_metacells``
        is ``None``.
    k_knn
        Neighbours requested from ``nn2`` (R default 5 → 4 real neighbours after
        self-loop removal).
    metric
        ``'euclidean'`` (R/SuperCell v1.0 default) or ``'cosine'``.
    walktrap_steps
        Random-walk length for walktrap (R default: 4).
    seed
        Random seed (walktrap is deterministic; kept for API compatibility).
    """
    X = np.asarray(X, dtype=float)
    n_cells = X.shape[0]
    if n_metacells is None and gamma is None:
        raise ValueError("Must specify n_metacells or gamma.")

    if n_metacells is None:
        n_metacells = int(round(n_cells / float(gamma)))
    n_metacells = max(1, min(int(n_metacells), n_cells))

    g = _build_knn_graph(X, k_knn, metric=metric)
    dendro = g.community_walktrap(weights=None, steps=int(walktrap_steps))
    membership = _cut(dendro, n_metacells, n_cells)

    sizes = np.bincount(membership)
    n_meta = int(membership.max()) + 1 if membership.size else 0
    return SuperCellResult(
        membership=membership,
        n_metacells=n_meta,
        dendrogram=dendro,
        gamma=gamma,
        k_knn=int(k_knn),
        supercell_size=sizes,
    )


# --------------------------------------------------------------------------- #
# Full gene-matrix pipeline (faithful SCimplify v1.0)
# --------------------------------------------------------------------------- #
def scimplify(
    X: np.ndarray,
    genes_use: Optional[list] = None,
    genes_exclude: Optional[list] = None,
    cell_annotation: Optional[np.ndarray] = None,
    cell_split_condition: Optional[np.ndarray] = None,
    n_var_genes: int = 1000,
    gamma: float = 10,
    k_knn: int = 5,
    do_scale: bool = True,
    n_pc: int = 10,
    fast_pca: bool = True,
    metric: str = "euclidean",
    walktrap_steps: int = 4,
    seed: int = 12345,
    clustering: str = "walktrap",
) -> SuperCellResult:
    """Faithful port of R ``SCimplify(X, ...)`` at SuperCell v1.0.

    ``X`` is a **genes × cells** matrix (rows = genes, columns = cells), matching
    the R API (log-normalised expression).  Returns a :class:`SuperCellResult`
    whose ``membership`` maps each cell to a metacell.
    """
    import igraph as ig

    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D genes x cells matrix")
    n_genes, n_cells = X.shape

    # --- gene filtering -----------------------------------------------------
    if genes_exclude is None:
        genes_exclude = []
    all_genes = list(range(n_genes))

    if genes_use is None:
        n_var = int(min(n_var_genes, n_genes))
        if n_cells > 50000:
            rng = np.random.default_rng(seed)
            idx = rng.choice(n_cells, size=50000, replace=False)
            gene_var = X[:, idx].var(axis=1, ddof=1)
        else:
            gene_var = X.var(axis=1, ddof=1)
        order = np.argsort(gene_var)[::-1]
        genes_use = list(order[:n_var])
    genes_use = [g for g in genes_use if g not in set(genes_exclude)]

    Xg = X[np.asarray(genes_use, dtype=int), :]          # genes_use x cells
    Xc = Xg.T.copy()                                     # cells x genes_use
    if do_scale:
        Xc = _standardize_genes(Xc)
    Xc[~np.isfinite(Xc)] = 0.0

    # --- PCA (prcomp / irlba) ----------------------------------------------
    coords, rotation = _pca_no_center(Xc, n_pc, fast=fast_pca, seed=seed)

    # --- kNN graph + clustering --------------------------------------------
    g = _build_knn_graph(coords, k_knn, metric=metric)
    if clustering == "walktrap":
        dendro = g.community_walktrap(weights=None, steps=int(walktrap_steps))
        membership = _cut(dendro, int(round(n_cells / float(gamma))), n_cells)
    elif clustering == "louvain":
        part = g.community_multilevel()
        membership = np.asarray(part.membership, dtype=np.int64)
        dendro = None
    else:
        raise ValueError("clustering must be 'walktrap' or 'louvain'")

    # --- optional split of metacells by annotation / condition -------------
    if cell_annotation is not None or cell_split_condition is not None:
        ann = np.asarray(cell_annotation) if cell_annotation is not None else np.zeros(n_cells)
        split = np.asarray(cell_split_condition) if cell_split_condition is not None else np.zeros(n_cells)
        key = np.array([f"{a}|{s}" for a, s in zip(ann, split)])
        combined = np.array([f"{m}|{k}" for m, k in zip(membership, key)])
        uniq = {v: i for i, v in enumerate(sorted(set(combined.tolist())))}
        membership = np.array([uniq[v] for v in combined.tolist()], dtype=np.int64)

    sizes = np.bincount(membership)
    n_meta = int(membership.max()) + 1 if membership.size else 0
    return SuperCellResult(
        membership=membership,
        n_metacells=n_meta,
        dendrogram=dendro,
        gamma=gamma,
        k_knn=int(k_knn),
        supercell_size=sizes,
        genes_use=genes_use,
        pca_coordinates=coords,
        rotation=rotation,
        extra={"n_pc": int(coords.shape[1]), "do_scale": do_scale},
    )


# --------------------------------------------------------------------------- #
# OO wrapper used by omicverse.single.MetaCell
# --------------------------------------------------------------------------- #
class SuperCell:
    """kNN + walktrap metacell builder on a supplied embedding.

    Thin stateful wrapper around :func:`supercell_partition` that caches the
    walktrap dendrogram so it can be re-cut at other graining levels without
    rebuilding the graph (used by ``MetaCell.fit_multi_gamma``).
    """

    def __init__(
        self,
        X: np.ndarray,
        n_metacells: Optional[int] = None,
        gamma: Optional[float] = None,
        k_knn: int = 5,
        metric: str = "euclidean",
        walktrap_steps: int = 4,
        seed: int = 0,
    ):
        self.X = np.asarray(X, dtype=float)
        self.n_metacells = n_metacells
        self.gamma = gamma
        self.k_knn = int(k_knn)
        self.metric = metric
        self.walktrap_steps = int(walktrap_steps)
        self.seed = seed
        self._dendro = None
        self.membership = None
        self.supercell_size = None

    def fit(self):
        """Build kNN graph and run walktrap (mirrors SCimplify clustering core)."""
        res = supercell_partition(
            self.X,
            n_metacells=self.n_metacells,
            gamma=self.gamma,
            k_knn=self.k_knn,
            metric=self.metric,
            walktrap_steps=self.walktrap_steps,
            seed=self.seed,
        )
        self._dendro = res.dendrogram
        self.membership = res.membership
        self.n_metacells = res.n_metacells
        self.supercell_size = res.supercell_size
        return self

    def refit(self, n_metacells: int):
        """Re-cut the cached dendrogram at a different graining (no rebuild)."""
        if self._dendro is None:
            raise RuntimeError("Call .fit() before .refit().")
        self.membership = _cut(self._dendro, n_metacells, self.X.shape[0])
        self.n_metacells = int(self.membership.max()) + 1
        self.supercell_size = np.bincount(self.membership)
        return self

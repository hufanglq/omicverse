"""Drop-in replacements for the PyEMMA APIs used by STT's plotting modules.

PyEMMA is unmaintained; its officially designated successor is deeptime
(https://github.com/deeptime-ml/deeptime).  PyEMMA's own current source already
delegates these two entry points to deeptime:

* ``pyemma/msm/models/msm.py`` -> ``pi`` property calls
  ``deeptime.markov.tools.analysis.stationary_distribution(self.P, tol=self.tol)``
* ``pyemma/msm/api.py::tpt`` -> builds a ``deeptime.markov.msm.MarkovStateModel``
  from ``msmobj.transition_matrix`` / ``msmobj.stationary_distribution`` and
  calls ``.reactive_flux(source_states=A, target_states=B)``

The helpers below reproduce exactly those call paths, so the numbers produced
here are the numbers PyEMMA produces today.

``ensure_ndarray`` / ``_fruchterman_reingold`` have no deeptime counterpart and
are kept verbatim from PyEMMA (``pyemma/util/types.py`` and
``pyemma/plots/_ext/fruchterman_reingold.py``; the latter is derived from
NetworkX and BSD-licensed).
"""

import numpy as np
import scipy.sparse as scisp
from types import SimpleNamespace

from deeptime.markov.msm import MarkovStateModel
from deeptime.markov.tools.analysis import stationary_distribution


# ---------------------------------------------------------------- markov model
class _MarkovModel(MarkovStateModel):
    """deeptime MarkovStateModel plus PyEMMA's ``.pi`` alias."""

    @property
    def pi(self):
        """Stationary distribution (PyEMMA name)."""
        return self.stationary_distribution

    @pi.setter
    def pi(self, value):
        # keep PyEMMA semantics: assigning pi re-normalises and updates the model
        self.update_stationary_distribution(value)


def markov_model(P, dt_model="1 step", tol=1e-8):
    """Equivalent of ``pyemma.msm.markov_model(P)``.

    ``dt_model`` is accepted for signature compatibility only; STT never uses it
    (PyEMMA's ReactiveFlux scales fluxes by ``TimeUnit(dt_model).dt``, which is
    1.0 for the default ``"1 step"``).
    """
    return _MarkovModel(
        P,
        stationary_distribution=stationary_distribution(P, tol=tol),
        transition_matrix_tolerance=tol,
    )


def tpt(msmobj, A, B):
    """Equivalent of ``pyemma.msm.tpt(msmobj, A, B)``.

    Returns a plain :class:`deeptime.markov.tools.flux.ReactiveFlux` (not wrapped
    in PyEMMA's ``ReactiveFlux`` subclass), which already exposes
    ``major_flux`` / ``total_flux`` / ``gross_flux`` / ``net_flux`` / ``committor``.
    """
    model = MarkovStateModel(
        msmobj.transition_matrix,
        stationary_distribution=msmobj.stationary_distribution,
    )
    return model.reactive_flux(source_states=A, target_states=B)


msm = SimpleNamespace(markov_model=markov_model, tpt=tpt)


# ------------------------------------------------- pyemma.util.types (verbatim)
def assert_array(A, shape=None, uniform=None, ndim=None, size=None, dtype=None, kind=None):
    r""" Asserts whether the given array or sparse matrix has the given properties

    Parameters
    ----------
    A : ndarray, scipy.sparse matrix or array-like
        the array under investigation

    shape : shape, optional, default=None
        asserts if the array has the requested shape.

    uniform : bool, optional, default=None
        asserts whether the array dimensions are uniform (True) or not (False)

    size : int, optional, default=None
        asserts if the arrays has the requested number of elements

    ndim : int, optional, default=None
        asserts if the array has the requested dimension

    dtype : type, optional, default=None
        asserts if the array data has the requested data type.

    kind : string, optional, default=None
        Checks if the array data is of the specified kind. Options include 'i'
        for integer types, 'f' for float types. An additional option is
        'numeric' for either integer or float.

    Raises
    ------
    AssertionError
        If assertions has failed

    """
    try:
        if shape is not None:
            if not np.array_equal(np.shape(A), shape):
                raise AssertionError('Expected shape '+str(shape)+' but given array has shape '+str(np.shape(A)))
        if uniform is not None:
            shapearr = np.array(np.shape(A))
            is_uniform = np.count_nonzero(shapearr-shapearr[0]) == 0
            if uniform and not is_uniform:
                raise AssertionError('Given array is not uniform \n'+str(shapearr))
            elif not uniform and is_uniform:
                raise AssertionError('Given array is not nonuniform: \n'+str(shapearr))
        if size is not None:
            if not np.size(A) == size:
                raise AssertionError('Expected size '+str(size)+' but given array has size '+str(np.size(A)))
        if ndim is not None:
            if not ndim == np.ndim(A):
                raise AssertionError('Expected shape '+str(ndim)+' but given array has shape '+str(np.ndim(A)))
        if dtype is not None:
            if not isinstance(A, (np.ndarray)) and not scisp.issparse(A):
                A = np.array(A)
            if not np.dtype(dtype) == A.dtype:
                raise AssertionError('Expected data type '+str(dtype)+' but given array has data type '+str(A.dtype))
        if kind is not None:
            if not isinstance(A, (np.ndarray)) and not scisp.issparse(A):
                A = np.array(A)
            if kind == 'numeric':
                if not (A.dtype.kind == 'i' or A.dtype.kind == 'f'):
                    raise AssertionError('Expected numerical data, but given array has data kind '+str(A.dtype.kind))
            elif not A.dtype.kind == kind:
                raise AssertionError('Expected data kind '+str(kind)
                                     +' but given array has data kind '+str(A.dtype.kind))
    except Exception as ex:
        if isinstance(ex, AssertionError):
            raise ex
        else:  # other exception raised in the test code above
            print('Found exception: ', ex)
            raise AssertionError('Given argument is not an array of the expected shape or type:\n'+
                                 'arg = '+str(A)+'\ntype = '+str(type(A)))


def ensure_ndarray(A, shape=None, uniform=None, ndim=None, size=None, dtype=None, kind=None):
    r""" Ensures A is an ndarray and does an assert_array with the given parameters

    Returns
    -------
    A : ndarray
        If A is already an ndarray, it is just returned. Otherwise this is an
        independent copy as an ndarray

    """
    if not isinstance(A, np.ndarray):
        try:
            A = np.array(A)
        except Exception:
            # intentionally not a bare except: KeyboardInterrupt/SystemExit
            # must not be swallowed (slight, documented divergence from PyEMMA)
            raise AssertionError('Given argument cannot be converted to an ndarray:\n'+str(A))
    assert_array(A, shape=shape, uniform=uniform, ndim=ndim, size=size, dtype=dtype, kind=kind)
    return A


_types = SimpleNamespace(ensure_ndarray=ensure_ndarray, assert_array=assert_array)


# ---------------------------- pyemma.plots._ext.fruchterman_reingold (verbatim)
#    Copyright (C) 2004-2015 by
#    Aric Hagberg, Dan Schult, Pieter Swart
#    All rights reserved.
#    BSD license.
#
# taken from networkx.drawing.layout and added hold_dim
def _fruchterman_reingold(A, dim=2, k=None, pos=None, fixed=None,
                          iterations=50, hold_dim=None):
    # Position nodes in adjacency matrix A using Fruchterman-Reingold
    try:
        nnodes, _ = A.shape
    except AttributeError:
        raise RuntimeError(
            "fruchterman_reingold() takes an adjacency matrix as input")

    A = np.asarray(A)  # make sure we have an array instead of a matrix

    if pos is None:
        # random initial positions
        pos = np.asarray(np.random.random((nnodes, dim)), dtype=A.dtype)
    else:
        # make sure positions are of same type as matrix
        pos = pos.astype(A.dtype)

    # optimal distance between nodes
    if k is None:
        k = np.sqrt(1.0 / nnodes)
    t = 0.1
    dt = t / float(iterations + 1)
    delta = np.zeros((pos.shape[0], pos.shape[0], pos.shape[1]), dtype=A.dtype)
    for _ in range(iterations):
        # matrix of difference between points
        for i in range(pos.shape[1]):
            delta[:, :, i] = pos[:, i, None] - pos[:, i]
        # distance between points
        distance = np.sqrt((delta**2).sum(axis=-1))
        # enforce minimum distance of 0.01
        distance = np.where(distance < 0.01, 0.01, distance)
        # displacement "force"
        displacement = np.transpose(np.transpose(delta) *
                                    (k * k / distance**2 - A * distance / k))\
            .sum(axis=1)
        # update positions
        length = np.sqrt((displacement**2).sum(axis=1))
        length = np.where(length < 0.01, 0.1, length)
        delta_pos = np.transpose(np.transpose(displacement) * t / length)
        if fixed is not None:
            # don't change positions of fixed nodes
            delta_pos[fixed] = 0.0
        # only update y component
        if hold_dim == 0:
            pos[:, 1] += delta_pos[:, 1]
        # only update x component
        elif hold_dim == 1:
            pos[:, 0] += delta_pos[:, 0]
        else:
            pos += delta_pos
        # cool temperature
        t -= dt
        pos = _rescale_layout(pos)
    return pos


def _rescale_layout(pos, scale=1):
    # rescale to (0,pscale) in all axes
    lim = 0  # max coordinate for all axes
    for i in range(pos.shape[1]):
        pos[:, i] -= pos[:, i].min()
        lim = max(pos[:, i].max(), lim)
    # rescale to (0,scale) in all directions, preserves aspect
    for i in range(pos.shape[1]):
        pos[:, i] *= scale / lim
    return pos

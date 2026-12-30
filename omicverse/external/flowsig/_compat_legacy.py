"""FlowSig 0.4-era flat keyword compatibility layer.

FlowSig 0.5 moved ``gem_expr_key`` / ``scale_gem_expr`` / ``flowsig_network_key`` /
``flowsig_expr_key`` from keyword arguments into :class:`FlowSigConfig`.  omicverse's
public API (``omicverse/space/_communication.py::run_flowsig``) and the shipped
tutorials still call the flat keyword form, so the upgrade to 0.5.5 would otherwise
break them with ``TypeError: unexpected keyword argument``.

This module keeps the upstream implementations untouched and only folds the legacy
keywords into a ``FlowSigConfig`` before delegating.

Vendored compatibility file - re-applied by ``tools/sync_vendored.py``.
"""

from __future__ import annotations

from . import preprocessing as pp
from . import tools as tl
from .preprocessing import _flow_expressions, _flow_preprocessing
from .preprocessing._flow_expressions import FlowSigConfig
from .tools import _network

#: legacy keyword -> FlowSigConfig field
_CONFIG_FIELDS = {
    "gem_expr_key": "gem_expr_key",
    "scale_gem_expr": "scale_gem_expr",
    "flowsig_network_key": "flowsig_network_key",
    "flowsig_key": "flowsig_network_key",
    "flowsig_expr_key": "flowsig_expr_key",
    "flow_expr_key": "flowsig_expr_key",
}

#: legacy keyword -> current upstream keyword
_KEYWORD_ALIASES = {
    "n_neighbours": "n_neighs",
}

_orig_construct_flows_from_commot = _flow_expressions.construct_flows_from_commot
_orig_determine_informative_variables = _flow_preprocessing.determine_informative_variables
_orig_determine_spatially_flowing_vars = _flow_preprocessing.determine_spatially_flowing_vars
_orig_learn_intercellular_flows = _network.learn_intercellular_flows

#: squidpy asserts both are positive integers; FlowSig passes ``None`` through.
#: These are squidpy's own defaults for ``spatial_neighbors``.
_SQUIDPY_NEIGHBOUR_DEFAULTS = {"n_neighs": 6, "n_rings": 1}


def _new_config(fields):
    """Build a ``FlowSigConfig`` whether or not it takes keyword arguments."""
    try:
        return FlowSigConfig(**fields)
    except TypeError:
        cfg = FlowSigConfig()
        for key, value in fields.items():
            setattr(cfg, key, value)
        return cfg


def _split(config, keywords):
    """Return ``(FlowSigConfig, remaining_keywords)`` for a legacy call."""
    fields = {}
    for name in ("gem_expr_key", "scale_gem_expr", "flowsig_network_key", "flowsig_expr_key"):
        value = getattr(config, name, None) if config is not None else None
        if value is not None:
            fields[name] = value

    rest = {}
    for key, value in keywords.items():
        field = _CONFIG_FIELDS.get(key)
        if field is None:
            rest[_KEYWORD_ALIASES.get(key, key)] = value
        else:
            fields[field] = value

    return _new_config(fields), rest


def _reject(name, rest):
    if rest:
        raise TypeError(
            "%s() got an unexpected keyword argument %r" % (name, next(iter(rest)))
        )


def construct_flows_from_commot(adata, commot_output_key, config=None, **legacy):
    cfg, rest = _split(config, legacy)
    _reject("construct_flows_from_commot", rest)
    return _orig_construct_flows_from_commot(adata, commot_output_key, config=cfg)


def determine_informative_variables(adata, **keywords):
    cfg, rest = _split(keywords.pop("config", None), keywords)
    return _orig_determine_informative_variables(adata, config=cfg, **rest)


def determine_spatially_flowing_vars(adata, **keywords):
    cfg, rest = _split(keywords.pop("config", None), keywords)
    for name, default in _SQUIDPY_NEIGHBOUR_DEFAULTS.items():
        if rest.get(name) is None:
            rest[name] = default
    return _orig_determine_spatially_flowing_vars(adata, config=cfg, **rest)


def learn_intercellular_flows(adata, *args, config=None, **legacy):
    cfg, rest = _split(config, legacy)
    return _orig_learn_intercellular_flows(adata, *args, config=cfg, **rest)


def _install(module, name, wrapper):
    if hasattr(module, name):
        setattr(module, name, wrapper)


for _module in (_flow_expressions, pp):
    _install(_module, "construct_flows_from_commot", construct_flows_from_commot)
for _module in (_flow_preprocessing, pp):
    _install(_module, "determine_informative_variables", determine_informative_variables)
    _install(_module, "determine_spatially_flowing_vars", determine_spatially_flowing_vars)
for _module in (_network, tl):
    _install(_module, "learn_intercellular_flows", learn_intercellular_flows)
del _module

__all__ = [
    "construct_flows_from_commot",
    "determine_informative_variables",
    "determine_spatially_flowing_vars",
    "learn_intercellular_flows",
]

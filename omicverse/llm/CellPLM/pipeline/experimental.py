"""Gene identifier conversion with an on-disk cache and a stable backend.

Why this module looks like this
-------------------------------
The original implementation called ``mygene.info`` on every invocation:

    mg = mygene.MyGeneInfo()
    mg.querymany(gene_list, scopes='symbol', ...)

Two problems in practice:

1. ``mygene.info`` is intermittently unreachable.  Measured from HaiLab with 8
   consecutive probes: 7x HTTP 200, 1x hard failure -> ``SSL:
   UNEXPECTED_EOF_WHILE_READING``.  Because ``common_preprocess`` converts gene
   ids on *every* call, ``get_embeddings`` / ``integrate`` / ``fine_tune`` would
   randomly die with that SSL error.
2. The mirror ``mygene.cn`` now answers 403, so it is not a usable fallback.

``rest.ensembl.org`` measured 13/13 successful, supports a batched POST of up to
1000 symbols per request, and on 524 genes where both services return a mapping
the Ensembl Gene ID agreed with mygene 524/524 (100%).  It also resolved more
genes (549/600 vs 534/600).

So the order is: on-disk cache -> Ensembl REST (batched, retried) -> mygene
(legacy fallback, retried).  Results are cached so repeated calls need no
network at all.  Unmapped genes keep the historical ``"0"`` sentinel.
"""

import json
import os
import time

import requests

__all__ = ["symbol_to_ensembl", "ensembl_to_symbol"]

_CACHE_ENV = "OMICVERSE_GENE_ID_CACHE"
# Cache lives on the large data volume rather than in $HOME, which is small on
# this host.  Override with OMICVERSE_GENE_ID_CACHE; if the primary location is
# not writable we silently fall back to the per-user XDG cache directory.
_PRIMARY_CACHE = "/mnt/md0/data_like001/.cache/omicverse/gene_id_cache.json"
_FALLBACK_CACHE = os.path.join(
    os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
    "omicverse", "gene_id_cache.json",
)
_ENSEMBL_SYMBOL_URL = "https://rest.ensembl.org/lookup/symbol/homo_sapiens"
_ENSEMBL_ID_URL = "https://rest.ensembl.org/lookup/id"
_BATCH = 500
_TIMEOUT = 60
_RETRIES = 3


def _writable(path):
    d = os.path.dirname(path)
    try:
        os.makedirs(d, exist_ok=True)
        probe = os.path.join(d, ".w")
        with open(probe, "w"):
            pass
        os.remove(probe)
        return True
    except Exception:
        return False


def _cache_path():
    override = os.environ.get(_CACHE_ENV)
    if override:
        return override
    return _PRIMARY_CACHE if _writable(_PRIMARY_CACHE) else _FALLBACK_CACHE


def _load_cache():
    p = _cache_path()
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _save_cache(cache):
    p = _cache_path()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
        os.replace(tmp, p)
    except Exception:
        # A cache write failure must never break the analysis.
        pass


def _post(url, payload, retries=_RETRIES):
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(
                url,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                json=payload,
                timeout=_TIMEOUT,
            )
            if r.status_code == 200:
                return r.json()
            last = RuntimeError("HTTP %s from %s" % (r.status_code, url))
        except Exception as exc:          # network / SSL / JSON problems
            last = exc
        if attempt + 1 < retries:
            time.sleep(1.5 * (attempt + 1))
    raise last if last is not None else RuntimeError("request to %s failed" % url)


def _ensembl_symbol_to_id(symbols):
    out = {}
    for i in range(0, len(symbols), _BATCH):
        chunk = symbols[i:i + _BATCH]
        try:
            data = _post(_ENSEMBL_SYMBOL_URL, {"symbols": chunk})
        except Exception:
            continue
        for sym in chunk:
            rec = data.get(sym)
            if isinstance(rec, dict) and rec.get("id"):
                out[sym] = rec["id"]
    return out


def _ensembl_id_to_symbol(ids):
    out = {}
    wanted = [i for i in ids if i]
    for i in range(0, len(wanted), _BATCH):
        chunk = wanted[i:i + _BATCH]
        try:
            data = _post(_ENSEMBL_ID_URL, {"ids": chunk})
        except Exception:
            continue
        for gid in chunk:
            rec = data.get(gid)
            if isinstance(rec, dict) and rec.get("display_name"):
                out[gid] = rec["display_name"]
    return out


def _mygene_symbol_to_id(symbols):
    """Legacy fallback.  Only used for genes Ensembl could not resolve."""
    out = {}
    try:
        import mygene
    except Exception:
        return out
    mg = mygene.MyGeneInfo()
    for i in range(0, len(symbols), _BATCH):
        chunk = symbols[i:i + _BATCH]
        for attempt in range(_RETRIES):
            try:
                df = mg.querymany(
                    chunk, scopes="symbol", fields="ensembl.gene",
                    as_dataframe=True, species="human",
                )
                df = df.reset_index().drop_duplicates(subset="query")
                for _, row in df.iterrows():
                    val = row.get("ensembl.gene")
                    if isinstance(val, str) and val:
                        out[row["query"]] = val.split(".")[0]
                break
            except Exception:
                if attempt + 1 < _RETRIES:
                    time.sleep(1.5 * (attempt + 1))
    return out


def symbol_to_ensembl(gene_list):
    """Map human gene symbols to Ensembl Gene IDs, ``"0"`` when unresolved."""
    genes = list(gene_list)
    cache = _load_cache()
    resolved = {}
    missing = []
    for sym in genes:
        if not sym:
            continue
        key = "symbol2ensembl::" + str(sym)
        if key in cache:                 # cached hits *and* cached misses
            resolved[sym] = cache[key]
        elif sym not in missing:
            missing.append(sym)

    if missing:
        found = _ensembl_symbol_to_id(missing)
        still = [s for s in missing if s not in found]
        if still:
            found.update(_mygene_symbol_to_id(still))
        for sym in missing:
            gid = found.get(sym) or "0"
            resolved[sym] = gid
            cache["symbol2ensembl::" + str(sym)] = gid   # remember misses too
        _save_cache(cache)

    return [resolved.get(sym, "0") if sym else "0" for sym in genes]


def ensembl_to_symbol(gene_list):
    """Map Ensembl Gene IDs to human gene symbols, ``"0"`` when unresolved."""
    ids = list(gene_list)
    cache = _load_cache()
    resolved = {}
    missing = []
    for gid in ids:
        if not gid:
            continue
        key = "ensembl2symbol::" + str(gid)
        if key in cache:
            resolved[gid] = cache[key]
        elif gid not in missing:
            missing.append(gid)

    if missing:
        found = _ensembl_id_to_symbol(missing)
        for gid in missing:
            sym = found.get(gid) or "0"
            resolved[gid] = sym
            cache["ensembl2symbol::" + str(gid)] = sym
        _save_cache(cache)

    return [resolved.get(gid, "0") if gid else "0" for gid in ids]

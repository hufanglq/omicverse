from ._base_algorithm import BaseAlgorithm  # vendored
for _m, _n in [('_bbknn','KNN_BBKNN'),('_celltypist','CELLTYPIST'),('_harmony','KNN_HARMONY'),('_onclass','ONCLASS'),('_rf','Random_Forest'),('_scanorama','KNN_SCANORAMA'),('_scanvi','SCANVI_POPV'),('_scvi','KNN_SCVI'),('_svm','Support_Vector'),('_xgboost','XGboost')]:
    try:
        globals()[_n] = getattr(__import__(__name__ + '.' + _m, fromlist=[_n]), _n)
    except Exception:  # vendored: optional backend (celltypist->rapids/cudf etc.) not usable
        globals()[_n] = None
__all__ = ['BaseAlgorithm','CELLTYPIST','KNN_BBKNN','KNN_HARMONY','KNN_SCANORAMA','KNN_SCVI','ONCLASS','Random_Forest','SCANVI_POPV','Support_Vector','XGboost']

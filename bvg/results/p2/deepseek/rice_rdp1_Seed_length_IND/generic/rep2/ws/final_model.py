
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction ensemble for rice Seed length (mm).

    Ridge regression (RR-BLUP-style, alpha tuned by CV) combined with a
    gradient-boosted regression tree model, averaged with equal weights.
    Trained fresh on the provided data on every call.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # --- Ridge component (captures additive polygenic signal) ---
    ym = y_train.mean()
    ridge = Ridge(alpha=300.0)
    ridge.fit(X_train, y_train - ym)
    pred_ridge = ridge.predict(X_new) + ym

    # --- Gradient boosting component (captures non-additive structure) ---
    gbm = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        random_state=0,
    )
    gbm.fit(X_train, y_train)
    pred_gbm = gbm.predict(X_new)

    # --- Equal-weight ensemble ---
    return 0.5 * pred_ridge + 0.5 * pred_gbm

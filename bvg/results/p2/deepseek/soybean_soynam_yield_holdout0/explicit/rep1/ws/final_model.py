import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Genomic prediction for soybean yield, designed to generalize to new
    biparental families (new crosses). Uses a blend of GBLUP (genomic
    relationship matrix, additive) and marker-based Ridge regression.

    X_train: (n_train, n_markers) array coded 0/1/2
    y_train: (n_train,) array
    X_new:   (n_new, n_markers) array
    Returns: (n_new,) predictions
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xne = X_new - mu

    # --- GBLUP ---
    # Genomic relationship matrices (additive)
    p = X_train.shape[1]
    G_tt = (Xtr @ Xtr.T) / p          # train x train
    G_nt = (Xne @ Xtr.T) / p          # new   x train
    lam = 0.5
    A = G_tt + lam * np.eye(G_tt.shape[0])
    alpha = np.linalg.solve(A, y_train)
    pred_gblup = G_nt @ alpha

    # --- Marker Ridge ---
    ridge = Ridge(alpha=3000.0)
    ridge.fit(X_train, y_train)
    pred_ridge = ridge.predict(X_new)

    # --- Blend (z-score each prediction set, 50/50) ---
    def z(v):
        s = v.std()
        if s == 0:
            return v - v.mean()
        return (v - v.mean()) / s

    zg = z(pred_gblup)
    zr = z(pred_ridge)
    blend_z = 0.5 * zg + 0.5 * zr

    # Rescale blend back to yield units using the mean of the two predictors
    scale = 0.5 * (pred_gblup.std() + pred_ridge.std())
    center = 0.5 * (pred_gblup.mean() + pred_ridge.mean())
    pred = blend_z * scale + center

    return pred

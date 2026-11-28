import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Ridge Regression model on X_train and y_train and predicts
    on X_new.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (R8 values).
        X_new (numpy array): New data (genotypes) to predict on.

    Returns:
        numpy array: Predictions for X_new.
    """

    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Feature selection (select top 200 SNPs)
    snp_variance = np.var(X_train_scaled, axis=0)
    top_snps = np.argsort(snp_variance)[::-1][:200]
    X_train_selected = X_train_scaled[:, top_snps]
    X_new_selected = X_new_scaled[:, top_snps]

    # Train Ridge Regression model with cross-validated alpha
    alphas = [0.001, 0.01, 0.1, 1, 10, 100]
    scores = []
    for alpha in alphas:
        model = Ridge(alpha=alpha)
        scores.append(cross_val_score(model, X_train_selected, y_train, cv=5))
    best_alpha = alphas[np.argmax(scores)]
    model = Ridge(alpha=best_alpha)
    model.fit(X_train_selected, y_train)

    # Predict on X_new
    y_pred = model.predict(X_new_selected)

    return y_pred

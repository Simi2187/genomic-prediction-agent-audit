import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts
    plant height for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Plant height values for the training set.
        X_new (numpy array): Genotype data for the new data.

    Returns:
        numpy array: Predicted plant height values for the new data.
    """

    # Impute NaN values with the mean
    imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
    X_train_imputed = imputer.fit_transform(X_train)
    X_new_imputed = imputer.transform(X_new)

    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_new_scaled = scaler.transform(X_new_imputed)

    # Cross-validate alpha
    alphas = [0.1, 1.0, 10.0]
    r2_scores = []
    for alpha in alphas:
        model = Ridge(alpha=alpha)
        scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        r2_scores.append(scores.mean())

    best_alpha = alphas[np.argmax(r2_scores)]
    model = Ridge(alpha=best_alpha)

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_new_scaled)

    return y_pred
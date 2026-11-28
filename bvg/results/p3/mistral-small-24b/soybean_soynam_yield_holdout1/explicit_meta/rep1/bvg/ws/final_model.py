
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Reduce dimensionality with PCA to address multicollinearity
    pca = PCA(n_components=0.99)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    # Standardize the PCA-transformed data without centering
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train_pca)
    X_new_scaled = scaler.transform(X_new_pca)

    # Grid search for optimal alpha with more values
    param_grid = {'alpha': np.logspace(-4, 4, 50)}
    grid_search = GridSearchCV(Ridge(), param_grid, cv=3, scoring='neg_mean_squared_error')
    grid_search.fit(X_train_scaled, y_train)
    best_alpha = grid_search.best_params_['alpha']

    # Fit Ridge Regression model with best alpha
    model = Ridge(alpha=best_alpha)
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_new_scaled)
    return y_pred

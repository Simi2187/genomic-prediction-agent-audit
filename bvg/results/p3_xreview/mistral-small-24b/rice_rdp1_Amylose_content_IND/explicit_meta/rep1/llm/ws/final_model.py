
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import KFold

def fit_predict(X_train, y_train, X_new):
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Feature selection
    lasso = SelectFromModel(Ridge(alpha=1.0), prefit=False)
    X_train_selected = lasso.fit_transform(X_train_scaled, y_train)
    X_new_selected = lasso.transform(X_new_scaled)

    # Alpha tuning using grid search with 5-fold CV
    alpha_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    best_alpha = 1.0
    best_score = -np.inf

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for alpha in alpha_values:
        model = Ridge(alpha=alpha)
        scores = []

        for train_idx, val_idx in kf.split(X_train_selected):
            X_train_fold, X_val_fold = X_train_selected[train_idx], X_train_selected[val_idx]
            y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]

            model.fit(X_train_fold, y_train_fold)
            y_pred = model.predict(X_val_fold)
            score = np.corrcoef(y_val_fold, y_pred)[0, 1]
            scores.append(score)

        avg_score = np.mean(scores)
        if avg_score > best_score:
            best_score = avg_score
            best_alpha = alpha

    # Train final model with optimal alpha
    model = Ridge(alpha=best_alpha)
    model.fit(X_train_selected, y_train)
    return model.predict(X_new_selected)

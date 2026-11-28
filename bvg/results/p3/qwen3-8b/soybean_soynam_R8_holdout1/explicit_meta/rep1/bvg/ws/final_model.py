import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

def fit_predict(X_train, y_train, X_new):
    # Use group k-fold to ensure families are not split across folds
    gkf = GroupKFold(n_splits=2)
    models = []
    for train_index, test_index in gkf.split(X_train, y_train, groups=X_train[:, 0]):
        X_fold_train, X_fold_test = X_train[train_index], X_train[test_index]
        y_fold_train, y_fold_test = y_train[train_index], y_train[test_index]
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_fold_train, y_fold_train)
        models.append(model)
    # Predict using all models and average predictions
    predictions = np.mean([model.predict(X_new) for model in models], axis=0)
    return predictions

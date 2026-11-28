import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

class GenomicPredictionModel:
    def __init__(self):
        self.model = RidgeCV(alphas=np.logspace(-10, 10, 100))
        self.gkf = GroupKFold(n_splits=5)
        self.scaler = StandardScaler()
    def fit_predict(self, X, y, X_new):
        X_scaled = self.scaler.fit_transform(X)
        self.model = RidgeCV(alphas=np.logspace(-10, 10, 100))
        y_pred = np.zeros(len(y))
        for train_idx, val_idx in self.gkf.split(X_scaled, y):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train = y[train_idx]
            self.model.fit(X_train, y_train)
            y_pred[val_idx] = self.model.predict(X_val)
        return self.model.predict(X_new)

final_model = GenomicPredictionModel()
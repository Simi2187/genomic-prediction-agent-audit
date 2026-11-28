
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import make_scorer, r2_score

class GenomicPredictor:
    def __init__(self):
        self.pipeline = Pipeline([
            ('scaler', StandardScaler(with_mean=False)),
            ('pca', PCA(n_components=0.95)),
            ('ridge', Ridge(alpha=1.0))
        ])

    def fit(self, X, y):
        self.pipeline.fit(X, y)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def get_cv_scores(self, X, y, cv=5):
        return cross_val_score(
            self.pipeline, X, y,
            cv=cv,
            scoring=make_scorer(lambda y_true, y_pred: np.corrcoef(y_true, y_pred)[0, 1])
        )

def fit_predict(X_train, y_train, X_new):
    predictor = GenomicPredictor()
    predictor.fit(X_train, y_train)
    return predictor.predict(X_new)

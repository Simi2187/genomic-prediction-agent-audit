
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.feature_selection import SelectFromModel, RFECV
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Lasso

class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, model, step=1):
        self.model = model
        self.step = step

    def fit(self, X, y):
        self.model.fit(X, y)
        self.selected_features_ = self.model.get_support()
        return self

    def transform(self, X):
        return X[:, self.selected_features_]

def fit_predict(X_train, y_train, X_new):
    # Create pipeline with feature selection and Ridge regression
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selector', RFECV(
            estimator=Lasso(alpha=0.01),
            step=100,
            cv=5,
            scoring='r2'
        )),
        ('ridge', RidgeCV(alphas=np.logspace(-3, 3, 10), cv=5))
    ])

    # Train the model
    pipeline.fit(X_train, y_train.ravel())

    # Make predictions
    predictions = pipeline.predict(X_new)

    return predictions

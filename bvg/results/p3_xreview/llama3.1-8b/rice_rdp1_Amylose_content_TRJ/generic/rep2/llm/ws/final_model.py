
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

def fit_predict(X_train, y_train, X_new):
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('ct', ColumnTransformer([
            ('onehot', OneHotEncoder(), samples.columns),
            ('scaler', StandardScaler(), genotypes_df.columns)
        ])),
        ('model', Ridge(alpha=1))
    ])
    pipeline.fit(X_train, y_train.values)
    return pipeline.predict(X_new)

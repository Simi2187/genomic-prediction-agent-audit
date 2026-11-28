
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_new):
    train_data = pd.DataFrame(X_train.tolist())
    train_data['subpopulation'] = y_train

    new_data = pd.DataFrame(X_new.tolist())

    preprocessor = ColumnTransformer(
        transformers=[
            ('subpop', OneHotEncoder(), ['subpopulation'])
        ],
        remainder='passthrough'
    )
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', Ridge(alpha=1.0))
    ])

    model.fit(train_data, train_data['subpopulation'])
    return model.predict(new_data)

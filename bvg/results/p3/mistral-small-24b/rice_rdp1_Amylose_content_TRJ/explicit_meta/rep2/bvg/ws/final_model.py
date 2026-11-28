
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create a pipeline with feature selection and Ridge regression
    model = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.99),  # Retain 99% of the variance
        SelectFromModel(LassoCV(cv=5)),  # Use LassoCV for feature selection
        Ridge(alpha=0.1)
    )

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_new)

    return predictions

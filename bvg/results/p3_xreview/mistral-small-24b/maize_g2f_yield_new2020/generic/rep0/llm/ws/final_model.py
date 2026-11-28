import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Impute NaN values with the mean of the respective features
    imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
    X_train_imputed = imputer.fit_transform(X_train_scaled)
    X_new_imputed = imputer.transform(X_new_scaled)

    # Initialize and train the Ridge Regression model with alpha=10.0
    model = Ridge(alpha=10.0)
    model.fit(X_train_imputed, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new_imputed)
    return y_pred
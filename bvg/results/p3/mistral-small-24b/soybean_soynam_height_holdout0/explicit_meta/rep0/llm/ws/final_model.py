
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

def fit_predict(X_train, y_train, X_new):
    # Preprocess the genotype data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit SVD on training data only
    svd = TruncatedSVD(n_components=1000)
    X_train_svd = svd.fit_transform(X_train_scaled)
    X_new_svd = svd.transform(X_new_scaled)

    # Use cross-validation to find the optimal alpha value
    model = RidgeCV(alphas=np.logspace(-4, 4, 10), cv=3)  # Reduced number of alphas and CV folds
    model.fit(X_train_svd, y_train)

    # Make predictions
    y_pred = model.predict(X_new_svd)
    return y_pred

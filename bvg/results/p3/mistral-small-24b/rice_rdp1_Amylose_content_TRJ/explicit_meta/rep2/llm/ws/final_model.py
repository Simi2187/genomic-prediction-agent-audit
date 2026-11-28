
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.feature_selection import SelectFromModel

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Apply Lasso for feature selection
    lasso_model = Lasso(alpha=0.01)
    sfm = SelectFromModel(lasso_model)
    sfm.fit(X_train_scaled, y_train.ravel())

    # Get selected features
    selected_features = sfm.get_support()
    X_train_selected = X_train_scaled[:, selected_features]

    # Calculate kinship matrix (identity-by-state)
    K = X_train_selected @ X_train_selected.T
    K /= X_train_selected.shape[1]

    # Add intercept and kinship matrix as fixed effects
    X_fixed = np.hstack([np.ones((X_train_selected.shape[0], 1)), X_train_selected])
    y_train = y_train.ravel()

    # Solve mixed model equations
    V = np.linalg.inv(np.eye(len(y_train)) + K)
    XtVX = X_fixed.T @ V @ X_fixed
    XtVy = X_fixed.T @ V @ y_train
    beta = np.linalg.solve(XtVX, XtVy)

    # Prepare new data
    X_new_scaled = scaler.transform(X_new)
    X_new_selected = X_new_scaled[:, selected_features]
    X_new_fixed = np.hstack([np.ones((X_new_selected.shape[0], 1)), X_new_selected])

    # Make predictions
    predictions = X_new_fixed @ beta

    return predictions

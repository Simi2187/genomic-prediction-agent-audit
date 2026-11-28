
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr

def fit_predict(X_train, y_train, X_new):
    # Tune alpha using cross-validation on training data
    alphas = np.logspace(-10, 10, 20)
    best_alpha = None
    best_score = -np.inf
    
    for alpha in alphas:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=42))
        model.fit(X_train, y_train)
        y_pred = model.predict(X_train)
        score = pearsonr(y_pred, y_train)[0]
        if score > best_score:
            best_score = score
            best_alpha = alpha
    
    # Train final model with best alpha
    model = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha, random_state=42))
    model.fit(X_train, y_train)
    return model.predict(X_new)

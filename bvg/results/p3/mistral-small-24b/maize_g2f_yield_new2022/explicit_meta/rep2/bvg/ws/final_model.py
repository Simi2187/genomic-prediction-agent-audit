
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import make_scorer, r2_score
from scipy.stats import randint, uniform
import warnings

def fit_predict(X_train, y_train, X_new):
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore')

    # Apply PCA to reduce dimensionality with genomic-specific settings
    pca = PCA(n_components=0.95, svd_solver='randomized')  # More efficient for genomic data
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    # Define a genomic-specific standardization function
    def genomic_standardize(X, epsilon=1e-8):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = epsilon
        return (X - mean) / std

    # Standardize the PCA-transformed data
    X_train_pca_std = genomic_standardize(X_train_pca)
    X_new_pca_std = genomic_standardize(X_new_pca)

    # Feature selection using Gradient Boosting with genomic-specific parameters
    selector = SelectFromModel(
        GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
            validation_fraction=0.1,
            n_iter_no_change=5
        ),
        threshold="median"
    )
    selector.fit(X_train_pca_std, y_train)
    X_train_selected = selector.transform(X_train_pca_std)
    X_new_selected = selector.transform(X_new_pca_std)

    # Genomic-specific hyperparameter search
    param_dist = {
        'n_estimators': randint(100, 300),
        'learning_rate': uniform(0.01, 0.2),
        'max_depth': randint(3, 6),
        'min_samples_split': randint(2, 10),
        'min_samples_leaf': randint(1, 5),
        'max_features': ['sqrt', 'log2', None],
        'subsample': uniform(0.6, 0.4),
        'alpha': uniform(0.001, 0.1)
    }

    random_search = RandomizedSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_distributions=param_dist,
        n_iter=50,
        cv=3,
        scoring=make_scorer(r2_score),
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    random_search.fit(X_train_selected, y_train)

    # Use the best model for predictions
    best_model = random_search.best_estimator_
    return best_model.predict(X_new_selected)

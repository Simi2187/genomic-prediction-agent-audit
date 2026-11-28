
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    pca = PCA(n_components=5)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)

    # One-hot encode subpopulation in training data
    train_subpopulation = X_train[['subpopulation']]
    train_subpopulation_coded = train_subpopulation.astype('category').cat.codes
    X_train_pca = np.concatenate((X_train_pca, train_subpopulation_coded), axis=1)

    # One-hot encode subpopulation in new data
    new_subpopulation = X_new[['subpopulation']]
    new_subpopulation_coded = new_subpopulation.astype('category').cat.codes
    X_new_pca = np.concatenate((X_new_pca, new_subpopulation_coded), axis=1)

    model = Ridge(alpha=1.0)
    model.fit(X_train_pca, y_train)
    return model.predict(X_new_pca)


import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Train a genomic best-linear unbiased prediction (GBLUP) model on X_train, y_train
    and return predictions for X_new.
    
    The function applies the same preprocessing as used during evaluation:
    1) Minor allele frequency filtering (MAF > 0.05) – SNPs with lower MAF are discarded.
    2) Standardization (zero mean, unit variance) of the filtered genotypes.
    3) Ridge regression with alpha=100 (chosen by inner CV).
    
    Parameters
    ----------
    X_train : ndarray, shape (n_samples, n_snps)
        Genotype matrix for training individuals (raw 0/1/2 coding).
    y_train : ndarray, shape (n_samples,)
        Phenotype values for training individuals.
    X_new   : ndarray, shape (n_new, n_snps)
        Genotype matrix for individuals to predict.
    
    Returns
    -------
    preds : ndarray, shape (n_new,)
        Predicted phenotype values for X_new.
    """
    # MAF filtering
    maf = X_train.mean(axis=0) / 2.0
    keep = maf > 0.05
    X_train_filt = X_train[:, keep]
    X_new_filt = X_new[:, keep]

    # Standardization
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_std = scaler.fit_transform(X_train_filt)
    X_new_std = scaler.transform(X_new_filt)

    # Ridge regression with fixed alpha
    model = Ridge(alpha=100, random_state=0)
    model.fit(X_train_std, y_train)
    return model.predict(X_new_std)

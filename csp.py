"""
Réduction de dimension écrite à la main (partie V.1.3 du sujet).

  - MyPCA : échauffement, pour valider la méthode (covariance → vecteurs propres → projection)
            en se comparant à sklearn.decomposition.PCA
  - MyCSP : (à venir) la version adaptée à l'EEG, qui utilise les classes

Fonctions numpy autorisées par le sujet : covariance (np.cov) et valeurs / vecteurs propres (np.linalg.eigh).
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MyPCA(BaseEstimator, TransformerMixin):
    """PCA écrite à la main, sur des données 2D (n_exemples, n_features).

    Principe : trouver les n_components directions où les données varient le plus (vecteurs propres
    de la matrice de covariance associés aux plus grandes valeurs propres), puis exprimer chaque exemple
    dans cette nouvelle base : c'est la matrice de projection W du sujet (X_PCA = X · W).
    Non supervisée : n'utilise pas y (contrairement au CSP).
    """

    def __init__(self, n_components=2):
        # Convention sklearn : __init__ ne fait que stocker les paramètres (nécessaire pour clone / get_params).
        self.n_components = n_components

    def fit(self, X, y=None):
        # 1. Centrer : retirer la moyenne de chaque feature (colonne), pour que la covariance mesure
        #    les variations AUTOUR de la moyenne. Mémorisée pour centrer de la même façon dans transform.
        self.mean_ = X.mean(axis=0)                     # (n_features,)
        Xc = X - self.mean_                             # (n_exemples, n_features)

        # 2. Matrice de covariance des features : C[i, j] = comment la feature i et la feature j varient ensemble.
        #    rowvar=False : chaque COLONNE est une variable (par défaut, np.cov prend les lignes).
        C = np.cov(Xc, rowvar=False)                    # (n_features, n_features), symétrique

        # 3. Valeurs et vecteurs propres : C w = λ w.
        #    w = une direction (combinaison des features), λ = variance des données dans cette direction.
        #    eigh (et non eig) : adapté aux matrices symétriques → résultats réels, triés par ordre CROISSANT.
        eigvals, eigvecs = np.linalg.eigh(C)            # (n_features,), (n_features, n_features)
                                                        # eigvecs[:, i] va avec eigvals[i] (vecteurs en COLONNES)

        # 4. Garder les n_components directions de plus grande variance.
        order = np.argsort(eigvals)[::-1]               # indices du plus grand λ au plus petit
        self.explained_variance_ = eigvals[order][:self.n_components]
        self.components_ = eigvecs[:, order[:self.n_components]]   # W : (n_features, n_components)
        return self

    def transform(self, X):
        # 5. Centrer avec la moyenne APPRISE (pas celle de X : sinon on tricherait avec les données de test),
        #    puis projeter : chaque exemple devient ses coordonnées dans la nouvelle base.
        #    (n_exemples, n_features) @ (n_features, n_components) → (n_exemples, n_components)
        return (X - self.mean_) @ self.components_


if __name__ == "__main__":
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))   # données de test corrélées

    mine = MyPCA(n_components=2).fit_transform(X)
    ref = PCA(n_components=2).fit_transform(X)
    # Le signe d'un vecteur propre est arbitraire (w et -w sont tous deux valides) : on compare en valeur absolue
    print("identique à sklearn :", np.allclose(np.abs(mine), np.abs(ref)))

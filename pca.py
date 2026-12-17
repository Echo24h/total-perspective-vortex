"""
PCA écrite à la main (partie V.1.3 du sujet) : échauffement avant le CSP.

  - MyPCA : covariance → vecteurs propres → projection, validée en se comparant à sklearn.decomposition.PCA
            (le CSP, qui utilise les classes, est dans csp.py)

Fonctions numpy autorisées par le sujet : covariance (np.cov) et valeurs / vecteurs propres (np.linalg.eigh).

Lancer : python pca.py   (vérifie que MyPCA donne le même résultat que sklearn)
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MyPCA(BaseEstimator, TransformerMixin):
    """PCA écrite à la main, sur des données 2D (n_exemples, n_features).

    Principe : trouver les directions où les données varient le plus, puis exprimer chaque exemple
    dans cette nouvelle base (X_PCA = X · W). N'utilise pas y (contrairement au CSP).

    Exemple suivi dans les commentaires : 5 essais, 2 canaux (C3, C4), n_components=1
        X = [[1, 2],
             [2, 1],
             [3, 4],
             [4, 3],
             [5, 5]]     → points alignés à peu près en diagonale (C3 et C4 montent ensemble)
    """

    def __init__(self, n_components=2):
        # Convention sklearn : __init__ ne fait que stocker les paramètres (nécessaire pour clone / get_params).
        self.n_components = n_components

    def fit(self, X, y=None):
        # 1. Centrer : retirer à chaque colonne sa moyenne (mémorisée pour transform).
        #    ex. moyenne C3 = (1+2+3+4+5)/5 = 3,  moyenne C4 = (2+1+4+3+5)/5 = 3
        #
        #              X          −  mean_   =    Xc (écarts)
        #            C3  C4         C3  C4        C3  C4
        #    essai 0  1   2          3   3        -2  -1
        #    essai 1  2   1          3   3        -1  -2
        #    essai 2  3   4          3   3         0   1
        #    essai 3  4   3          3   3         1   0
        #    essai 4  5   5          3   3         2   2
        self.mean_ = X.mean(axis=0)                     # (n_features,)
        Xc = X - self.mean_                             # (n_exemples, n_features)

        # 2. Matrice de covariance C : résume la forme du nuage de points.
        #      C = [[ var(C3)     cov(C3,C4) ],      var  = moyenne des écarts²
        #           [ cov(C3,C4)  var(C4)    ]]      cov  = moyenne de (écart C3 × écart C4)
        #                                                   > 0 : C3 et C4 montent ensemble
        #    ex.
        #             écart C3   écart C4   écart C3²   écart C4²   écart C3 × écart C4
        #    essai 0     -2         -1          4           1               2
        #    essai 1     -1         -2          1           4               2
        #    essai 2      0          1          0           1               0
        #    essai 3      1          0          1           0               0
        #    essai 4      2          2          4           4               4
        #                                    ─────       ─────           ─────
        #    somme                              10          10               8
        #    ÷ 4 (n-1)                         2.5         2.5             2.0
        #                                    var(C3)     var(C4)        cov(C3,C4)
        #
        #    → C = [[2.5, 2.0],
        #           [2.0, 2.5]]
        #    (np.cov divise par n-1 = 4 au lieu de n = 5 : correction statistique, sans effet sur les directions)
        C = np.cov(Xc, rowvar=False)                    # rowvar=False : chaque COLONNE est une variable

        # 3. Vecteurs propres : multiplier une flèche w par C donne une nouvelle flèche C·w.
        #    En général, elle part dans une autre direction (ex. C·[1, 0] = [2.5, 2.0] : elle a tourné).
        #    Un vecteur propre est une flèche qui GARDE sa direction : C·w est juste w plus long ou plus court.
        #    → C w = λ w,  λ = le facteur de longueur = la variance du nuage dans cette direction.
        #    Ces flèches sont les axes du nuage (grand axe, petit axe).
        #    ex. on essaie w = [1, 1] (la diagonale) et w = [-1, 1] (la perpendiculaire) :
        #
        #                         w = [1, 1]                 w = [-1, 1]
        #    ligne 1 de C · w :   2.5×1 + 2.0×1 = 4.5        2.5×(-1) + 2.0×1 = -0.5
        #    ligne 2 de C · w :   2.0×1 + 2.5×1 = 4.5        2.0×(-1) + 2.5×1 =  0.5
        #                         = 4.5 × [1, 1]   → λ = 4.5  = 0.5 × [-1, 1]   → λ = 0.5
        #
        #    eigh renvoie ces vecteurs ramenés à une longueur de 1 (divisés par √2 ≈ 1.414) :
        #    [1, 1] → [0.707, 0.707]   et   [-1, 1] → [-0.707, 0.707]
        #    Sortie : valeurs par ordre CROISSANT, vecteurs en COLONNES (eigvecs[:, i] va avec eigvals[i]) :
        #      eigvals = [0.5,    4.5  ]
        #      eigvecs = [[-0.707, 0.707],
        #                 [ 0.707, 0.707]]
        #                    ↑       ↑
        #                 λ = 0.5  λ = 4.5
        eigvals, eigvecs = np.linalg.eigh(C)

        # 4. Garder les n_components directions de plus grande variance (eigh les range du plus petit λ au plus grand).
        #
        #    argsort renvoie les POSITIONS qui trieraient les valeurs (pas les valeurs) ; [::-1] inverse l'ordre.
        #    On trie des positions pour réordonner ENSEMBLE les λ et leurs vecteurs (colonnes de eigvecs).
        #    ex. eigvals = [0.5, 4.5]  →  argsort = [0, 1]  →  inversé : order = [1, 0]  (la position 1 d'abord)
        order = np.argsort(eigvals)[::-1]

        #    λ réordonnés, puis les n_components premiers. ex. eigvals[[1, 0]] = [4.5, 0.5]  →  [:1] = [4.5]
        #    (information seulement : la variance gardée, ici 4.5 / (4.5 + 0.5) = 90 %)
        self.explained_variance_ = eigvals[order][:self.n_components]

        #    W = les colonnes de eigvecs aux meilleures positions. [:, ...] = toutes les lignes, ces colonnes-là.
        #    ex. order[:1] = [1]  →  eigvecs[:, [1]] = [[0.707],   la diagonale
        #                                               [0.707]]   forme (n_features, n_components) = (2, 1)
        self.components_ = eigvecs[:, order[:self.n_components]]

        # Convention sklearn : fit renvoie l'objet lui-même (permet MyPCA().fit(X).transform(X) et le Pipeline).
        return self

    def transform(self, X):
        # 5. Centrer avec la moyenne APPRISE (pas celle de X : on n'utilise rien des données de test),
        #    puis projeter sur W : chaque essai devient sa position le long de la diagonale.
        #    ex.
        #             écart C3   écart C4   écart C3 × 0.707 + écart C4 × 0.707   résultat
        #    essai 0     -2         -1         -1.414   +   -0.707                -2.12
        #    essai 1     -1         -2         -0.707   +   -1.414                -2.12
        #    essai 2      0          1          0       +    0.707                 0.71
        #    essai 3      1          0          0.707   +    0                     0.71
        #    essai 4      2          2          1.414   +    1.414                 2.83
        #    → 2 valeurs par essai devenues 1 : (5, 2) @ (2, 1) → (5, 1)
        return (X - self.mean_) @ self.components_


if __name__ == "__main__":
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))   # données de test corrélées

    mine = MyPCA(n_components=2).fit_transform(X)
    ref = PCA(n_components=2).fit_transform(X)
    # Le signe d'un vecteur propre est arbitraire (w et -w sont tous deux valides) : on compare en valeur absolue
    print("identique à sklearn :", np.allclose(np.abs(mine), np.abs(ref)))

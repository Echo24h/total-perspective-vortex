"""
CSP (Common Spatial Patterns) écrit à la main (partie V.1.3 du sujet).

Cherche les combinaisons de canaux (filtres spatiaux) dont la puissance diffère le plus entre deux classes,
puis renvoie la log-puissance de chaque essai dans ces directions : (n_essais, n_canaux, n_temps) → (n_essais, n_components).

Fonctions autorisées par le sujet : valeurs / vecteurs propres (scipy.linalg.eigh) et covariance.

Lancer : python csp.py   (compare MyCSP au CSP de MNE sur les sujets 1 à 10)
"""

import numpy as np
import scipy.linalg
from sklearn.base import BaseEstimator, TransformerMixin


class MyCSP(BaseEstimator, TransformerMixin):
    """CSP pour 2 classes, sur des données 3D (n_essais, n_canaux, n_temps).

    Différence avec la PCA (pca.py) : la PCA cherche la direction où TOUTES les données varient le plus ;
    le CSP cherche la direction où la puissance est forte pour une classe et faible pour l'autre (utilise y).

    Exemple suivi dans les commentaires : 2 canaux (C3, C4), 4 instants, 4 essais, n_components=2
      T1 (poing gauche → C3 fort) :          T2 (poing droit → C4 fort) :
        essai 0 : C3 [ 2 -2  2 -2]             essai 2 : C3 [ 1  1 -1 -1]
                  C4 [ 1  1 -1 -1]                       C4 [ 2 -2  2 -2]
        essai 1 : C3 [ 4 -4  4 -4]             essai 3 : C3 [ 2  2 -2 -2]
                  C4 [ 2  2 -2 -2]                       C4 [ 4 -4  4 -4]
      (les essais 1 et 3 sont 2 fois plus forts, comme s'ils contenaient un artefact)
    """

    def __init__(self, n_components=4):
        # Convention sklearn : __init__ ne fait que stocker les paramètres (nécessaire pour clone / get_params).
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)          # ex. [1, 2]

        # 1. Une matrice de covariance moyenne par classe : C1 (T1) et C2 (T2), (n_canaux, n_canaux).
        #    Pour un essai x (n_canaux, n_temps), les canaux sont en LIGNES : C = x @ x.T (pas de rowvar à régler).
        #    Pas de centrage : le filtre 8–30 Hz a déjà mis la moyenne de chaque canal à ~0.
        #    On divise par la trace (= somme de la diagonale = puissance totale de l'essai) pour que chaque essai
        #    pèse pareil dans la moyenne : seule compte la RÉPARTITION de la puissance entre les canaux.
        #    ex.
        #              x @ x.T             trace   ÷ trace (normalisée)
        #    essai 0   [[16, 0], [0,  4]]    20     [[0.8, 0], [0, 0.2]]
        #    essai 1   [[64, 0], [0, 16]]    80     [[0.8, 0], [0, 0.2]]   ← même résultat : l'artefact est neutralisé
        #    essai 2   [[ 4, 0], [0, 16]]    20     [[0.2, 0], [0, 0.8]]
        #    essai 3   [[16, 0], [0, 64]]    80     [[0.2, 0], [0, 0.8]]
        #    moyenne par classe :  C1 = [[0.8, 0], [0, 0.2]]  (C3 fort)   C2 = [[0.2, 0], [0, 0.8]]  (C4 fort)
        covs = []                                          # contiendra [C1, C2]
        for c in self.classes_:
            trial_covs = []                                # les covariances des essais de la classe c
            for x in X[y == c]:                            # X[y == c] : uniquement les essais de la classe c
                C = x @ x.T                                # (n_canaux, n_temps) @ (n_temps, n_canaux) → (n_canaux, n_canaux)
                trial_covs.append(C / np.trace(C))         # normaliser CHAQUE essai
            covs.append(np.mean(trial_covs, axis=0))       # puis moyenner sur les essais de la classe (axe 0)
        C1, C2 = covs

        # 2. Valeurs / vecteurs propres GÉNÉRALISÉS : C1 w = λ (C1 + C2) w.
        #    λ = part de T1 dans la puissance totale dans la direction w = puissance T1 / (puissance T1 + T2)
        #    → toujours entre 0 et 1 :  ≈ 1 : fort pour T1,  ≈ 0 : fort pour T2,  ≈ 0.5 : inutile.
        #    scipy.linalg.eigh (et pas numpy, qui n'accepte qu'une matrice) ; "h" = matrices symétriques
        #    → valeurs réelles, triées par ordre CROISSANT, vecteurs en COLONNES.
        #    ex. C1 + C2 = [[1, 0], [0, 1]]
        #                  w = [1, 0] (C3)                 w = [0, 1] (C4)
        #    puissance T1  0.8                             0.2
        #    puissance T2  0.2                             0.8
        #    λ             0.8 / (0.8 + 0.2) = 0.8         0.2 / (0.2 + 0.8) = 0.2
        #    → lam = [0.2, 0.8],  W = [[0, 1],
        #                              [1, 0]]
        lam, W = scipy.linalg.eigh(C1, C1 + C2)

        # 3. Garder les directions les plus éloignées de 0.5, DES DEUX CÔTÉS (contrairement à la PCA, qui ne garde
        #    que les plus grands λ) : une direction forte pour T2 est aussi utile qu'une direction forte pour T1.
        #    ex. |lam - 0.5| = [0.3, 0.3]  →  avec n_components=2, on garde les deux :
        #        filters_ = [[1, 0],     filtre 0 = C3 (λ = 0.8, fort pour T1)
        #                    [0, 1]]     filtre 1 = C4 (λ = 0.2, fort pour T2)
        #    (sur l'EEG réel, chaque filtre mélange les 64 canaux, ex. 0.8×C4 − 0.7×C3 + ...)
        order = np.argsort(np.abs(lam - 0.5))[::-1]          # positions, de la plus grande distance à 0.5 à la plus petite
        self.filters_ = W[:, order[:self.n_components]]      # les meilleures COLONNES de W → (n_canaux, n_components)
        self.eigenvalues_ = lam[order[:self.n_components]]   # les λ correspondants (information)

        # Patterns (pour la visualisation seulement) : OÙ chaque composante apparaît sur la tête.
        #   filtre  = comment COMBINER les canaux pour extraire la composante (z = Wᵀ x) ; ses poids peuvent
        #             être bizarres, car il sert aussi à ANNULER le bruit des canaux voisins → difficile à lire.
        #   pattern = comment la composante se RÉPARTIT sur les canaux (x ≈ A z, avec A = (Wᵀ)⁻¹) → lisible.
        #   ex. W = [[0, 1], [1, 0]] → A = W (cas simple où filtres et patterns coïncident)
        A = np.linalg.inv(W.T)                               # (n_canaux, n_canaux), une colonne par composante
        self.patterns_ = A[:, order[:self.n_components]]     # → (n_canaux, n_components), même ordre que filters_

        # Convention sklearn : fit renvoie l'objet lui-même (permet MyCSP().fit(X, y).transform(X) et le Pipeline).
        return self

    def transform(self, X):
        # 4. Pour chaque essai : projection sur les filtres, puis log de la puissance de chaque signal obtenu.
        #    z = filters_ᵀ @ x  : (n_components, n_canaux) @ (n_canaux, n_temps) → (n_components, n_temps)
        #    puissance = moyenne de z² sur le temps (axe 1) ; log : rend les valeurs plus régulières (proches
        #    d'une gaussienne), comme le passage en dB pour la PSD → c'est ce qu'attend la LDA.
        #    ex.
        #             signal filtre 0 (C3)   moy. z²   log     signal filtre 1 (C4)   moy. z²   log
        #    essai 0  [ 2 -2  2 -2]            4      1.39     [ 1  1 -1 -1]            1      0.00
        #    essai 1  [ 4 -4  4 -4]           16      2.77     [ 2  2 -2 -2]            4      1.39
        #    essai 2  [ 1  1 -1 -1]            1      0.00     [ 2 -2  2 -2]            4      1.39
        #    essai 3  [ 2  2 -2 -2]            4      1.39     [ 4 -4  4 -4]           16      2.77
        #    → T1 : feature 0 > feature 1 (écart +1.39),  T2 : feature 0 < feature 1 (écart −1.39)
        #      la LDA n'a plus qu'à tracer la frontière entre ces deux groupes.
        #    (sur l'EEG réel, les valeurs sont autour de −20 : log de puissances en V², de l'ordre de 1e-10)
        features = []
        for x in X:                                           # chaque essai : (n_canaux, n_temps)
            z = self.filters_.T @ x                           # projection → (n_components, n_temps)
            features.append(np.log(np.mean(z ** 2, axis=1)))  # log-puissance de chaque signal → (n_components,)
        return np.array(features)                             # → (n_essais, n_components)


if __name__ == "__main__":
    import mne
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
    from sklearn.pipeline import Pipeline

    from mybci import get_data

    mne.set_log_level("WARNING")
    cv = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=42)   # mêmes découpages pour les deux

    mine, ref = [], []
    for subject in range(1, 11):
        X, y = get_data(subject=subject, runs=[4, 8, 12])
        s_mine = cross_val_score(Pipeline([("csp", MyCSP(4)), ("lda", LinearDiscriminantAnalysis())]), X, y, cv=cv)
        s_ref = cross_val_score(Pipeline([("csp", CSP(4, log=True)), ("lda", LinearDiscriminantAnalysis())]), X, y, cv=cv)
        mine.append(s_mine.mean())
        ref.append(s_ref.mean())
        print(f"sujet {subject:3d} : MyCSP = {s_mine.mean():.4f}   CSP MNE = {s_ref.mean():.4f}")
    print(f"\nmoyenne : MyCSP = {np.mean(mine):.4f}   CSP MNE = {np.mean(ref):.4f}")

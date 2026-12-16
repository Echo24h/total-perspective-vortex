"""
Total Perspective Vortex : interface cerveau-machine (programme principal).

Version actuelle (phase 3) : évaluation d'un pipeline de référence CSP (MNE) + LDA (scikit-learn)
par validation croisée, sur un sujet et un ensemble de runs.

Chaîne complète :
    fichiers .edf → load_raw → filter_raw (8–30 Hz) → make_epochs (-1 → 4 s) → crop (0.5 → 4 s)
    → X (n_essais, n_canaux, n_temps), y (n_essais,)
    → Pipeline : CSP (64 canaux → 4 features) → LDA (frontière linéaire entre T1 et T2)

Lancer : python mybci.py
"""

import mne
import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline

from preprocess import filter_raw, load_raw, make_epochs


def get_data(subject: int, runs: list[int], tmin: float = 0.5, tmax: float = 4.):
    """Charge, filtre et découpe → X (n_essais, n_canaux, n_temps), y (n_essais,).

    tmin / tmax : fenêtre de CLASSIFICATION, relative au début de chaque essai.
    C'est une sous-partie des epochs (découpées de -1 à 4 s par make_epochs) :
      - on retire -1 → 0 s  : repos (T0), identique pour T1 et T2, donc sans information sur la classe
      - on retire 0 → 0.5 s : réaction visuelle à la consigne, avant que l'imagerie motrice ne démarre
    Ces secondes inutiles dilueraient la différence de variance que le CSP cherche.
    """
    # Signal continu des runs concaténés → filtré 8–30 Hz → découpé en essais T1 / T2.
    # (exemple : sujet 4, runs 4/8/12, à 160 Hz)
    raw = load_raw(subject, runs)   # Raw : (64 canaux, 59 040 échantillons) = 3 runs × 123 s × 160 Hz
    raw = filter_raw(raw)           # même forme, seules les fréquences 8–30 Hz sont conservées
    epochs = make_epochs(raw)       # Epochs : (45 essais, 64 canaux, 801 échantillons) = -1 → 4 s

    # X : tableau numpy à 3 dimensions, en VOLTS (float64)
    #     (n_essais, n_canaux, n_temps) = (45, 64, 561) avec la fenêtre 0.5 → 4 s : (4 - 0.5) × 160 + 1 = 561
    #       X[i]        = l'essai i : 64 lignes (canaux) × 561 colonnes (instants, un toutes les 6,25 ms)
    #       X[i, c]     = le signal du canal c pendant l'essai i (561 valeurs)
    #       X[i, c, t]  = une seule tension (de l'ordre de 1e-5 V, soit quelques µV)
    # .copy() : crop() modifie sur place ; on garde les epochs complètes intactes.
    X = epochs.copy().crop(tmin, tmax).get_data()
    # y : tableau numpy à 1 dimension, (n_essais,) = (45,), entiers 1 ou 2
    #     y[i] = la classe de l'essai X[i] (1 = T1, 2 = T2), dans l'ordre chronologique, ex. [1 2 1 2 1 2 2 1 ...]
    # epochs.events : (n_essais, 3) = [position en échantillons, 0, code de classe] pour chaque essai
    #     [:, -1] = toutes les lignes, dernière colonne → les codes de classe
    y = epochs.events[:, -1]

    return X, y


def build_pipeline() -> Pipeline:
    """CSP (réduction de dimension) puis LDA (classification).

    - CSP(n_components=4, log=True) : apprend 4 combinaisons d'électrodes (filtres spatiaux) dont la puissance
      diffère le plus entre T1 et T2, et renvoie pour chaque essai le log de la variance de ces 4 signaux
      → (n_essais, 64, n_temps) devient (n_essais, 4).
      Référence temporaire : à remplacer par notre propre CSP en phase 4.
    - LDA : trace une frontière linéaire (un plan) entre T1 et T2 dans cet espace à 4 dimensions.

    Dans un Pipeline, fit() entraîne les étapes à la suite (CSP puis LDA) et predict() les applique dans
    le même ordre : le CSP est donc réentraîné à chaque découpage de la validation croisée, sans jamais voir
    les essais de test (pas de fuite de données).
    """
    pipe = Pipeline([("csp", CSP(n_components=4, log=True)),
                     ("lda", LinearDiscriminantAnalysis())])
    return pipe


if __name__ == "__main__":
    mne.set_log_level("WARNING")  # masque les messages d'info de MNE (lecture EDF, filtre, CSP...)

    # Runs 4/8/12 = imagerie motrice poing gauche (T1) / poing droit (T2), environ 45 essais par sujet.
    runs = [4, 8, 12]
    subjects = range(1, 11)

    # Validation croisée : 10 découpages aléatoires train / test.
    #   test_size=0.2   : 20 % des essais en test, 80 % pour l'entraînement
    #   Stratified      : chaque découpage garde la proportion T1 / T2 (classes équilibrées en train et en test)
    #   random_state=42 : mêmes découpages à chaque lancement → résultats comparables d'une version à l'autre
    cv = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=42)

    # Un modèle INDÉPENDANT par sujet : chaque cerveau est différent (forme de la tête, position des électrodes,
    # intensité de l'ERD), un CSP appris sur un sujet ne se transpose pas bien à un autre.
    subject_scores = []
    for subject in subjects:
        X, y = get_data(subject=subject, runs=runs)

        # Pour chaque découpage : fit du pipeline complet sur le train, puis accuracy sur le test.
        # Accuracy = proportion d'essais de test bien classés ; on garde la moyenne des 10 découpages.
        scores = cross_val_score(build_pipeline(), X, y, cv=cv)
        subject_scores.append(scores.mean())
        print(f"sujet {subject:3d} : cross_val_score = {scores.mean():.4f}   "
              f"(min {scores.min():.2f}, max {scores.max():.2f})")

    print(f"\nmoyenne sur {len(subject_scores)} sujets : {np.mean(subject_scores):.4f}")

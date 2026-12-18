"""
Phase 6 : comparaison des réglages du pipeline, UN réglage changé à la fois.

Règle anti-triche : on compare les réglages par validation croisée sur les runs d'ENTRAÎNEMENT uniquement.
Les runs de test (11, 12, 13, 14) ne sont jamais chargés ici : ils ne servent qu'au score final (python mybci.py).
Sinon on choisirait le réglage qui marche le mieux sur le test → le test influence nos choix → score trop optimiste.

Réglages testés (tous les autres restent à la valeur de base) :
    base       : bande 8–30 Hz, fenêtre 0.5 → 4 s, 4 composantes CSP, LDA
    n_comp     : 2, 6, 8 composantes
    fenêtre    : 0 → 4 s, 1 → 3 s, 0.5 → 2.5 s
    bande      : 7–35 Hz, 8–13 Hz (mu), 13–30 Hz (beta)
    classifieur: LDA avec shrinkage, régression logistique, SVM linéaire

Lancer : python tune.py          (109 sujets)
         python tune.py 30       (sujets 1 à 30, plus rapide)
"""

import argparse
import warnings

import mne
import numpy as np
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from csp import MyCSP
from mybci import CV, EXPERIMENTS
from preprocess import filter_raw, load_raw, make_epochs

BASE = dict(band=(8., 30.), window=(0.5, 4.), n_components=4, clf="LDA")

# (nom affiché, réglages qui changent par rapport à BASE)
CONFIGS = [
    ("base (8-30 Hz, 0.5-4 s, 4 comp, LDA)", {}),
    ("n_components = 2", dict(n_components=2)),
    ("n_components = 6", dict(n_components=6)),
    ("n_components = 8", dict(n_components=8)),
    ("fenêtre 0 -> 4 s", dict(window=(0., 4.))),
    ("fenêtre 1 -> 3 s", dict(window=(1., 3.))),
    ("fenêtre 0.5 -> 2.5 s", dict(window=(0.5, 2.5))),
    ("bande 7-35 Hz", dict(band=(7., 35.))),
    ("bande 8-13 Hz (mu)", dict(band=(8., 13.))),
    ("bande 13-30 Hz (beta)", dict(band=(13., 30.))),
    ("LDA shrinkage", dict(clf="LDA shrinkage")),
    ("régression logistique", dict(clf="LogReg")),
    ("SVM linéaire", dict(clf="SVM")),
]


def make_classifier(name: str):
    if name == "LDA":
        return LinearDiscriminantAnalysis()
    if name == "LDA shrinkage":
        # covariance "tirée" vers une forme simple : plus stable quand il y a peu d'essais
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "LogReg":
        return LogisticRegression(max_iter=1000)
    if name == "SVM":
        return SVC(kernel="linear")
    raise ValueError(name)


def evaluate_subject(subject: int) -> np.ndarray:
    """Scores de validation croisée d'un sujet → tableau (n_configs, n_expériences), NaN si fichier abîmé."""
    mne.set_log_level("ERROR")                   # chaque processus parallèle a ses propres réglages
    warnings.filterwarnings("ignore")
    scores = np.full((len(CONFIGS), len(EXPERIMENTS)), np.nan)

    for e, (train_runs, _) in enumerate(EXPERIMENTS):   # _ : les runs de test ne sont PAS chargés
        try:
            raw = load_raw(subject, train_runs)  # chargé une seule fois, puis refiltré pour chaque bande
        except Exception:
            continue

        epochs_by_band = {}                      # cache : une bande déjà filtrée n'est pas refiltrée
        for c, (_, change) in enumerate(CONFIGS):
            cfg = {**BASE, **change}
            if cfg["band"] not in epochs_by_band:
                epochs_by_band[cfg["band"]] = make_epochs(filter_raw(raw, *cfg["band"]))
            epochs = epochs_by_band[cfg["band"]]

            X = epochs.copy().crop(*cfg["window"]).get_data()
            y = epochs.events[:, -1]
            pipe = Pipeline([("csp", MyCSP(n_components=cfg["n_components"])),
                             ("clf", make_classifier(cfg["clf"]))])
            scores[c, e] = cross_val_score(pipe, X, y, cv=CV).mean()

    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare les réglages du pipeline (validation croisée).")
    parser.add_argument("n_subjects", type=int, nargs="?", default=109, help="sujets 1 à N (défaut 109)")
    args = parser.parse_args()
    subjects = range(1, args.n_subjects + 1)

    # Un sujet par cœur du processeur (n_jobs=-1 : tous les cœurs) : les sujets sont indépendants.
    results = Parallel(n_jobs=-1, verbose=5)(delayed(evaluate_subject)(s) for s in subjects)
    results = np.array(results)                  # (n_sujets, n_configs, n_expériences)

    # Moyenne sur les sujets (nanmean : ignore les sujets abîmés), puis sur les 6 expériences.
    per_exp = np.nanmean(results, axis=0)        # (n_configs, n_expériences)
    mean = per_exp.mean(axis=1)
    base = mean[0]

    print(f"\nValidation croisée sur les runs d'entraînement, sujets 1 à {args.n_subjects}")
    header = "".join(f"  exp{e}" for e in range(len(EXPERIMENTS)))
    print(f"{'réglage':40s}{header}   moyenne   vs base")
    for (name, _), row, m in zip(CONFIGS, per_exp, mean):
        cells = "".join(f"  {v:.3f}" for v in row)
        print(f"{name:40s}{cells}   {m:.4f}   {m - base:+.4f}")

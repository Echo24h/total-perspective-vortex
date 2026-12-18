"""
Total Perspective Vortex : interface cerveau-machine (programme principal).

Pipeline MyCSP (notre CSP, csp.py) + LDA (scikit-learn), un modèle par sujet.

Chaîne complète :
    fichiers .edf → load_raw → filter_raw (8–30 Hz) → make_epochs (-1 → 4 s) → crop (0.5 → 4 s)
    → X (n_essais, n_canaux, n_temps), y (n_essais,)
    → Pipeline : MyCSP (64 canaux → 4 features) → LDA (frontière linéaire entre T1 et T2)

Lancer :
    python mybci.py 4 14 train   → entraîne sur les runs 6 et 10 du sujet 4, sauvegarde models/S004_R14.joblib
    python mybci.py 4 14 predict → classe les essais du run 14 avec ce modèle
    python mybci.py              → les 6 expériences sur les 109 sujets
"""

import argparse
import time
from pathlib import Path

import joblib
import mne
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline

from csp import MyCSP
from preprocess import filter_raw, load_raw, make_epochs

# Dossier des modèles entraînés (pas dans git, comme data/).
MODELS_DIR = Path(__file__).resolve().parent / "models"

# Règle de découpage des essais entre entraînement et test (rien n'est découpé ici : cross_val_score s'en sert).
#   n_splits=10     : 10 découpages différents → 10 scores, dont on fait la moyenne (1 seul = trop de hasard)
#   test_size=0.2   : à chaque découpage, 20 % des essais en test (ex. 9 sur 45), 80 % en entraînement (36)
#   Shuffle         : les essais de test sont tirés au hasard, indépendamment à chaque découpage
#   Stratified      : chaque découpage garde autant de T1 que de T2 (ex. test = 5 T1 + 4 T2)
#   random_state=42 : mêmes tirages à chaque lancement → comparaison équitable entre deux versions du code
CV = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=42)

# Runs de même type : dans un groupe, T1 et T2 ont le même sens (on ne mélange jamais deux groupes de sens différent).
RUN_GROUPS = [
    [3, 7, 11],    # exécuter poing gauche (T1) / poing droit (T2)
    [4, 8, 12],    # imaginer poing gauche (T1) / poing droit (T2)
    [5, 9, 13],    # exécuter deux poings (T1) / deux pieds (T2)
    [6, 10, 14],   # imaginer deux poings (T1) / deux pieds (T2)
]

# Les 6 expériences : (runs d'entraînement, runs de test). Le dernier run de chaque groupe sert de test :
# un run entier, enregistré à un autre moment, jamais vu pendant l'entraînement.
EXPERIMENTS = [
    ([3, 7], [11]),                 # 0 : exécution gauche / droite
    ([4, 8], [12]),                 # 1 : imagerie gauche / droite
    ([5, 9], [13]),                 # 2 : exécution poings / pieds
    ([6, 10], [14]),                # 3 : imagerie poings / pieds
    ([3, 7, 4, 8], [11, 12]),       # 4 : gauche / droite (exécution + imagerie : T1 / T2 ont le même sens)
    ([5, 9, 6, 10], [13, 14]),      # 5 : poings / pieds (exécution + imagerie)
]


def split_runs(test_run: int) -> tuple[list[int], list[int]]:
    """Run de test → (runs d'entraînement, [run de test]) : les autres runs de son groupe servent à l'entraînement.

    ex. split_runs(14) → ([6, 10], [14])
    """
    for group in RUN_GROUPS:
        if test_run in group:
            return [r for r in group if r != test_run], [test_run]
    raise ValueError(f"run {test_run} invalide : choisir un run entre 3 et 14 (les runs 1 et 2 sont des repos)")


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

    # X : 45 essais × 64 canaux × 561 instants (0.5 → 4 s à 160 Hz), en volts
    #   X[0]        → l'essai n°0 (64 × 561)
    #   X[0, 2]     → canal FC1 de l'essai n°0 (561 valeurs)
    #   X[0, 2, 10] → une tension
    X = epochs.copy().crop(tmin, tmax).get_data()   # copy() : crop() modifie sur place

    # y : la classe de chaque essai, ex. [1 2 1 2 ...] (1 = T1, 2 = T2) → y[i] va avec X[i]
    # events = [[position, 0, classe], ...] ; [:, -1] = dernière colonne
    y = epochs.events[:, -1]

    return X, y


def build_pipeline() -> Pipeline:
    """Renvoie un modèle CSP + LDA VIDE (non entraîné) : une recette, pas encore un modèle qui a appris.

    Le pipeline EST le modèle : il s'utilise comme n'importe quel modèle sklearn (fit, predict).
    Le fit est fait ailleurs : par cross_val_score (évaluation), ou par nous en phase 5 (mode train).

    - MyCSP(n_components=4) : notre CSP (csp.py). Apprend 4 combinaisons d'électrodes (filtres spatiaux) dont
      la puissance diffère le plus entre T1 et T2, et renvoie pour chaque essai le log de la puissance de ces
      4 signaux → (n_essais, 64, n_temps) devient (n_essais, 4).
      (remplace mne.decoding.CSP : 0.618 contre 0.611 sur les sujets 1 à 10, cf. python csp.py)
    - LDA : trace une frontière linéaire (un plan) entre T1 et T2 dans cet espace à 4 dimensions.

    Dans un Pipeline, fit() entraîne les étapes à la suite (CSP puis LDA) et predict() les applique dans
    le même ordre : le CSP est donc réentraîné à chaque découpage de la validation croisée, sans jamais voir
    les essais de test (pas de fuite de données).
    """
    pipe = Pipeline([("csp", MyCSP(n_components=4)),
                     ("lda", LinearDiscriminantAnalysis())])
    return pipe


def model_path(subject: int, run: int) -> Path:
    """Fichier du modèle d'un sujet / run de test, ex. model_path(4, 14) → models/S004_R14.joblib."""
    return MODELS_DIR / f"S{subject:03d}_R{run:02d}.joblib"


def train(subject: int, run: int):
    """Mode train : apprend sur les AUTRES runs du groupe de `run`, puis sauvegarde le modèle.

    ex. train(4, 14) : entraîne sur les runs 6 et 10 ; le run 14 est gardé pour predict (jamais vu ici).
    """
    train_runs, _ = split_runs(run)          # 14 → [6, 10]
    X, y = get_data(subject, train_runs)     # environ 30 essais (2 runs × 15)

    # 1. Évaluation : 10 découpages des 30 essais (24 entraînement / 6 test) → 10 scores, par pas de 1/6.
    #    Pour chaque découpage, cross_val_score prend une copie neuve du modèle vide, fait le fit sur les 24,
    #    puis mesure l'accuracy sur les 6 (jamais vus pendant le fit : pas de fuite de données).
    scores = cross_val_score(build_pipeline(), X, y, cv=CV)
    print(np.round(scores, 4))
    print(f"cross_val_score: {scores.mean():.4f}")

    # 2. Modèle final : entraîné sur TOUS les essais (cross_val_score n'a gardé aucun de ses 10 modèles)
    pipe = build_pipeline()
    pipe.fit(X, y)

    # 3. Sauvegarde : joblib écrit l'objet Python entier (filtres CSP + frontière LDA) dans un fichier
    MODELS_DIR.mkdir(exist_ok=True)          # crée models/ s'il n'existe pas
    joblib.dump(pipe, model_path(subject, run))



def predict(subject: int, run: int):
    """Mode predict : recharge le modèle de train et classe un par un les essais du run de test.

    ex. predict(4, 14) : modèle appris sur les runs 6 et 10, testé sur les 15 essais du run 14 (jamais vus).
    """
    path = model_path(subject, run)
    if not path.exists():
        raise SystemExit(f"{path.name} introuvable : lancer d'abord  python mybci.py {subject} {run} train")
    pipe = joblib.load(path)                 # le pipeline déjà entraîné (filtres CSP + frontière LDA)

    X, y = get_data(subject, [run])          # 15 essais : X (15, 64, 561), y (15,)

    # "Playback" : les essais arrivent un par un, comme en direct.
    # Chaque prédiction doit tomber moins de 2 s après la fin de l'essai (on mesure son temps).
    print("epoch nb: [prediction] [truth] equal?")
    correct = 0
    for i in range(len(X)):
        start = time.perf_counter()
        # X[i:i+1] = un paquet de 1 essai (1, 64, 561) : predict attend un paquet, pas un essai seul.
        # predict renvoie un tableau de 1 réponse, ex. [2] → [0] la sort.
        pred = pipe.predict(X[i:i + 1])[0]
        elapsed = time.perf_counter() - start

        print(f"epoch {i:02d}: [{pred}] [{y[i]}] {pred == y[i]}   ({elapsed * 1000:.1f} ms)")
        correct += pred == y[i]              # True compte pour 1, False pour 0

    print(f"Accuracy: {correct / len(X):.4f}")



def evaluate_all():
    """Mode complet : les 6 expériences × 109 sujets, un modèle neuf par sujet et par expérience.

    Pas de validation croisée ni de sauvegarde : pour chaque sujet, fit sur les runs d'entraînement,
    score sur les runs de test (train + predict en un seul bloc).
    """
    exp_means = []
    for e, (train_runs, test_runs) in enumerate(EXPERIMENTS):
        accuracies = []
        for subject in range(1, 110):
            # Un fichier absent ou abîmé ne doit pas arrêter les 654 évaluations : on saute ce sujet.
            try:
                X_train, y_train = get_data(subject, train_runs)
                X_test, y_test = get_data(subject, test_runs)
            except Exception as err:
                print(f"experiment {e}: subject {subject:03d}: ignoré ({err})")
                continue

            pipe = build_pipeline()
            pipe.fit(X_train, y_train)               # apprend sur les runs d'entraînement uniquement
            acc = pipe.score(X_test, y_test)         # score = predict + proportion de bonnes réponses
            accuracies.append(acc)
            print(f"experiment {e}: subject {subject:03d}: accuracy = {acc:.4f}")

        exp_means.append(np.mean(accuracies))

    print("\nMean accuracy of the six different experiments for all 109 subjects:")
    for e, m in enumerate(exp_means):
        print(f"experiment {e}:      accuracy = {m:.4f}")
    print(f"Mean accuracy of {len(exp_means)} experiments: {np.mean(exp_means):.4f}")


if __name__ == "__main__":
    mne.set_log_level("WARNING")  # masque les messages d'info de MNE (lecture EDF, filtre, CSP...)

    # argparse lit la commande, convertit les arguments (type=int) et affiche une aide avec -h.
    # nargs="?" : argument facultatif → "python mybci.py" seul reste valide (mode complet, étape 5.4).
    parser = argparse.ArgumentParser(description="Interface cerveau-machine : CSP + LDA sur EEGBCI.")
    parser.add_argument("subject", type=int, nargs="?", help="numéro du sujet (1 à 109)")
    parser.add_argument("run", type=int, nargs="?", help="run de test (3 à 14)")
    parser.add_argument("mode", nargs="?", choices=["train", "predict"], help="train ou predict")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.subject, args.run)
    elif args.mode == "predict":
        predict(args.subject, args.run)
    elif args.subject is None:
        evaluate_all()
    else:
        parser.error("donner sujet, run et mode, ex. : python mybci.py 4 14 train")

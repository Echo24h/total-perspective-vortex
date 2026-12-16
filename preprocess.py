"""
Prétraitement des données EEG (partie V.1.1 du sujet).

Ce module fournit deux fonctions réutilisables par mybci.py :
  - load_raw   : charge et assemble les runs d'un sujet en un seul enregistrement propre
  - filter_raw : garde uniquement la bande de fréquences utile à l'imagerie motrice

Lancé directement (python preprocess.py), il affiche la comparaison avant / après filtrage.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mne
from mne.datasets import eegbci

# Dossier de téléchargement du dataset, à l'intérieur du projet (ignoré par git, cf. .gitignore).
DATA_DIR = Path(__file__).resolve().parent / "data"

# Fréquence d'échantillonnage commune à tous les sujets.
# La plupart sont enregistrés à 160 Hz, mais 88, 92 et 100 le sont à 128 Hz :
# on les ramène à 160 Hz pour que toutes les epochs aient le même nombre d'échantillons.
SFREQ = 160.


def load_raw(subject: int, runs: list[int]) -> mne.io.BaseRaw:
    """Charge et concatène les runs d'un sujet, avec des noms de canaux standard et une fréquence de 160 Hz.

    Les runs passés doivent être du même type (ex. 4, 8, 12 = imagerie gauche/droite) :
    sinon T1/T2 n'auraient pas le même sens d'un run à l'autre.
    """
    # Télécharge les fichiers .edf manquants dans DATA_DIR et renvoie leurs chemins, dans l'ordre de `runs`.
    # update_path=False : ne pas enregistrer DATA_DIR dans la config globale de MNE (~/.mne).
    paths = eegbci.load_data(subjects=subject, runs=runs, path=DATA_DIR, update_path=False)

    # Lit chaque run en mémoire (preload=True est nécessaire pour filtrer / rééchantillonner),
    # puis les met bout à bout en un seul Raw :
    #   - les signaux sont collés à la suite (3 runs de 123 s → 369 s)
    #   - les onsets des annotations des runs suivants sont décalés en conséquence
    #   - une annotation "BAD boundary" / "EDGE boundary" marque chaque jonction (saut dans le signal)
    raws = [mne.io.read_raw_edf(p, preload=True) for p in paths]
    raw = mne.concatenate_raws(raws)

    # Les noms des canaux EEGBCI sont complétés par des points ('Fc5.') : on les renomme en noms standard ('FC5').
    # Doit être fait AVANT set_montage, sinon MNE ne retrouve pas les canaux dans le montage.
    eegbci.standardize(raw)

    # Associe à chaque canal sa position 3D sur la tête (système 10-05, tête modèle "Colin27").
    # Nécessaire pour les cartes de la tête (plot_topomap, patterns CSP).
    raw.set_montage("colin27_1005")

    # Ramène les sujets à 128 Hz à 160 Hz (modification sur place).
    # Sans risque pour nous : la bande utile (8–30 Hz) est très en dessous de la limite de Nyquist (64 Hz à 128 Hz).
    if raw.info["sfreq"] != SFREQ:
        raw.resample(SFREQ)

    return raw


def filter_raw(raw: mne.io.BaseRaw, l_freq: float = 8., h_freq: float = 30.) -> mne.io.BaseRaw:
    """Filtre passe-bande l_freq–h_freq ; renvoie une COPIE filtrée (l'original reste intact).

    Par défaut 8–30 Hz = rythmes mu (8–12 Hz) et beta (13–30 Hz), ceux qui varient pendant l'imagerie motrice.
    On coupe ainsi :
      - sous 8 Hz  : dérive lente des électrodes, mouvements des yeux, respiration
      - au-dessus de 30 Hz : activité musculaire (ex. canal FT8) et interférence du secteur à 60 Hz
    """
    # .copy()                   : filter() modifie sur place ; on garde le brut pour pouvoir comparer.
    # fir_design="firwin"       : filtre FIR à phase nulle → aucun décalage temporel du signal,
    #                             important car les epochs sont alignées sur des instants précis.
    # skip_by_annotation="edge" : filtre chaque run séparément, sans lisser à travers les jonctions
    #                             créées par concatenate_raws (où le signal fait un saut).
    return raw.copy().filter(l_freq, h_freq, fir_design="firwin", skip_by_annotation="edge")


if __name__ == "__main__":
    # Sujet 4, runs 4/8/12 = imagerie motrice poing gauche (T1) / poing droit (T2), soit environ 45 essais.
    raw = load_raw(subject=4, runs=[4, 8, 12])
    raw_filt = filter_raw(raw)

    # --- Spectre de puissance (PSD) avant / après ---
    # Côte à côte et sur la même échelle verticale (sharey=True) : sans ça, chaque axe serait ajusté
    # séparément et la baisse de puissance hors de la bande serait difficile à voir.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    raw.compute_psd(fmax=80).plot(axes=axes[0], show=False)       # fmax=80 : limite de Nyquist à 160 Hz
    raw_filt.compute_psd(fmax=80).plot(axes=axes[1], show=False)
    axes[0].set_title("PSD avant filtrage")
    axes[1].set_title("PSD après filtrage 8–30 Hz")
    for ax in axes:
        ax.axvspan(8, 30, color="green", alpha=0.1)  # met en évidence la bande conservée

    # --- Signal temporel avant / après ---
    # 10 s affichées, 20 canaux à la fois, échelle verticale automatique.
    # Ces fenêtres utilisent mne-qt-browser (fenêtres Qt, pas des figures matplotlib) : plt.show() ne les
    # affiche PAS, il faut donc les ouvrir tout de suite (show=True, par défaut). block=False : le script
    # continue sans attendre leur fermeture ; c'est le plt.show() final qui les garde ouvertes.
    raw.plot(duration=10, n_channels=20, scalings="auto", title="Signal brut", block=False)
    raw_filt.plot(duration=10, n_channels=20, scalings="auto", title="Signal filtré 8–30 Hz", block=False)

    plt.show()  # affiche toutes les fenêtres et attend qu'on les ferme

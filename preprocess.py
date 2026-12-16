"""
Prétraitement des données EEG (partie V.1.1 du sujet).

Ce module fournit trois fonctions réutilisables par mybci.py :
  - load_raw    : charge et assemble les runs d'un sujet en un seul enregistrement propre
  - filter_raw  : garde uniquement la bande de fréquences utile à l'imagerie motrice
  - make_epochs : découpe le signal continu en essais étiquetés (X, y) pour le machine learning
et une fonction de visualisation :
  - plot_class_psd : compare la puissance des classes T1 / T2 sur C3 et C4 (vérification de l'ERD)

Lancé directement (python preprocess.py), il affiche la comparaison avant / après filtrage
et la comparaison T1 / T2 sur C3 et C4.
"""

from pathlib import Path

import numpy as np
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


def make_epochs(raw: mne.io.BaseRaw, tmin: float = -1., tmax: float = 4.) -> mne.Epochs:
    """Découpe une fenêtre [tmin, tmax] autour de chaque essai T1 / T2.

    Passe d'un signal continu (n_canaux, n_temps) à un ensemble d'essais (n_epochs, n_canaux, n_temps_epoch),
    chacun étiqueté par sa classe : c'est le format attendu par scikit-learn (X, y).

    tmin / tmax sont RELATIFS au début de chaque essai : la fenêtre va de onset + tmin à onset + tmax.
    Par défaut -1 → 4 s : 1 s de repos avant la consigne (utile pour visualiser la transition),
    puis la tâche (qui dure 4,1 s, on s'arrête avant pour ne pas déborder sur le repos suivant).
    """
    # Annotations (texte, en secondes) → events (tableau numpy [échantillon, 0, code]).
    # event_id sert de filtre : seules T1 et T2 deviennent des events ;
    # T0 (repos) et les jonctions "BAD/EDGE boundary" sont ignorés.
    events, event_id = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2))

    # Découpe d'une fenêtre autour de chaque event.
    #   picks="eeg"   : uniquement les canaux EEG
    #   baseline=None : pas de soustraction de la moyenne pré-stimulus (utile pour les potentiels évoqués,
    #                   pas pour une mesure de puissance dans une bande déjà filtrée)
    #   preload=True  : charge les données en mémoire (nécessaire pour get_data / crop)
    # Les epochs qui chevauchent une annotation "BAD boundary" (jonction entre runs) ou qui dépassent
    # la fin de l'enregistrement sont rejetées automatiquement.
    epochs = mne.Epochs(raw, events, event_id, tmin=tmin, tmax=tmax,
                        picks="eeg", baseline=None, preload=True)
    return epochs


def plot_class_psd(epochs: mne.Epochs, channels=("C3", "C4"), tmin: float = 0.5, tmax: float = 4.):
    """Compare la PSD moyenne des essais T1 et T2 sur quelques canaux.

    Sert à vérifier l'ERD (désynchronisation) : imaginer une main fait BAISSER la puissance mu/beta
    sur le cortex moteur opposé (C3 = gauche → main droite ; C4 = droite → main gauche).
    Pour les runs 4/8/12 (T1 = poing gauche, T2 = poing droit), on attend :
      - sur C3 : T2 plus bas que T1
      - sur C4 : T1 plus bas que T2
    L'effet est faible (~0,5 dB) : les courbes sont proches, il faut regarder laquelle passe au-dessus.
    """
    fig, axes = plt.subplots(1, len(channels), figsize=(12, 4), sharey=True)
    for cond, color in [("T1", "tab:blue"), ("T2", "tab:red")]:
        # PSD de chaque essai de la classe `cond`, uniquement :
        #   - sur les canaux demandés (picks)
        #   - entre 5 et 35 Hz (un peu de marge autour de la bande 8–30 Hz pour voir les bords du filtre)
        #   - sur la fenêtre [tmin, tmax] : pendant la tâche, sans le repos avant ni la réaction visuelle
        # → psd : (n_essais, n_canaux, n_freqs), en V²/Hz ; freqs : (n_freqs,)
        psd, freqs = epochs[cond].compute_psd(
            picks=list(channels), fmin=5., fmax=35., tmin=tmin, tmax=tmax
        ).get_data(return_freqs=True)

        # Moyenne sur les essais (axe 0) → (n_canaux, n_freqs) : la PSD "typique" de la classe.
        # Puis passage en dB (échelle log) : rend lisibles des puissances qui varient sur des ordres de grandeur,
        # et une différence en dB correspond à un RAPPORT de puissance (+3 dB ≈ ×2).
        psd_db = 10 * np.log10(psd.mean(axis=0))

        for i, ch in enumerate(channels):
            axes[i].plot(freqs, psd_db[i], color=color, label=f"{cond} ({len(epochs[cond])} essais)")

    for ax, ch in zip(axes, channels):
        ax.set_title(ch)
        ax.set_xlabel("fréquence (Hz)")
        ax.axvspan(8, 30, color="green", alpha=0.1)  # bande mu + beta
        ax.legend()
    axes[0].set_ylabel("puissance (dB re 1 V²/Hz)")
    fig.suptitle(f"PSD moyenne par classe, fenêtre {tmin}–{tmax} s")
    return fig


if __name__ == "__main__":
    # Sujet 4, runs 4/8/12 = imagerie motrice poing gauche (T1) / poing droit (T2), soit environ 45 essais.
    raw = load_raw(subject=4, runs=[4, 8, 12])
    raw_filt = filter_raw(raw)

    # --- Epochs : du signal continu aux essais étiquetés ---
    epochs = make_epochs(raw_filt)
    X = epochs.get_data()      # (n_epochs, n_canaux, n_temps) en volts : les données pour sklearn
    y = epochs.events[:, -1]   # dernière colonne des events = code de classe (1 = T1, 2 = T2)
    print(epochs)
    print("X :", X.shape, " y :", y.shape, " classes :", np.unique(y, return_counts=True))

    # --- Différence entre classes sur le cortex moteur (C3 / C4) ---
    plot_class_psd(epochs)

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

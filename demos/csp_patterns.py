"""
Démo : où se trouvent les composantes CSP sur la tête ?

Pour un sujet, entraîne MyCSP sur tous ses essais (runs 4/8/12 : poing gauche T1 / poing droit T2) et affiche
sur une carte de la tête, pour chacune des 4 composantes :
  - ligne du haut : le PATTERN (où la composante apparaît sur le crâne) → c'est lui qu'on interprète
  - ligne du bas  : le FILTRE  (les poids utilisés pour la calculer)    → souvent moins lisible

On s'attend à des patterns concentrés autour de C3 (gauche, main droite) et C4 (droite, main gauche).

Lancer : python demos/csp_patterns.py [sujet]     (par défaut : 7, le meilleur des sujets 1 à 10)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # pour importer les modules du projet
from csp import MyCSP  # noqa: E402
from preprocess import filter_raw, load_raw, make_epochs  # noqa: E402

mne.set_log_level("WARNING")
subject = int(sys.argv[1]) if len(sys.argv) > 1 else 7

epochs = make_epochs(filter_raw(load_raw(subject, [4, 8, 12])))
X = epochs.copy().crop(0.5, 4.).get_data()
y = epochs.events[:, -1]
csp = MyCSP(n_components=4).fit(X, y)     # entraîné sur tous les essais : ici on visualise, on n'évalue pas

fig, axes = plt.subplots(2, 4, figsize=(11, 5.5), layout="constrained")
fig.suptitle(f"Sujet {subject} : composantes CSP (T1 = poing gauche, T2 = poing droit)", fontsize=12)
for i in range(4):
    lam = csp.eigenvalues_[i]
    side = "forte pour T1" if lam > 0.5 else "forte pour T2"
    # epochs.info contient la position 3D de chaque électrode (montage) → plot_topomap sait où dessiner
    mne.viz.plot_topomap(csp.patterns_[:, i], epochs.info, axes=axes[0, i], show=False)
    axes[0, i].set_title(f"pattern {i}\nλ = {lam:.2f} ({side})", fontsize=9)
    mne.viz.plot_topomap(csp.filters_[:, i], epochs.info, axes=axes[1, i], show=False)
    axes[1, i].set_title(f"filtre {i}", fontsize=9)
axes[0, 0].text(-0.35, 0.5, "PATTERNS\n(où ?)", transform=axes[0, 0].transAxes, ha="right", va="center")
axes[1, 0].text(-0.35, 0.5, "FILTRES\n(comment ?)", transform=axes[1, 0].transAxes, ha="right", va="center")
plt.show()

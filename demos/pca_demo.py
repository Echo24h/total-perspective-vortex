"""
Démo : la PCA étape par étape, en graphiques, sur l'exemple des commentaires de pca.py.

5 essais, 2 canaux (C3, C4) :
    X = [[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]]

Lancer : python demos/pca_demo.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # pour importer pca.py depuis demos/
from pca import MyPCA  # noqa: E402

X = np.array([[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]], dtype=float)
labels = [f"essai {i}" for i in range(len(X))]

pca = MyPCA(n_components=2).fit(X)
Xc = X - pca.mean_
C = np.cov(Xc, rowvar=False)
eigvals, eigvecs = np.linalg.eigh(C)
order = np.argsort(eigvals)[::-1]
eigvals, eigvecs = eigvals[order], eigvecs[:, order]
w1, w2 = eigvecs[:, 0], eigvecs[:, 1]
if w1.sum() < 0:          # signe arbitraire : on oriente la diagonale vers le haut à droite pour la lisibilité
    w1 = -w1
proj = Xc @ w1            # position de chaque essai le long du grand axe

plt.rcParams.update({"font.size": 9})
# layout="constrained" : matplotlib réorganise les marges quand la fenêtre change de taille (pas de chevauchement)
fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
fig.suptitle("La PCA en 4 étapes (exemple de pca.py)", fontsize=12)


def setup(ax, title, lim):
    ax.set_title(title)
    ax.set_xlabel("C3")
    ax.set_ylabel("C4")
    ax.set_aspect("equal")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.grid(alpha=0.3)


def annotate(ax, pts):
    for (x, y), lab in zip(pts, labels):
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)


# (1) Données brutes et leur moyenne
ax = axes[0, 0]
setup(ax, "1. Données brutes", (-1, 6.5))
ax.scatter(X[:, 0], X[:, 1], s=60, color="tab:blue", zorder=3)
annotate(ax, X)
ax.scatter(*pca.mean_, marker="x", s=150, color="red", zorder=4, label=f"moyenne = {pca.mean_.tolist()}")
ax.legend(loc="lower right", fontsize=8)

# (2) Données centrées
ax = axes[0, 1]
setup(ax, "2. Centrées (même forme, autour de 0)", (-3.5, 3.5))
ax.scatter(Xc[:, 0], Xc[:, 1], s=60, color="tab:blue", zorder=3)
annotate(ax, Xc)
ax.text(0.4, -3.2, f"C = [[{C[0, 0]:.1f}, {C[0, 1]:.1f}],\n       [{C[1, 0]:.1f}, {C[1, 1]:.1f}]]",
        family="monospace", fontsize=10, bbox=dict(facecolor="white", alpha=0.8))

# (3) Vecteurs propres = axes naturels du nuage
ax = axes[1, 0]
setup(ax, "3. Vecteurs propres = axes du nuage", (-3.5, 3.5))
ax.scatter(Xc[:, 0], Xc[:, 1], s=60, color="tab:blue", zorder=3)
for w, lam, color, name, off in [(w1, eigvals[0], "tab:red", "grand axe", (0.2, -1.6)),
                                 (w2, eigvals[1], "tab:green", "petit axe", (-2.2, 0.4))]:
    v = w * np.sqrt(lam) * 1.5
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
    ax.plot([-4 * w[0], 4 * w[0]], [-4 * w[1], 4 * w[1]], color=color, ls="--", lw=0.8)
    ax.text(v[0] + off[0], v[1] + off[1], f"{name}\nw = [{w[0]:.2f}, {w[1]:.2f}]\nλ = {lam:.1f}",
            color=color, fontsize=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))

# (4) Projection sur le grand axe
ax = axes[1, 1]
setup(ax, f"4. Projection : 2 valeurs → 1 ({eigvals[0] / eigvals.sum():.0%} de la variance)", (-3.5, 3.5))
ax.plot([-4 * w1[0], 4 * w1[0]], [-4 * w1[1], 4 * w1[1]], color="tab:red", lw=1.5)
feet = np.outer(proj, w1)          # point projeté sur l'axe (le "pied" de la perpendiculaire)
shown = set()
for p, f, val in zip(Xc, feet, proj):
    ax.plot([p[0], f[0]], [p[1], f[1]], color="gray", ls=":", lw=1)
    ax.scatter(*f, color="tab:red", s=40, zorder=4)
    if round(val, 2) not in shown:          # essais 0/1 et 2/3 tombent au même endroit : une seule étiquette
        shown.add(round(val, 2))
        ax.annotate(f"{val:.2f}", f, textcoords="offset points", xytext=(-38, 4), color="tab:red", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
ax.scatter(Xc[:, 0], Xc[:, 1], s=60, color="tab:blue", zorder=3, label="essai (2 valeurs)")
ax.scatter([], [], color="tab:red", s=40, label="projeté (1 valeur)")
ax.legend(loc="lower right", fontsize=8)

plt.show()

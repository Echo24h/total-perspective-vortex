"""
Démo : comment fonctionne un filtre passe-bande 8–30 Hz.

On fabrique un faux signal dont on connaît exactement la composition :
    2 Hz  (onde lente, comme la dérive ou les mouvements des yeux)  → doit être SUPPRIMÉE
    10 Hz (rythme mu, ce qu'on veut garder)                         → doit SURVIVRE
    60 Hz (interférence du secteur)                                 → doit être SUPPRIMÉE
puis on le filtre avec exactement le même filtre que preprocess.py, et on regarde ce qui reste.

Lancer : python demos/filter_demo.py
"""

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import welch

SFREQ = 160.            # même fréquence d'échantillonnage que le dataset
L_FREQ, H_FREQ = 8., 30.

# --- 1. Fabriquer le signal -------------------------------------------------
t = np.arange(0, 10, 1 / SFREQ)              # 10 s → 1600 échantillons
slow = 3.0 * np.sin(2 * np.pi * 2 * t)       # 2 Hz, grande amplitude (comme la dérive dans un vrai EEG)
mu = 1.0 * np.sin(2 * np.pi * 10 * t)        # 10 Hz, le signal utile
mains = 0.8 * np.sin(2 * np.pi * 60 * t)     # 60 Hz, le secteur
signal = slow + mu + mains                   # ce que "mesurerait" l'électrode

# --- 2. Filtrer -------------------------------------------------------------
# Même réglage que raw.filter(8, 30, fir_design="firwin") dans preprocess.py,
# mais sur un simple tableau numpy (filter_data travaille sur des tableaux).
filtered = mne.filter.filter_data(signal, SFREQ, L_FREQ, H_FREQ, fir_design="firwin", verbose=False)

# Les coefficients du filtre : les "poids de la moyenne glissante pondérée".
h = mne.filter.create_filter(signal, SFREQ, L_FREQ, H_FREQ, fir_design="firwin", verbose=False)

# --- 3. Afficher ------------------------------------------------------------
plt.rcParams.update({"font.size": 9})
# layout="constrained" : matplotlib réorganise les marges quand la fenêtre change de taille (pas de chevauchement)
fig, axes = plt.subplots(3, 2, figsize=(12, 8.5), layout="constrained")
fig.suptitle("Filtre passe-bande 8–30 Hz : seule l'onde à 10 Hz doit survivre", fontsize=12)
view = (t >= 4) & (t < 6)                    # on zoome sur 2 s au milieu (loin des bords)

# (a) Les trois ingrédients séparés
ax = axes[0, 0]
ax.plot(t[view], slow[view], label="2 Hz (lente)")
ax.plot(t[view], mu[view], label="10 Hz (mu)")
ax.plot(t[view], mains[view], label="60 Hz (secteur)", alpha=0.7)
ax.set_title("(a) Les 3 ondes du signal")
ax.set_xlabel("temps (s)")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)   # légende à droite, hors des courbes

# (b) Avant / après filtrage, comparé à l'onde 10 Hz d'origine
ax = axes[1, 0]
ax.plot(t[view], signal[view], color="lightgray", label="signal brut (somme)")
ax.plot(t[view], mu[view], color="tab:orange", lw=4, alpha=0.4, label="10 Hz d'origine")
ax.plot(t[view], filtered[view], color="black", lw=1.2, label="après filtrage")
ax.set_title("(b) Après filtrage : il reste le 10 Hz")
ax.set_xlabel("temps (s)")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)

# (c) PSD avant / après : énergie par fréquence
f, psd_before = welch(signal, SFREQ, nperseg=512)
_, psd_after = welch(filtered, SFREQ, nperseg=512)
ax = axes[2, 0]
ax.semilogy(f, psd_before, color="gray", label="avant")
ax.semilogy(f, psd_after, color="black", label="après")
ax.axvspan(L_FREQ, H_FREQ, color="green", alpha=0.1, label="bande conservée")
ax.set_ylim(1e-8, None)
ax.set_title("(c) PSD : 2 et 60 Hz s'effondrent, 10 Hz reste")
ax.set_xlabel("fréquence (Hz)")
ax.set_ylabel("puissance (log)")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)

# (d) Les coefficients du filtre FIR = les poids de la moyenne glissante
ax = axes[0, 1]
lags = (np.arange(len(h)) - len(h) // 2) / SFREQ
ax.plot(lags, h, color="tab:purple")
ax.axvline(0, color="gray", lw=0.5)
ax.set_title(f"(d) Les {len(h)} coefficients du filtre ({len(h) / SFREQ:.2f} s)")
ax.set_xlabel("décalage (s) : passé ← 0 → futur")
ax.set_ylabel("poids")

# (e) Réponse en fréquence : combien chaque fréquence est conservée (gain)
freqs = np.fft.rfftfreq(8192, 1 / SFREQ)
gain = np.abs(np.fft.rfft(h, 8192))
ax = axes[1, 1]
ax.plot(freqs, gain, color="tab:purple")
ax.axvspan(L_FREQ, H_FREQ, color="green", alpha=0.1)
for fq, name in [(2, "2 Hz"), (10, "10 Hz"), (60, "60 Hz")]:
    ax.axvline(fq, color="gray", ls="--", lw=0.8)
    ax.text(fq + 1, 1.05, name, ha="left", fontsize=8)
ax.set_ylim(0, 1.15)
ax.set_title("(e) Gain : 1 = gardé, 0 = supprimé")
ax.set_xlabel("fréquence (Hz)")
ax.set_ylabel("gain")

# (f) Zoom sur les transitions : la coupure n'est pas nette
ax = axes[2, 1]
ax.plot(freqs, gain, color="tab:purple")
ax.axvspan(L_FREQ, H_FREQ, color="green", alpha=0.1)
ax.axhline(0.5, color="gray", ls=":", lw=0.8)
ax.set_xlim(0, 45)
ax.set_title("(f) Zoom sur les transitions (6→8 et 30→37,5 Hz)")
ax.set_xlabel("fréquence (Hz)")
ax.set_ylabel("gain")

plt.show()

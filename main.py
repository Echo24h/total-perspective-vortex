from pathlib import Path

import matplotlib.pyplot as plt
import mne
from mne.datasets import eegbci

DATA_DIR = Path(__file__).resolve().parent / "data"

# Le premier appel télécharge les fichiers dans ./data (quelques Mo par run)
paths = eegbci.load_data(subjects=4, runs=[4], path=DATA_DIR, update_path=False)   # sujet 4, run 4 = imaginé gauche/droite
print(paths)

raw = mne.io.read_raw_edf(paths[0], preload=True)

# Les métadonnées (raw.info)

# print(raw.info)
# print(raw.info["sfreq"])        # fréquence d'échantillonnage
# print(raw.ch_names)             # noms des électrodes
# print(raw.n_times, raw.times[-1])  # nombre d'échantillons, durée en secondes

# Les événements (raw.annotations)

# ann = raw.annotations
# print(ann)
# for onset, duration, desc in zip(ann.onset[:10], ann.duration[:10], ann.description[:10]):
#     print(f"{onset:7.2f}s  {duration:5.2f}s  {desc}")

# from collections import Counter
# print(Counter(ann.description))

# events, event_id = mne.events_from_annotations(raw)
# print(event_id)        # {'T0': 1, 'T1': 2, 'T2': 3}
# print(events[:10])     # [échantillon, 0, code]

# Visualisation

eegbci.standardize(raw)
raw.set_montage("standard_1005")

raw.plot(duration=10, n_channels=20, scalings="auto", block=True)
raw.plot_sensors(show_names=True)        # position des électrodes sur la tête
raw.compute_psd(fmax=60).plot()          # spectre : pic vers 10 Hz (mu/alpha), et 60 Hz si le secteur parasite
plt.show()                               # garde les fenêtres ouvertes jusqu'à leur fermeture

# Les questions à te poser avant de passer à la suite
# Combien d'essais T1 et T2 par run ? Les deux classes sont-elles équilibrées ?
# Combien de temps entre deux événements ? Ça te guidera pour choisir tmin/tmax des epochs.
# Est-ce que sfreq vaut 160 pour tous les sujets ? Teste par exemple 88, 92 et 100.
# Dans le spectre, où se trouve l'énergie ? Ça justifie le filtre 8–30 Hz.

# mne.set_log_level("WARNING")
# for s in range(1, 110):
#     r = mne.io.read_raw_edf(eegbci.load_data(subjects=s, runs=[4], path=DATA_DIR, update_path=False)[0])
#     if r.info["sfreq"] != 160:
#         print(s, r.info["sfreq"], r.times[-1])

# Fiche : MNE-Python

**MNE** est une bibliothèque Python open source pour analyser les signaux EEG et MEG. Elle lit les fichiers (EDF…), filtre les signaux, découpe les epochs et produit les visualisations courantes. Son module `mne.decoding` fournit des outils compatibles avec scikit-learn, dont un CSP.

Doc officielle : https://mne.tools

---

## Les objets principaux

```
fichier .edf ──read_raw_edf──▶ Raw ──events_from_annotations──▶ events
                                │                                  │
                                └──────────── mne.Epochs ◀─────────┘
                                                  │
                                         get_data() → X (numpy)
```

| Objet | Ce qu'il contient | Forme des données |
|---|---|---|
| `Raw` | l'enregistrement continu complet | `(n_canaux, n_temps)` |
| `Info` (`raw.info`) | les métadonnées : `sfreq`, noms des canaux, types, montage, filtres appliqués | – |
| `Annotations` (`raw.annotations`) | les événements sous forme de texte : `onset` (s), `duration` (s), `description` | – |
| `events` | les événements sous forme de tableau numpy | `(n_events, 3)` : `[échantillon, 0, code]` |
| `Epochs` | les fenêtres découpées autour de chaque événement | `(n_epochs, n_canaux, n_temps)` |
| `Evoked` | la moyenne des epochs d'une condition | `(n_canaux, n_temps)` |

---

## Charger les données

```python
from pathlib import Path
import mne
from mne.datasets import eegbci

DATA_DIR = Path(__file__).resolve().parent / "data"

# télécharge si besoin, puis renvoie la liste des chemins (un par run, dans l'ordre de `runs`)
paths = eegbci.load_data(subjects=4, runs=[4, 8, 12], path=DATA_DIR, update_path=False)

raw = mne.io.read_raw_edf(paths[0], preload=True)
```

- Mets toujours `path=DATA_DIR, update_path=False` : avec `True`, MNE enregistre ce chemin dans sa configuration globale (`~/.mne`), qui vaut pour tous tes projets.
- `preload=True` charge le signal en mémoire, ce qui est nécessaire pour filtrer ou rééchantillonner. Sans ce paramètre, MNE ne lit que l'en-tête et les annotations, ce qui est rapide quand on n'a besoin que des métadonnées.
- Plusieurs runs : `raw = mne.concatenate_raws([mne.io.read_raw_edf(p, preload=True) for p in paths])`

### Préparer les canaux (spécifique à EEGBCI)

```python
eegbci.standardize(raw)              # 'Fc5.' → 'FC5'
raw.set_montage("colin27_1005")      # position 3D des électrodes sur la tête (ex-"standard_1005", obsolète depuis MNE 1.13)
```

---

## Explorer

```python
raw.info                 # résumé des métadonnées
raw.info["sfreq"]        # fréquence d'échantillonnage (160.0)
raw.ch_names             # noms des canaux
raw.n_times              # nombre d'échantillons
raw.times[-1]            # durée en secondes
raw.get_data()           # tableau numpy (n_canaux, n_temps), EN VOLTS

raw.annotations          # <Annotations | 30 segments: T0 (15), T1 (8), T2 (7)>
```

---

## Visualiser

```python
raw.plot(duration=10, n_channels=20, scalings="auto", block=True)  # signal défilant
raw.plot_sensors(show_names=True)                                  # électrodes sur la tête
raw.compute_psd(fmax=60).plot()                                    # spectre de puissance
epochs.compute_psd().plot_topomap()                                # puissance par bande, sur la tête
mne.viz.plot_topomap(data, raw.info)                               # une valeur par canal sur la tête (ex. patterns CSP)
```

`raw.plot` utilise `mne-qt-browser` (avec PyQt6) s'il est installé, sinon matplotlib.

---

## Prétraiter

```python
raw.filter(8., 30., fir_design="firwin", skip_by_annotation="edge")  # passe-bande 8–30 Hz
raw.notch_filter(60.)                                                # coupe le 60 Hz du secteur (US)
raw.resample(160)                                                    # rééchantillonne
raw.pick("eeg")                                                      # ne garde que les canaux EEG
```

⚠️ **La plupart des méthodes modifient l'objet sur place** (et le renvoient aussi). Pour garder l'original :
```python
raw_filt = raw.copy().filter(8., 30.)
```

---

## Événements et epochs

```python
# annotations → tableau events ; on ne garde que T1 et T2 (T0 = repos, ignoré)
events, event_id = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2))

epochs = mne.Epochs(raw, events, event_id,
                    tmin=-1., tmax=4.,     # RELATIFS au début de chaque événement
                    baseline=None,         # pas de correction de ligne de base
                    preload=True)

X = epochs.copy().crop(0.5, 4.).get_data()  # (n_epochs, n_canaux, n_temps)
y = epochs.events[:, -1]                     # labels : 1 (T1) ou 2 (T2)
```

- La 1ʳᵉ colonne de `events` est un **numéro d'échantillon**, pas un temps : `temps = échantillon / sfreq`.
- `tmin` et `tmax` sont **relatifs** à l'onset : MNE découpe de `onset + tmin` à `onset + tmax`.
- Dans EEGBCI, une tâche dure 4,1 s. Au-delà de `tmax = 4.1`, on déborde sur le repos qui suit.

---

## Décodage (lien avec scikit-learn)

```python
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, ShuffleSplit
from mne.decoding import CSP

pipe = Pipeline([("csp", CSP(n_components=4, log=True)),
                 ("lda", LinearDiscriminantAnalysis())])
scores = cross_val_score(pipe, X, y, cv=ShuffleSplit(10, test_size=0.2, random_state=42))
```

`mne.decoding.CSP` sert de **référence** : le sujet demande d'écrire ton propre CSP (`BaseEstimator` + `TransformerMixin`) et de comparer ses scores à celui-ci.
⚠️ `mne-realtime` est **interdit** pour la partie prédiction en flux.

---

## Divers

```python
mne.set_log_level("WARNING")   # supprime les messages "Extracting EDF..."
mne.sys_info()                 # versions installées (utile pour déboguer)
```

### Les unités
| Grandeur | Unité MNE |
|---|---|
| tension EEG | **volts** (×1e6 pour obtenir des µV) |
| temps | secondes |
| fréquence | Hz |

---

## À retenir pour la soutenance

- Raw (continu) → events (où se trouvent les essais) → Epochs (fenêtres découpées) → `X` numpy pour sklearn.
- Les annotations sont en secondes, les events en échantillons.
- `tmin` et `tmax` sont relatifs au début de l'événement.
- MNE travaille en volts et modifie les objets sur place (utiliser `.copy()`).

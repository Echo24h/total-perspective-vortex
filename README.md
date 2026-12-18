# total-perspective-vortex

Processed high-dimensional data using Python tools and designed an EEG-based brain-computer interface.

From an EEG recording, the program predicts which movement a person was performing or imagining
(for example left fist vs right fist). Pipeline: band-pass filter (8–30 Hz) → epochs → hand-written
CSP (dimensionality reduction) → LDA (classification), wrapped in a scikit-learn `Pipeline`.

## Dataset

**EEG Motor Movement/Imagery Dataset** (EEGBCI), PhysioNet:
<https://physionet.org/content/eegmmidb/1.0.0/>

- 109 subjects, 14 runs each (one `.edf` file per run, about 2 minutes)
- 64 EEG channels, sampled at 160 Hz (subjects 88, 92 and 100: 128 Hz, resampled to 160 Hz)
- Each run alternates rest (`T0`) and one of two cues (`T1` / `T2`), about 15 trials per run
- Recorded with BCI2000: Schalk et al., *BCI2000: a general-purpose brain-computer interface (BCI) system*,
  IEEE Trans. Biomed. Eng., 2004

The meaning of `T1` / `T2` depends on the run (same protocol for every subject):

| Runs      | Task                                  | T1         | T2          |
|-----------|---------------------------------------|------------|-------------|
| 1, 2      | baseline, eyes open / eyes closed     | –          | –           |
| 3, 7, 11  | motor **execution**: left vs right    | left fist  | right fist  |
| 4, 8, 12  | motor **imagery**: left vs right      | left fist  | right fist  |
| 5, 9, 13  | motor **execution**: fists vs feet    | both fists | both feet   |
| 6, 10, 14 | motor **imagery**: fists vs feet      | both fists | both feet   |

This table is also in MNE's documentation: `help(mne.datasets.eegbci.load_data)`.

The data is downloaded automatically by MNE into `./data/` on first use (not versioned, see `.gitignore`).

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python preprocess.py        # raw vs filtered signal and PSD, T1 / T2 power on C3 / C4
python pca.py               # check: hand-written PCA matches scikit-learn
python csp.py               # compare the hand-written CSP with MNE's CSP (subjects 1–10)
python mybci.py             # evaluate the pipeline
```

## Files

| File            | Content                                                                 |
|-----------------|-------------------------------------------------------------------------|
| `preprocess.py` | loading, concatenation, 8–30 Hz filtering, epochs, visualisations      |
| `pca.py`        | `MyPCA`: hand-written PCA (warm-up)                                     |
| `csp.py`        | `MyCSP`: hand-written Common Spatial Patterns                           |
| `mybci.py`      | main program: experiments, train / test split, evaluation              |
| `demos/`        | teaching demos (filter, PCA, CSP patterns on the scalp)                 |
| `docs/`         | cheat sheets (EDF, MNE, scikit-learn)                                   |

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
```

Main program, one model per subject:

```bash
python mybci.py 4 14 train     # subject 4, test run 14: train on the other runs of its group (6, 10),
                               # print cross-validation scores, save models/S004_R14.joblib
python mybci.py 4 14 predict   # load that model, classify the 15 trials of run 14 one by one
python mybci.py                # full mode: 6 experiments x 109 subjects, mean accuracy
python mybci.py -h             # help
```

`train` and `predict` take any run from 3 to 14: the run given is the test run, the other two runs of
the same group (same meaning of `T1` / `T2`) are the training runs. Models are written to `./models/`
(not versioned).

Example (`predict`):

```
epoch nb: [prediction] [truth] equal?
epoch 00: [1] [1] True   (6.6 ms)
epoch 01: [2] [2] True   (0.8 ms)
...
Accuracy: 0.6667
```

## Results

Full mode (`python mybci.py`): for each subject, a new model is trained on the training runs and scored
on the test runs, never seen during training.

| Exp. | Task                                   | Train runs   | Test runs | Accuracy   |
|------|----------------------------------------|--------------|-----------|------------|
| 0    | execution, left / right                | 3, 7         | 11        | 0.6283     |
| 1    | imagery, left / right                  | 4, 8         | 12        | 0.6092     |
| 2    | execution, fists / feet                | 5, 9         | 13        | 0.7813     |
| 3    | imagery, fists / feet                  | 6, 10        | 14        | 0.6982     |
| 4    | left / right (execution + imagery)     | 3, 7, 4, 8   | 11, 12    | 0.6495     |
| 5    | fists / feet (execution + imagery)     | 5, 9, 6, 10  | 13, 14    | 0.7384     |
|      | **Mean of the 6 experiments**          |              |           | **0.6842** |

Prediction time: under 10 ms per trial (the subject requires under 2 s).

## Files

| File            | Content                                                                 |
|-----------------|-------------------------------------------------------------------------|
| `preprocess.py` | loading, concatenation, 8–30 Hz filtering, epochs, visualisations      |
| `pca.py`        | `MyPCA`: hand-written PCA (warm-up)                                     |
| `csp.py`        | `MyCSP`: hand-written Common Spatial Patterns                           |
| `mybci.py`      | main program: train / predict / full modes, train / test split          |
| `demos/`        | teaching demos (filter, PCA, CSP patterns on the scalp)                 |
| `docs/`         | cheat sheets (EDF, MNE, scikit-learn)                                   |

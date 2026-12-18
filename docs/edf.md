# Fiche : le format EDF

**EDF** (*European Data Format*) est un format créé en 1992 pour stocker des signaux physiologiques (EEG, ECG, sommeil…). C'est le standard le plus répandu dans le domaine de l'EEG.
**EDF+** (2003) ajoute un canal d'**annotations** (événements, commentaires).

---

## Structure d'un fichier

```
┌──────────────────────────────────────────┐
│ En-tête général (256 octets, texte)      │  qui, quand, combien de signaux
├──────────────────────────────────────────┤
│ En-tête par signal (256 octets × ns)     │  nom, unité, échelle, nb d'échantillons
├──────────────────────────────────────────┤
│ Données : N blocs ("data records")       │  entiers binaires 16 bits
│   bloc 0 : durée d du bloc, tous signaux │
│   bloc 1 : ...                           │
└──────────────────────────────────────────┘
```

- **L'en-tête** est du texte ASCII avec des champs de **taille fixe**, dans un ordre fixe.
- **Les données** sont des entiers signés sur **16 bits**, en petit-boutiste (*little-endian*). Elles sont découpées en blocs de durée fixe : à l'intérieur de chaque bloc, on trouve les échantillons du signal 1, puis ceux du signal 2, etc.

### En-tête général (256 octets)

| Octets | Champ | Exemple (S004R04) |
|---|---|---|
| 0–7 | version | `0` |
| 8–87 | identification du patient | `X X X X` (anonymisé) |
| 88–167 | identification de l'enregistrement | `Startdate 12-AUG-2009 X X BCI2000` |
| 168–175 | date de début | `12.08.09` |
| 176–183 | heure de début | `16.15.00` |
| 184–191 | taille de l'en-tête en octets | `16896` = 256 + 65 × 256 |
| 192–235 | réservé (type EDF+) | `EDF+C` (C = continu) |
| 236–243 | nombre de blocs | `123` |
| 244–251 | durée d'un bloc (s) | `1` |
| 252–255 | nombre de signaux (ns) | `65` |

### En-tête par signal (256 octets par signal, champ par champ pour tous les signaux)

| Taille | Champ | Exemple |
|---|---|---|
| 16 | nom (label) | `Fc5.` … `EDF Annotations` |
| 80 | type de capteur | |
| 8 | unité physique | `uV` |
| 8 | minimum physique | `-8092` |
| 8 | maximum physique | `8092` |
| 8 | minimum numérique | `-8092` |
| 8 | maximum numérique | `8092` |
| 80 | préfiltrage | |
| 8 | échantillons par bloc | `160` (EEG), `80` (annotations) |
| 32 | réservé | |

Les champs ne sont pas regroupés signal par signal. L'en-tête liste les 65 noms, puis les 65 types de capteur, puis les 65 unités, etc.

---

## Des entiers aux valeurs physiques

Les données sont stockées sous forme d'**entiers bruts**. L'en-tête de chaque signal indique comment les convertir en grandeur physique :

```
valeur_physique = (entier − dig_min) × (phys_max − phys_min) / (dig_max − dig_min) + phys_min
```

Dans EEGBCI, les bornes physiques et numériques sont égales, donc **un entier vaut un µV**.
MNE fait cette conversion pour toi et renvoie des valeurs **en volts** (`raw.get_data()` donne des valeurs de l'ordre de 1e-5).

**La fréquence d'échantillonnage** se déduit de l'en-tête :
```
sfreq = échantillons par bloc / durée d'un bloc   →   160 / 1 s = 160 Hz
```

---

## Le canal d'annotations (EDF+)

Le dernier signal, `EDF Annotations`, n'est pas une mesure. Il contient du **texte encodé** (TAL, *Time-stamped Annotation Lists*) avec, pour chaque événement :
`+onset` `durée` `description`

C'est de là que MNE tire `raw.annotations`, avec les événements T0, T1 et T2.

---

## Le dataset EEGBCI (PhysioNet)

Source : <https://physionet.org/content/eegmmidb/1.0.0/> (Schalk et al., 2004, enregistré avec BCI2000).
Le sens des runs est aussi dans `help(mne.datasets.eegbci.load_data)`.


- 109 sujets × 14 runs, un fichier `.edf` par run : `S<sujet>R<run>.edf` (ex. `S004R04.edf`)
- 64 canaux EEG + 1 canal d'annotations
- 160 Hz (sauf quelques sujets à 128 Hz : 88, 92, 100)
- Les noms des canaux font 4 caractères, complétés par des points (`Fc5.`). `eegbci.standardize(raw)` les renomme (`FC5`) pour que MNE puisse les placer sur la tête avec `set_montage`.

**Vérification de la taille** de `S004R04.edf` :
```
123 blocs × (64 × 160 + 80) échantillons × 2 octets + 16 896 octets d'en-tête = 2 555 616 octets
```

---

## Pourquoi pas un CSV ?

| | EDF | CSV |
|---|---|---|
| Taille d'un run | **2,5 Mo** (2 octets par valeur) | environ 7 à 19 Mo (5 à 15 caractères par valeur) |
| Lecture | copie d'octets, accès direct à n'importe quel bloc | parsing texte de 1,26 million de valeurs |
| Métadonnées | fréquence d'échantillonnage, unités, échelle, patient, annotations | aucune place standard |
| Interopérabilité | lu par MNE, EEGLAB, les appareils médicaux… | il faut une convention maison |

**Le compromis** : avec 16 bits, il n'y a que 65 536 niveaux possibles, ce qui entraîne une légère perte de précision (un pas de 1 µV, sans importance face au bruit de l'EEG). La variante **BDF** utilise 24 bits.

---

## EDF et DICOM

Les deux formats suivent la même philosophie : **métadonnées et données binaires dans un seul fichier, selon un standard partagé**.

| | EDF | DICOM |
|---|---|---|
| Contenu | signaux | images (et signaux via le module *Waveform*) |
| En-tête | champs de **taille fixe**, dans un ordre fixe | **tags** `(groupe, élément)` typés, extensibles, imbriqués |
| Conversion vers les valeurs physiques | `phys_min/max` et `dig_min/max` | `RescaleSlope` / `RescaleIntercept` |
| Portée | format de fichier uniquement | format de fichier + protocole réseau + hiérarchie Patient → Étude → Série → Instance |
| Granularité | un fichier = un enregistrement complet | un fichier = souvent une image ou une coupe |

En recherche, **BIDS** (une arborescence de dossiers et de fichiers JSON autour de fichiers EDF ou BDF) joue un rôle d'organisation comparable à la hiérarchie DICOM.

# Fiche : scikit-learn (sklearn)

**scikit-learn** est la bibliothèque Python de machine learning la plus utilisée. Tous ses objets suivent **la même interface** (`fit`, `transform`, `predict`), ce qui permet de les enchaîner et de les évaluer de la même façon.

Doc officielle : https://scikit-learn.org

---

## Le vocabulaire

| Terme | Sens | Dans le projet |
|---|---|---|
| **exemple** (*sample*) | une observation | une epoch (un essai) |
| **feature** | une valeur décrivant un exemple | la puissance d'un filtre CSP |
| **`X`** | les données | `(n_essais, n_canaux, n_temps)`, puis `(n_essais, 4)` après le CSP |
| **`y`** | les réponses attendues (labels) | `1` (T1) ou `2` (T2) |
| **classe** | une catégorie à prédire | T1 / T2 → classification **binaire** |
| **estimateur** | tout objet sklearn qui apprend (`fit`) | CSP, LDA, Pipeline |
| **entraînement** (*train*) | les données sur lesquelles le modèle apprend | environ 80 % des essais |
| **test** | les données jamais vues, sur lesquelles on mesure le score | environ 20 % des essais |

En général, sklearn attend un `X` à **2 dimensions** `(n_exemples, n_features)`. Le CSP de MNE accepte un `X` à 3 dimensions et le ramène à 2 dimensions pour la LDA.

---

## Les trois verbes

| Méthode | Rôle | Analogie |
|---|---|---|
| **`fit(X, y)`** | **apprendre** à partir d'exemples étiquetés ; renvoie `self` | réviser avec les corrigés |
| **`transform(X)`** | **transformer** les données avec ce qui a été appris | reformuler l'exercice |
| **`predict(X)`** | **deviner** la classe de nouveaux exemples | passer l'examen |
| `fit_transform(X, y)` | `fit` puis `transform` en une fois | |
| `score(X, y)` | `predict`, puis comparaison avec `y` (accuracy pour un classifieur) | noter l'examen |

**Deux familles d'estimateurs**
- **Transformateur** (`fit` + `transform`) : modifie ou réduit les données. Exemples : `PCA`, `StandardScaler`, **`CSP`**.
- **Classifieur** (`fit` + `predict`) : produit une décision. Exemples : **`LinearDiscriminantAnalysis`**, `LogisticRegression`, `SVC`.

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)        # apprend
y_pred = lda.predict(X_test)     # prédit
acc = lda.score(X_test, y_test)  # proportion de bonnes réponses
```

---

## Le Pipeline

Il enchaîne plusieurs étapes et se comporte comme **un seul estimateur**.

```python
from sklearn.pipeline import Pipeline
from mne.decoding import CSP

pipe = Pipeline([("csp", CSP(n_components=4, log=True)),
                 ("lda", LinearDiscriminantAnalysis())])
```

```
pipe.fit(X, y)     =   csp.fit(X, y) → csp.transform(X) → lda.fit(features, y)
pipe.predict(X)    =                   csp.transform(X) → lda.predict(features)
```

- Toutes les étapes sauf la dernière doivent être des **transformateurs**.
- On accède à une étape avec `pipe.named_steps["csp"]` ou `pipe["csp"]`.
- **Intérêt principal** : tout s'entraîne d'un bloc. Pendant la validation croisée, chaque étape ne voit **que les données d'entraînement** (voir la section « Fuite de données »).

---

## Évaluer un modèle

### Séparer entraînement et test

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

On ne mesure **jamais** un score sur des données qui ont servi à l'entraînement : le modèle peut les avoir apprises par cœur (c'est le **surapprentissage**, *overfitting*).

### Validation croisée

Un seul découpage, c'est trop instable avec 45 essais (9 essais de test, donc des scores par pas de 11 %). On répète le découpage plusieurs fois et on fait la moyenne :

```python
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score

cv = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=42)
scores = cross_val_score(pipe, X, y, cv=cv)   # 10 scores, un par découpage
print(scores.mean())
```

Pour chaque découpage, `cross_val_score` fait : **copie neuve du pipeline → `fit` sur le train → `score` sur le test**.

### Les découpeurs (`cv`)

| Découpeur | Principe | Remarque |
|---|---|---|
| `KFold(n_splits=5)` | 5 parts ; chacune sert une fois de test | chaque exemple est testé exactement une fois |
| `StratifiedKFold(n_splits=5, shuffle=True)` | pareil, en gardant la proportion des classes | bon choix par défaut en classification |
| `ShuffleSplit(n_splits=10, test_size=0.2)` | 10 tirages aléatoires train / test | un exemple peut être testé plusieurs fois ou jamais |
| `StratifiedShuffleSplit(...)` | pareil, en gardant la proportion des classes | **celui du projet** |

- **Stratified** : chaque découpage garde la proportion T1/T2 de départ.
- **`random_state=42`** : fixe le hasard, pour obtenir les mêmes découpages à chaque lancement et des résultats comparables.

### Les métriques

- **Accuracy** = bonnes réponses / total. C'est la métrique par défaut d'un classifieur, et celle demandée par le sujet.
- **Le niveau du hasard** : avec 2 classes équilibrées, il est d'environ 50 %. Un score doit se comparer à ce niveau, pas à 0.

---

## ⚠️ La fuite de données (*data leakage*)

Il y a fuite quand une information sur les données **de test** est utilisée pendant **l'entraînement**. Le score obtenu est alors **trop optimiste** et ne reflète pas ce qui se passerait sur des données vraiment nouvelles.

Exemple typique : appliquer un `fit` (normalisation, PCA, CSP…) sur **toutes** les données **avant** de les découper.

**La règle** : tout ce qui apprend (tout ce qui a un `fit`) doit se trouver **dans le Pipeline**, pour être réentraîné à chaque découpage, uniquement sur la partie entraînement.

---

## Écrire son propre transformateur (phase 4)

Le sujet impose d'hériter de `BaseEstimator` et `TransformerMixin` :

```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class MyCSP(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=4):
        self.n_components = n_components   # uniquement stocker les paramètres, sans calcul

    def fit(self, X, y):
        # ... calculs ...
        self.filters_ = ...                # ce qui est appris se termine par _
        return self                        # obligatoire : permet pipe.fit(...).predict(...)

    def transform(self, X):
        # utilise self.filters_ ; ne doit PAS dépendre de y
        return features                    # (n_exemples, n_components)
```

Les conventions sklearn, qui sont **importantes** pour que `cross_val_score` fonctionne :
- **`__init__`** ne fait **que** stocker les paramètres, avec **le même nom** que l'argument. `BaseEstimator` s'en sert pour `get_params()` et `clone()`, et `cross_val_score` **clone** le pipeline à chaque découpage.
- **Les attributs appris** se terminent par `_` (`filters_`, `classes_`…) et sont créés dans `fit`, jamais dans `__init__`.
- **`fit` renvoie `self`.**
- **`TransformerMixin`** fournit `fit_transform` automatiquement.
- **`BaseEstimator`** fournit `get_params` / `set_params` et un affichage lisible.

---

## Sauvegarder et recharger un modèle (phase 5)

```python
import joblib
joblib.dump(pipe, "model.joblib")     # après pipe.fit(...)
pipe = joblib.load("model.joblib")    # dans le script de prédiction, sans réentraîner
```

---

## La LDA en bref

*Linear Discriminant Analysis* : un classifieur **linéaire**. Il trace une frontière (un plan) entre les classes dans l'espace des features.
- Il est **simple et rapide**, et a peu de paramètres, donc peu de risque de surapprentissage.
- Il est très utilisé en BCI après un CSP : les log-puissances CSP ont des distributions proches de gaussiennes, ce qui correspond à l'hypothèse de la LDA.
- Alternatives à tester en phase 6 : `LogisticRegression`, `SVC(kernel="linear")`.

---

## À retenir pour la soutenance

- Interface commune : `fit` (apprendre), `transform` (transformer), `predict` (prédire).
- Pipeline = une chaîne de transformateurs suivie d'un classifieur, qui se comporte comme un seul estimateur.
- `cross_val_score` réentraîne le pipeline à chaque découpage et ne le note que sur des données jamais vues.
- Tout ce qui apprend doit être dans le pipeline, sinon il y a fuite de données et le score est trop optimiste.
- Transformateur maison : `__init__` stocke les paramètres, `fit` apprend des attributs en `_` et renvoie `self`, `transform` n'utilise pas `y`.

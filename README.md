# Intel Image Classifier — Pipeline Spark + Keras + Streamlit

Classification d'images du dataset Intel Image Classification (6 classes : Buildings, Forest, Glacier, Mountain, Sea, Street) via un pipeline en 5 étapes : prétraitement Spark → enrichissement des features → entraînement Keras → export ONNX → inférence Spark → dashboard Streamlit.

---

## Architecture

```
Images brutes (seg_train / seg_test / seg_pred)
        │
        ▼
[1] Pretraitement.scala   →  parquet v1  (features pixels + label)
        │
        ▼
[2] AddFeatures.scala     →  parquet v2  (+ mean_r, mean_g, mean_b, contrast)
        │
        ▼
[3] train_model.ipynb     →  models/*.h5  (MLP / CNN / CNN_Stats)
        │
        ▼
[4] convert_model.py      →  models/intel_model_cnn.onnx
        │
        ▼
[5] PredictService.scala  →  predictions_parquet/
        │
        ▼
[6] app.py (Streamlit)    →  Dashboard de visualisation
```

---

## Prérequis

| Outil | Version recommandée |
|---|---|
| Java | 11 ou 17 |
| Scala / SBT | SBT >= 1.9 |
| Python | 3.10+ |
| TensorFlow / Keras | 2.x |

### Dataset

Télécharger le dataset [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) et le placer dans :

```
C:/datasets/intel_dataset/
├── seg_train/
│   ├── buildings/
│   ├── forest/
│   ├── glacier/
│   ├── mountain/
│   ├── sea/
│   └── street/
├── seg_test/
│   └── (mêmes sous-dossiers)
└── seg_pred/
    └── seg_pred/   ← images à plat, sans label
```

> Les chemins sont configurables dans `scala/config.properties`.

---

## Configuration

Editer `scala/config.properties` avant de lancer quoi que ce soit :

```properties
path.train.in=file:///C:/datasets/intel_dataset/seg_train
path.test.in=file:///C:/datasets/intel_dataset/seg_test
path.val.in=file:///C:/datasets/intel_dataset/seg_pred/seg_pred

path.train.out=../data/model_input/train_ready_parquet_v1
path.test.out=../data/model_input/test_ready_parquet_v1

path.train.out.features=../data/model_input/train_ready_parquet_v2
path.test.out.features=../data/model_input/test_ready_parquet_v2

path.model.onnx=../python/models/intel_model_cnn.onnx
path.predictions.out=../data/model_input/predictions_parquet
```

---

## Etapes de lancement

### 1. Installation Python

```bash
cd python
pip install -r requirements.txt
```

### 2. Prétraitement — Parquet v1

Lit les images brutes, les redimensionne en 150×150, encode les labels et écrit le parquet v1.

```bash
cd scala
sbt "runMain com.ml.microservices.Pretraitement"
```

Produit : `data/model_input/train_ready_parquet_v1/` et `test_ready_parquet_v1/`

---

### 3. Enrichissement des features — Parquet v2

Ajoute les statistiques couleur (`mean_r`, `mean_g`, `mean_b`, `contrast`) au parquet v1.

```bash
cd scala
sbt "runMain com.ml.microservices.AddFeatures"
```

Produit : `data/model_input/train_ready_parquet_v2/` et `test_ready_parquet_v2/`

---

### 4. Entraînement des modèles

Ouvrir et exécuter toutes les cellules du notebook :

```bash
cd python
jupyter notebook train_model.ipynb
```

Quatre modèles sont entraînés :

| Modèle | Entrée |
|---|---|
| MLP | pixels uniquement |
| CNN | pixels uniquement |
| CNN_Stats | pixels + mean_r/g/b/contrast (v2) |

Produit : `python/models/intel_model_*.h5`

---

### 5. Conversion ONNX

Convertit `intel_model_cnn.h5` en ONNX pour l'inférence Spark.  
Pour utiliser un autre modèle, modifier `H5_PATH` dans `convert_model.py`.

```bash
cd python
python convert_model.py
```

Produit : `python/models/intel_model_cnn.onnx`

---

### 6. Inférence Spark

Charge le modèle ONNX et classe les images de `seg_test` (évaluation avec accuracy) et `seg_pred` (prédiction sans label).

```bash
cd scala
sbt "runMain com.ml.microservices.PredictService"
```

Produit : `data/model_input/predictions_parquet/` et `data/model_input/label_mapping.json`

---

### 7. Dashboard Streamlit

```bash
cd python
streamlit run app.py
```

Ouvre automatiquement [http://localhost:8501](http://localhost:8501).

---

## Structure du projet

```
spark-scala-project/
├── scala/
│   ├── build.sbt
│   ├── config.properties
│   └── src/main/scala/com/ml/microservices/
│       ├── Pretraitement.scala      # Etape 1 : pixels → parquet v1
│       ├── AddFeatures.scala        # Etape 2 : parquet v1 → parquet v2
│       ├── PredictService.scala     # Etape 5 : inférence ONNX
│       ├── OnnxInferenceRunner.scala
│       └── ImageUtils.scala
├── python/
│   ├── train_model.ipynb            # Etape 3 : entraînement Keras
│   ├── convert_model.py             # Etape 4 : export ONNX
│   ├── app.py                       # Etape 6 : dashboard Streamlit
│   ├── requirements.txt
│   └── models/                      # .h5 et .onnx générés
└── data/
    └── model_input/
        ├── train_ready_parquet_v1/
        ├── test_ready_parquet_v1/
        ├── train_ready_parquet_v2/
        ├── test_ready_parquet_v2/
        ├── predictions_parquet/
        └── label_mapping.json
```

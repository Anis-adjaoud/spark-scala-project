"""
convert_model.py

Convertit le modèle Keras (.h5) en format ONNX pour être utilisé
par MicroService3 (Spark + ONNX Runtime Java).
"""

import os
import sys
import shutil
import subprocess
import onnx
import tensorflow as tf

# ── Configuration ─────────────────────────────────────────────────────────────
MODELS_DIR      = os.path.join(os.path.dirname(__file__), "models")
H5_PATH         = os.path.join(MODELS_DIR, "intel_model_cnn.h5")
SAVED_MODEL_DIR = os.path.join(MODELS_DIR, "intel_model_cnn_savedmodel")
ONNX_PATH       = os.path.join(MODELS_DIR, "intel_model_cnn.onnx")


def convert(h5_path: str, saved_model_dir: str, onnx_path: str) -> None:
    # ── 1. Charger le .h5 et exporter en SavedModel ───────────────────────────
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Modèle introuvable : {h5_path}")

    print(f"[1/3] Chargement du modèle Keras : {h5_path}")
    model = tf.keras.models.load_model(h5_path)
    model.summary()

    if os.path.exists(saved_model_dir):
        shutil.rmtree(saved_model_dir)

    print(f"\n[2/3] Export SavedModel → {saved_model_dir}")
    model.export(saved_model_dir)

    # ── 2. Convertir SavedModel → ONNX via la CLI tf2onnx ────────────────────
    print(f"\n[3/3] Conversion SavedModel → ONNX (opset 13)…")
    cmd = [
        sys.executable, "-m", "tf2onnx.convert",
        "--saved-model", saved_model_dir,
        "--output",      onnx_path,
        "--opset",       "13",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("tf2onnx a échoué — voir stderr ci-dessus.")

    # ── 3. Vérification et affichage des I/O ─────────────────────────────────
    print("Vérification du modèle ONNX…")
    onnx.checker.check_model(onnx_path)

    loaded  = onnx.load(onnx_path)
    inputs  = [i.name for i in loaded.graph.input]
    outputs = [o.name for o in loaded.graph.output]
    print(f"\n  Inputs  : {inputs}")
    print(f"  Outputs : {outputs}")
    print(f"\nModèle ONNX sauvegardé : {onnx_path}")
    print("Pensez à reporter le nom d'input dans OnnxInferenceRunner si différent de 'input'.")


if __name__ == "__main__":
    convert(H5_PATH, SAVED_MODEL_DIR, ONNX_PATH)

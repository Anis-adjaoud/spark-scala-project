import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Configuration de la page
st.set_page_config(page_title="Intel Image Classifier", layout="wide")
st.title("🖼️ Classification d'Images avec Spark & Deep Learning")

# 1. Chargement du modèle (Modifier le chemin vers ton modèle .h5)
@st.cache_resource
def load_trained_model():
    model_path = "models/intel_model_cnn.h5" 
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

model = load_trained_model()
class_names = ['mountain', 'glacier', 'street', 'sea', 'forest','buildings']

# 2. Barre latérale : Statistiques
st.sidebar.header("Statistiques du Modèle")
if model:
    st.sidebar.success("Modèle chargé avec succès")
else:
    st.sidebar.warning("Modèle introuvable. Affichez les prédictions par défaut.")

# 3. Zone de Drop d'images
uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Affichage de l'image
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption='Image téléchargée', use_column_width=True)

    # Prétraitement (doit être identique à ton Scala : 64x64)
    img_resized = image.resize((150, 150))
    img_array = np.array(img_resized) / 255.0  # Normalisation
    img_array = np.expand_dims(img_array, axis=0) # Batch size de 1

    # 4. Prédiction
    if model:
        prediction = model.predict(img_array)
        score = tf.nn.softmax(prediction[0])
        label_idx = np.argmax(score)
        conf = 100 * np.max(score)

        with col2:
            st.subheader(f"Résultat : **{class_names[label_idx]}**")
            st.metric("Confiance", f"{conf:.2f}%")
            st.bar_chart(score.numpy())
    else:
        st.error("Veuillez placer le fichier 'intel_image_model.h5' dans le dossier.")
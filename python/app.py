"""
app.py  —  Interface Streamlit
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.metrics import confusion_matrix

# ── Configuration ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intel Image Classifier — Résultats",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR         = os.path.join(os.path.dirname(__file__), "..", "data", "model_input")
PREDICTIONS_PATH = os.path.join(DATA_DIR, "predictions_parquet")
MAPPING_PATH     = os.path.join(DATA_DIR, "label_mapping.json")

# ── Chargement du mapping label (produit par MicroService3) ──────────────────
@st.cache_data
def load_label_mapping(path: str) -> list[str]:
    """Retourne la liste ordonnée des classes (index 0 = classe la plus fréquente)."""
    if os.path.exists(path):
        with open(path, "r") as f:
            mapping = json.load(f)
        # mapping = {"0": "buildings", "1": "forest", ...}
        return [mapping[str(i)] for i in range(len(mapping))]
    # Fallback alphabétique si le fichier n'existe pas encore
    return ["buildings", "forest", "glacier", "mountain", "sea", "street"]

CLASSES      = load_label_mapping(MAPPING_PATH)
CLASS_COLORS = px.colors.qualitative.Set2[:len(CLASSES)]

# ── Chargement des prédictions ─────────────────────────────────────────────────
@st.cache_data(show_spinner="Chargement des prédictions…")
def load_predictions(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (df_test, df_pred) séparés par la colonne source."""
    if not os.path.exists(path):
        return pd.DataFrame(), pd.DataFrame()

    df = pd.read_parquet(path)
    cols = ["filename", "path_norm", "label_txt", "predicted_label", "confidence", "source"]
    if "probabilities" in df.columns:
        cols.append("probabilities")
    df = df[[c for c in cols if c in df.columns]]
    df["confidence_pct"] = (df["confidence"] * 100).round(2)

    # Séparer les deux sources
    df_test = df[df["source"] == "test"].copy() if "source" in df.columns else df.copy()
    df_pred = df[df["source"] == "pred"].copy() if "source" in df.columns else pd.DataFrame()

    # correct uniquement pour le jeu de test (label connu)
    df_test["correct"] = df_test["label_txt"] == df_test["predicted_label"]

    return df_test, df_pred


df_test, df_pred = load_predictions(PREDICTIONS_PATH)

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("Statistiques Globales")

if df_test.empty and df_pred.empty:
    st.sidebar.error(
        "Aucune prédiction trouvée.\n\n"
        "Lancez d'abord **MicroService3** (Spark) pour générer le Parquet."
    )
    st.title("Intel Image Classifier — en attente des prédictions")
    st.info("Exécutez MicroService3 depuis SBT, puis relancez l'app.")
    st.stop()

if not df_test.empty:
    total   = len(df_test)
    correct = df_test["correct"].sum()
    acc     = correct / total * 100
    st.sidebar.metric("Images test classifiées", f"{total:,}")
    st.sidebar.metric("Accuracy globale (test)", f"{acc:.2f}%")
    st.sidebar.metric("Correctes",               f"{correct:,}")
    st.sidebar.metric("Erreurs",                 f"{total - correct:,}")

if not df_pred.empty:
    st.sidebar.divider()
    st.sidebar.metric("Images seg_pred (inconnues)", f"{len(df_pred):,}")

st.sidebar.divider()
st.sidebar.subheader("Accuracy par classe (test)")
for cls in CLASSES:
    sub = df_test[df_test["label_txt"] == cls]
    if len(sub) > 0:
        acc_cls = sub["correct"].mean() * 100
        st.sidebar.progress(int(acc_cls), text=f"{cls}  {acc_cls:.1f}%")

# ── Titre ──────────────────────────────────────────────────────────────────────
st.title("Intel Image Classifier — Résultats MicroService3")
st.caption(
    "Toutes les prédictions ont été effectuées par **MicroService3** "
    "(Spark + ONNX Runtime). Cette interface est en lecture seule."
)

# ── Onglets ────────────────────────────────────────────────────────────────────
tab_stats, tab_pred, tab_gallery, tab_search = st.tabs([
    "📊 Statistiques (test)",
    "🔮 Prédictions (seg_pred)",
    "🖼️ Galerie",
    "🔍 Rechercher une image",
])

# ─────────────────────────────────────────────────────────────────────────────
# Onglet 1 — Statistiques sur le jeu de test (labels connus)
# ─────────────────────────────────────────────────────────────────────────────
with tab_stats:
    if df_test.empty:
        st.info("Aucune donnée de test disponible.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            dist_true = (
                df_test.groupby("label_txt").size()
                .reset_index(name="count")
                .rename(columns={"label_txt": "classe"})
            )
            fig_pie = px.pie(
                dist_true, names="classe", values="count",
                title="Distribution des vraies classes (test)",
                color_discrete_sequence=CLASS_COLORS,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            dist_comp = (
                df_test.groupby(["label_txt", "predicted_label"]).size()
                .reset_index(name="count")
            )
            fig_bar = px.bar(
                dist_comp,
                x="label_txt", y="count", color="predicted_label",
                barmode="group",
                title="Vraie classe vs Classe prédite",
                labels={"label_txt": "Vraie classe", "count": "Nombre", "predicted_label": "Prédite"},
                color_discrete_sequence=CLASS_COLORS,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Matrice de confusion — uniquement les classes présentes dans le test
        st.subheader("Matrice de confusion")
        all_labels = sorted(df_test["label_txt"].unique())
        cm = confusion_matrix(df_test["label_txt"], df_test["predicted_label"], labels=all_labels)
        fig_cm = ff.create_annotated_heatmap(
            z=cm, x=all_labels, y=all_labels,
            colorscale="Blues", showscale=True,
        )
        fig_cm.update_layout(
            xaxis_title="Classe prédite",
            yaxis_title="Vraie classe",
            yaxis_autorange="reversed",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        # Distribution de la confiance
        st.subheader("Distribution de la confiance")
        fig_conf = px.histogram(
            df_test, x="confidence_pct", color="correct",
            nbins=40,
            labels={"confidence_pct": "Confiance (%)", "correct": "Correct"},
            color_discrete_map={True: "#2ecc71", False: "#e74c3c"},
            title="Confiance — prédictions correctes vs incorrectes",
        )
        st.plotly_chart(fig_conf, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Onglet 2 — Images seg_pred (labels inconnus)
# ─────────────────────────────────────────────────────────────────────────────
with tab_pred:
    if df_pred.empty:
        st.info("Aucune image seg_pred classifiée.")
    else:
        st.subheader(f"Images classifiées sans label connu ({len(df_pred):,} images)")

        dist_pred = (
            df_pred.groupby("predicted_label").size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        fig_pred = px.bar(
            dist_pred, x="predicted_label", y="count",
            color="predicted_label",
            color_discrete_sequence=CLASS_COLORS,
            labels={"predicted_label": "Classe prédite", "count": "Nombre"},
            title="Distribution des prédictions (seg_pred)",
        )
        st.plotly_chart(fig_pred, use_container_width=True)

        st.dataframe(
            df_pred[["filename", "predicted_label", "confidence_pct"]]
            .sort_values("confidence_pct", ascending=False)
            .reset_index(drop=True),
            use_container_width=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Onglet 3 — Galerie
# ─────────────────────────────────────────────────────────────────────────────
with tab_gallery:
    st.subheader("Galerie des images classifiées")

    source_choice = st.radio("Source", ["Test (label connu)", "Seg_pred (label inconnu)"], horizontal=True)
    gallery_base  = df_test if source_choice == "Test (label connu)" else df_pred

    c1, c2, c3 = st.columns(3)
    filter_class  = c1.selectbox("Filtrer par classe", ["Toutes"] + CLASSES)
    filter_result = c2.selectbox("Résultat", ["Tous", "Corrects", "Erreurs"]) \
                    if source_choice == "Test (label connu)" else None
    n_display     = c3.slider("Images à afficher", 6, 60, 12, step=6)

    gallery_df = gallery_base.copy()
    if filter_class != "Toutes":
        col_filter = "label_txt" if source_choice == "Test (label connu)" else "predicted_label"
        gallery_df = gallery_df[gallery_df[col_filter] == filter_class]
    if filter_result == "Corrects" and "correct" in gallery_df.columns:
        gallery_df = gallery_df[gallery_df["correct"]]
    elif filter_result == "Erreurs" and "correct" in gallery_df.columns:
        gallery_df = gallery_df[~gallery_df["correct"]]

    gallery_df = gallery_df.sample(min(n_display, len(gallery_df)), random_state=42)

    if gallery_df.empty:
        st.info("Aucune image à afficher avec ces filtres.")
    else:
        rows = [gallery_df.iloc[i:i+3] for i in range(0, len(gallery_df), 3)]
        for row in rows:
            cols = st.columns(3)
            for col, (_, record) in zip(cols, row.iterrows()):
                path = record.get("path_norm", "")
                local_path = path.replace("file:///", "").replace("file://", "").replace("file:/", "").replace("/", os.sep)

                if "correct" in record:
                    result_icon = "✅" if record["correct"] else "❌"
                    result_text = record["predicted_label"] if record["correct"] \
                                  else f"{record['predicted_label']} (vrai: {record['label_txt']})"
                else:
                    result_icon = "🔮"
                    result_text = record["predicted_label"]

                with col:
                    if os.path.exists(local_path):
                        col.image(local_path, use_column_width=True)
                    else:
                        col.markdown("*(image non accessible)*")

                    col.markdown(
                        f"**{record['filename']}**  \n"
                        f"{result_icon} {result_text}  \n"
                        f"Confiance : **{record['confidence_pct']:.1f}%**"
                    )


# ─────────────────────────────────────────────────────────────────────────────
# Onglet 4 — Recherche par nom de fichier
# ─────────────────────────────────────────────────────────────────────────────
with tab_search:
    st.subheader("Rechercher le résultat d'une image classifiée")
    st.info(
        "Uploadez une image pour rechercher son nom dans les prédictions "
        "déjà calculées par MicroService3.  \n"
        "**Aucun traitement n'est effectué sur l'image uploadée.**"
    )

    uploaded = st.file_uploader("Choisissez une image…", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        filename_query = uploaded.name
        filename_stem  = os.path.splitext(filename_query)[0]

        all_df = pd.concat([df_test, df_pred], ignore_index=True) \
                 if not df_pred.empty else df_test

        match = all_df[all_df["filename"] == filename_query]
        if match.empty:
            match = all_df[all_df["filename"].str.startswith(filename_stem + ".")]

        col_img, col_result = st.columns([1, 2])
        with col_img:
            st.image(Image.open(uploaded), caption=filename_query, use_column_width=True)

        with col_result:
            if match.empty:
                st.warning(
                    f"**'{filename_query}'** introuvable dans les prédictions.\n\n"
                    "Vérifiez que cette image faisait partie du jeu traité par MicroService3."
                )
            else:
                row = match.iloc[0]
                source_label = "Test" if row.get("source") == "test" else "Seg_pred"

                st.success(f"Image trouvée ! (source : {source_label})")

                known = row.get("source") == "test"
                if known:
                    icon = "✅" if row["correct"] else "❌"
                    st.markdown(f"### {icon} Classe prédite : **{row['predicted_label']}**")
                    st.markdown(f"- **Vraie classe** : `{row['label_txt']}`")
                else:
                    st.markdown(f"### 🔮 Classe prédite : **{row['predicted_label']}**")
                    st.markdown("- Label réel : *inconnu*")

                st.markdown(f"- **Confiance** : `{row['confidence_pct']:.2f}%`")

                # Probabilités par classe avec le bon ordre (depuis label_mapping.json)
                if "probabilities" in row and row["probabilities"] is not None:
                    probs = np.array(row["probabilities"])
                    if len(probs) == len(CLASSES):
                        prob_df = pd.DataFrame({
                            "Classe":      CLASSES,        # ordre réel du modèle
                            "Probabilité": (probs * 100).round(2),
                        }).sort_values("Probabilité", ascending=False)

                        fig_probs = px.bar(
                            prob_df, x="Classe", y="Probabilité",
                            text="Probabilité", color="Classe",
                            color_discrete_sequence=CLASS_COLORS,
                            labels={"Probabilité": "Probabilité (%)"},
                        )
                        fig_probs.update_traces(texttemplate="%{text:.1f}%")
                        st.plotly_chart(fig_probs, use_container_width=True)

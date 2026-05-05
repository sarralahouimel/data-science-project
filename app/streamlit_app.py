import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.logger import get_logger


logger = get_logger("streamlit_dashboard")

DATA_PATH = Path("data/marketing_and_sales.csv")
MODEL_PATH = Path("models/best_model.pkl")
COMPARISON_PATH = Path("reports/model_comparison.csv")
IMPORTANCE_PATH = Path("reports/feature_importance.csv")


st.set_page_config(
    page_title="Marketing ROI Optimizer",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    logger.info("Chargement du dataset dans Streamlit")

    if not DATA_PATH.exists():
        logger.error(f"Dataset introuvable : {DATA_PATH}")
        raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")

    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    logger.info("Chargement du modèle dans Streamlit")

    if not MODEL_PATH.exists():
        logger.error(f"Modèle introuvable : {MODEL_PATH}")
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def safe_load_csv(path: Path):
    if path.exists():
        logger.info(f"Chargement du fichier : {path}")
        return pd.read_csv(path)

    logger.warning(f"Fichier optionnel absent : {path}")
    return None


def main():
    st.title("📊 Marketing ROI Optimizer")
    st.write(
        "Dashboard décisionnel pour prédire les ventes "
        "à partir d’un scénario budgétaire marketing."
    )

    try:
        df = load_data()
        model = load_model()
    except Exception as error:
        logger.exception("Erreur critique au démarrage du dashboard")
        st.error(f"Erreur au chargement : {error}")
        st.stop()

    logger.info("Dashboard lancé avec succès")

    st.sidebar.header("🎛️ Simulation budgétaire")

    tv = st.sidebar.slider(
        "Budget TV",
        float(df["TV"].min()),
        float(df["TV"].max()),
        float(df["TV"].mean())
    )

    radio = st.sidebar.slider(
        "Budget Radio",
        float(df["Radio"].min()),
        float(df["Radio"].max()),
        float(df["Radio"].mean())
    )

    social_media = st.sidebar.slider(
        "Budget Social Media",
        float(df["Social Media"].min()),
        float(df["Social Media"].max()),
        float(df["Social Media"].mean())
    )

    influencer = st.sidebar.selectbox(
        "Type d'influenceur",
        sorted(df["Influencer"].unique())
    )

    input_data = pd.DataFrame([{
        "TV": tv,
        "Radio": radio,
        "Social Media": social_media,
        "Influencer": influencer
    }])

    try:
        prediction = model.predict(input_data)[0]

        logger.info(
            "Prédiction effectuée | "
            f"TV={tv:.2f}, Radio={radio:.2f}, "
            f"Social Media={social_media:.2f}, Influencer={influencer}, "
            f"Prediction={prediction:.2f}"
        )

    except Exception as error:
        logger.exception("Erreur pendant la prédiction")
        st.error(f"Erreur pendant la prédiction : {error}")
        st.stop()

    total_budget = tv + radio + social_media
    roi = prediction / total_budget if total_budget > 0 else 0

    col1, col2, col3 = st.columns(3)

    col1.metric("💰 Budget total", f"{total_budget:.2f} M")
    col2.metric("📈 Ventes prédites", f"{prediction:.2f} M")
    col3.metric("🚀 ROI estimé", f"{roi:.2f}")

    st.divider()

    st.subheader("📌 Scénario testé")
    st.dataframe(input_data, use_container_width=True)

    st.subheader("📊 Aperçu des données marketing")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("📈 Budget TV vs ventes")
    st.scatter_chart(df, x="TV", y="Sales")

    st.subheader("📈 Budget Radio vs ventes")
    st.scatter_chart(df, x="Radio", y="Sales")

    st.subheader("📈 Budget Social Media vs ventes")
    st.scatter_chart(df, x="Social Media", y="Sales")

    comparison_df = safe_load_csv(COMPARISON_PATH)

    if comparison_df is not None:
        st.subheader("🏆 Comparaison des modèles")
        st.dataframe(comparison_df, use_container_width=True)
        st.bar_chart(comparison_df.set_index("model")[["RMSE", "MAE"]])
    else:
        st.warning("Le fichier de comparaison des modèles n’est pas encore disponible.")

    importance_df = safe_load_csv(IMPORTANCE_PATH)

    if importance_df is not None:
        st.subheader("🧠 Importance des variables")
        st.dataframe(importance_df, use_container_width=True)
        st.bar_chart(importance_df.set_index("feature")["importance_mean"])
    else:
        st.warning("Le fichier d’importance des variables n’est pas encore disponible.")

    st.divider()

   #st.info(
        #"Interprétation : plus le ROI est élevé, plus la combinaison budgétaire "
        #"semble efficace pour générer des ventes. Cette prédiction reste une aide "
        #"à la décision, pas une preuve de causalité."
    #)


if __name__ == "__main__":
    main()

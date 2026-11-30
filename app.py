import os
import warnings

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------
# CONFIGURACIÓN GENERAL
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Detección de Enfermedades en Hojas de Mango",
    page_icon="🥭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mango_model.h5")
BANNER_PATH = os.path.join(BASE_DIR, "hojas.jpg")

CLASS_NAMES = {
    0: "Antracnosis",
    1: "Cancro bacteriano",
    2: "Gorgojo del brote",
    3: "Muerte descendente",
    4: "Mosquita de agallas",
    5: "Sana",
    6: "Oídio (mildeo polvoso)",
    7: "Fumagina",
}

REMEDIOS = {
    "Antracnosis": [
        "Retira y destruye las hojas, ramas y frutos afectados.",
        "Aplica fungicidas a base de cobre o protectores autorizados según la etiqueta.",
        "Evita el riego por aspersión y mejora la ventilación de la copa.",
    ],
    "Cancro bacteriano": [
        "Poda las ramas afectadas con herramientas desinfectadas (alcohol o hipoclorito).",
        "Aplica bactericidas a base de cobre en brotes nuevos.",
        "Evita heridas en el árbol y no trabajes el huerto con plantas mojadas.",
    ],
    "Gorgojo del brote": [
        "Elimina y quema los brotes infestados antes de que el insecto emerja.",
        "Mantén vigilancia periódica y usa trampas si están disponibles.",
        "Consulta a un ingeniero agrónomo para elegir un insecticida adecuado.",
    ],
    "Muerte descendente": [
        "Poda los tejidos afectados 15 a 20 cm por debajo de la zona enferma.",
        "Desinfecta las herramientas entre cortes.",
        "Aplica fungicida a base de cobre sobre las heridas de poda y mejora el drenaje y la nutrición.",
    ],
    "Mosquita de agallas": [
        "Retira las agallas y los brotes afectados.",
        "Realiza podas de aireación para reducir la humedad y el refugio del insecto.",
        "Usa insecticidas sólo si la plaga supera el umbral recomendado por un técnico.",
    ],
    "Oídio (mildeo polvoso)": [
        "Aplica azufre o fungicidas sistémicos autorizados al primer síntoma.",
        "Poda para mejorar la aireación y evita el exceso de nitrógeno.",
        "Revisa las hojas nuevas con frecuencia, que son las más susceptibles.",
    ],
    "Fumagina": [
        "Controla los insectos que producen melaza (cochinillas, áfidos, moscas blancas).",
        "Lava las hojas con agua o jabón potásico suave para retirar el hongo.",
        "Poda el exceso de ramas para mejorar la ventilación y la entrada de luz.",
    ],
}

# ---------------------------------------------------------------
# ESTILOS
# ---------------------------------------------------------------
st.markdown(
    """
    <style>
    #MainMenu, footer, header {visibility: hidden;}

    .stApp {
        background: linear-gradient(160deg, #f7fbf3 0%, #eef7e6 100%);
        font-family: 'Segoe UI', Roboto, sans-serif;
    }

    .hero {
        background: linear-gradient(135deg, #2e7d32 0%, #66bb6a 60%, #ffb300 120%);
        border-radius: 20px;
        padding: 2.2rem 2rem;
        color: white;
        text-align: center;
        box-shadow: 0 8px 24px rgba(46, 125, 50, 0.25);
        margin-bottom: 1.5rem;
    }
    .hero h1 {
        font-size: 2.4rem;
        margin: 0 0 0.4rem 0;
        font-weight: 800;
    }
    .hero p {
        font-size: 1.1rem;
        margin: 0;
        opacity: 0.95;
    }

    .card {
        background: white;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.07);
        margin-bottom: 1rem;
        border-left: 6px solid #66bb6a;
    }
    .card h3 {
        margin-top: 0;
        color: #2e7d32;
    }
    .card ol, .card ul {
        padding-left: 1.2rem;
        margin-bottom: 0;
    }
    .card li {
        margin-bottom: 0.4rem;
        line-height: 1.5;
    }

    .result-healthy {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border-left: 6px solid #2e7d32;
    }
    .result-disease {
        background: linear-gradient(135deg, #fff8e1, #ffecb3);
        border-left: 6px solid #ef6c00;
    }
    .result-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #555;
        margin: 0;
    }
    .result-value {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0.2rem 0 0.6rem 0;
        color: #1b5e20;
    }

    .step {
        display: inline-block;
        background: #2e7d32;
        color: white;
        border-radius: 50%;
        width: 28px;
        height: 28px;
        line-height: 28px;
        text-align: center;
        font-weight: bold;
        margin-right: 8px;
    }

    .footer {
        margin-top: 3rem;
        padding: 1.4rem;
        text-align: center;
        background: #1b5e20;
        color: #e8f5e9;
        border-radius: 16px;
    }
    .footer strong {
        color: #ffd54f;
        font-size: 1.05rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# MODELO
# ---------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(image_data):
    image = ImageOps.fit(image_data, (224, 224), Image.Resampling.LANCZOS)
    img = np.asarray(image.convert("RGB"))
    return img[np.newaxis, ...]


def predict(image_data, model):
    prediction = model.predict(preprocess(image_data), verbose=0)[0]
    idx = int(np.argmax(prediction))
    confidence = float(prediction[idx]) * 100
    return CLASS_NAMES[idx], confidence


# ---------------------------------------------------------------
# ENCABEZADO
# ---------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🥭 Detección de Enfermedades en Hojas de Mango</h1>
        <p>Sube una fotografía de una hoja y obtén un diagnóstico con recomendaciones de manejo.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if os.path.exists(BANNER_PATH):
    st.image(BANNER_PATH, use_container_width=True)

# ---------------------------------------------------------------
# INSTRUCCIONES
# ---------------------------------------------------------------
with st.expander("📖 ¿Cómo usar esta aplicación?", expanded=False):
    st.markdown(
        """
        <div class="card">
            <p><span class="step">1</span><strong>Toma la foto</strong> de una hoja de mango con buena luz natural, sin sombras fuertes.</p>
            <p><span class="step">2</span><strong>Carga la imagen</strong> en formato JPG o PNG usando el recuadro de abajo.</p>
            <p><span class="step">3</span><strong>Revisa el diagnóstico</strong> y las recomendaciones de manejo.</p>
            <p><small>⚠️ Esta herramienta es de apoyo. Para decisiones de campo, consulta siempre a un ingeniero agrónomo.</small></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------
# CARGA DE IMAGEN
# ---------------------------------------------------------------
st.markdown("### 📤 Carga tu imagen")
file = st.file_uploader(
    "Selecciona una imagen de hoja de mango",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if file is None:
    st.info("👆 Esperando una imagen para analizar.")
else:
    image = Image.open(file)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("#### 🖼️ Imagen cargada")
        st.image(image, use_container_width=True)

    with col2:
        with st.spinner("Analizando la hoja..."):
            model = load_model()
            label, confidence = predict(image, model)

        if label == "Sana":
            st.balloons()
            st.markdown(
                f"""
                <div class="card result-healthy">
                    <p class="result-label">Resultado</p>
                    <p class="result-value">✅ {label}</p>
                    <p>Confianza del modelo: <strong>{confidence:.2f} %</strong></p>
                    <p>La hoja no presenta signos de enfermedad. ¡Buen trabajo en el manejo del cultivo!</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pasos = "".join(f"<li>{p}</li>" for p in REMEDIOS.get(label, []))
            st.markdown(
                f"""
                <div class="card result-disease">
                    <p class="result-label">Enfermedad detectada</p>
                    <p class="result-value">⚠️ {label}</p>
                    <p>Confianza del modelo: <strong>{confidence:.2f} %</strong></p>
                </div>
                <div class="card">
                    <h3>🌿 Recomendaciones</h3>
                    <ul>{pasos}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------
# PIE DE PÁGINA
# ---------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        <strong>Alfredo Díaz</strong><br>
        Smart Regions Center · Universidad Autónoma de Bucaramanga (UNAB)<br>
        <small>© 2026 · Herramienta de apoyo, no sustituye el criterio técnico.</small>
    </div>
    """,
    unsafe_allow_html=True,
)


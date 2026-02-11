# ============================================================
# 🫁🧫 LC25000 Lung & Colon Cancer Classification — Streamlit
# ============================================================

import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image

# ============================================================
# ⚙️ APP CONFIG
# ============================================================
st.set_page_config(
    page_title="LC25000 Lung & Colon Cancer",
    layout="centered"
)

MODEL_PATH = "LC25000_EfficientNetB3_best.keras"   # or .h5
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Colon_adenocarcinoma",
    "Colon_benign",
    "Lung_adenocarcinoma",
    "Lung_benign_tissue",
    "Lung_squamous_cell_carcinoma"
]

# ============================================================
# 📦 LOAD MODEL (CACHED)
# ============================================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        safe_mode=False
    )
    return model

model = load_model()

preprocess = tf.keras.applications.efficientnet.preprocess_input

# ============================================================
# 🖼 IMAGE PREPROCESSING
# ============================================================
def preprocess_image(image):
    image = np.array(image)
    image = cv2.resize(image, IMG_SIZE)
    image = preprocess(image.astype(np.float32))
    image = np.expand_dims(image, axis=0)
    return image

# ============================================================
# 🧠 UI
# ============================================================
st.title("🫁🧫 Lung & Colon Cancer Detection (LC25000)")
st.markdown(
    """
    **Deep Learning–based histopathology classification**

    - Dataset: **LC25000**
    - Model: **EfficientNetB3**
    - Classes: **5 (Lung & Colon)**
    """
)

uploaded_file = st.file_uploader(
    "Upload Histopathology Image (H&E)",
    type=["jpg", "jpeg", "png"]
)

# ============================================================
# 🔍 PREDICTION
# ============================================================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing histopathology image..."):
        img_tensor = preprocess_image(image)
        preds = model.predict(img_tensor, verbose=0)[0]

        pred_idx = int(np.argmax(preds))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = preds[pred_idx] * 100

    st.success(f"### 🧪 Prediction: **{pred_label.replace('_', ' ').upper()}**")
    st.info(f"**Confidence:** {confidence:.2f}%")

    # --------------------------------------------------------
    # 📊 CLASS PROBABILITIES
    # --------------------------------------------------------
    st.subheader("Prediction Probabilities")
    for i, cls in enumerate(CLASS_NAMES):
        st.write(f"{cls.replace('_', ' ')}: {preds[i]*100:.2f}%")

# ============================================================
# 📌 FOOTER
# ============================================================
st.markdown("---")
st.caption("⚕️ For research & educational purposes only")

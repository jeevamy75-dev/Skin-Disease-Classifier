
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("skin_disease_model.h5")

# Read class labels in training order
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

class_names = {
    "bcc": "Basal Cell Carcinoma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus"
}

st.title("Skin Disease Classification")
st.write("Upload a skin image for model-based classification.")

uploaded_file = st.file_uploader(
    "Upload Skin Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Skin Image",
        use_container_width=True
    )

    # Preprocess image
    img = image.resize((128, 128))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)
    class_index = int(np.argmax(prediction))

    if class_index >= len(labels):
        st.error("Model output does not match labels.")
    else:
        predicted_label = labels[class_index]
        disease = class_names.get(
            predicted_label,
            predicted_label
        )
        confidence = float(np.max(prediction)) * 100

        st.success(f"Predicted Class: {disease}")
        st.info(f"Model Confidence: {confidence:.2f}%")

st.warning(
    "Educational project only. This model is not a "
    "medical diagnostic tool. Consult a qualified "
    "dermatologist for medical evaluation."
)

"""Stage 10: web interface.   streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_preprocessing import decode_image                     # noqa: E402
from predict import default_model_path, gradcam, load_model, predict_rgb   # noqa: E402

st.set_page_config(page_title="Smoking Image Classifier", page_icon="🔍", layout="centered")


@st.cache_resource
def cached_model(path: str):
    return load_model(path)


st.title("Smoker vs Non-Smoker Image Classification")
st.write("A Digital Image Processing group project. Upload a photo and a CNN estimates "
         "whether **visible smoking activity** appears in it.")
st.info("This system looks only at what is visible in one picture. It cannot tell whether "
        "a person is a habitual smoker, and it can be wrong. Do not use it to judge, "
        "monitor or penalise anyone.")

try:
    model_path = default_model_path()
    model = cached_model(str(model_path))
except (FileNotFoundError, OSError, ValueError) as error:
    st.error(f"Could not load a trained model: {error}")
    st.stop()
st.caption(f"Model in use: {model_path.name}")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
if uploaded is None:
    st.stop()
if uploaded.size > 15 * 1024 * 1024:
    st.error("Please upload an image smaller than 15 MB.")
    st.stop()
try:
    image = decode_image(uploaded.getvalue())
except ValueError as error:
    st.error(f"Invalid image: {error}")
    st.stop()

st.image(image, caption="Uploaded image", width=450)
show_cam = st.checkbox("Show Grad-CAM heatmap", value=True)

if st.button("Predict", type="primary"):
    with st.spinner("Analysing..."):
        result = predict_rgb(model, image)
    left, right = st.columns(2)
    left.metric("Predicted class", result["label"])
    right.metric("Confidence", f"{result['confidence']:.1%}")
    st.progress(result["p_smoking"], text=f"Model score for Smoking: {result['p_smoking']:.1%}")
    st.write(f"The model output {result['p_smoking']:.3f} on a scale from 0 (Not Smoking) to "
             f"1 (Smoking). Scores of 0.5 or more are labelled Smoking. Confidence is the "
             "model's own score, not the chance that the answer is correct.")
    if show_cam:
        _, overlay = gradcam(model, image)
        st.image(overlay, caption="Red/yellow areas influenced this prediction most "
                 "(in the resized 224 x 224 image).", width=450)

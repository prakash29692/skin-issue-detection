import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os, glob

st.set_page_config(page_title="Skin Issue Detection", layout="wide")
st.title("🩺 Skin Issue Detection with YOLOv8")

# Load model
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)

# Upload
uploaded_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    st.write("🔍 Running inference...")
    results = model.predict(source=image, conf=0.25)

    save_dir = "predictions"
    os.makedirs(save_dir, exist_ok=True)
    results[0].save(save_dir=save_dir)
    pred_img_path = glob.glob(f"{save_dir}/*.jpg")[0]
    st.image(pred_img_path, caption="Predicted Result", use_container_width=True)

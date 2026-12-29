import html
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

FOLDER = Path(__file__).parent 
IMG_SIZE = 160

st.set_page_config(page_title="Kya Dish Hai?", page_icon="🍛", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Mukta:wght@400;600;800&family=Yatra+One&display=swap');
.stApp {background:#12463A; font-family:'Mukta',sans-serif;}
header, footer, #MainMenu {visibility:hidden;}
.block-container {max-width:680px; padding-top:2rem;}
.board {background:#F2B21B; border:6px solid #C8321E; outline:4px solid #F2B21B;
        border-radius:6px; padding:18px 16px 12px; text-align:center; margin-bottom:28px;}
.board h1 {font-family:'Yatra One',serif; color:#8E1F10; margin:0; padding:0;
           font-size:clamp(2.2rem,8vw,3.6rem); text-shadow:3px 3px 0 #fff;}
.board p {color:#1B1B1B; font-weight:600; margin:6px 0 0;}
.stApp label p, .stApp [data-testid="stCaptionContainer"] p {color:#fff; font-size:1rem;}
[data-testid="stFileUploaderDropzone"] {background:#fff; border:3px dashed #C8321E;}
[data-testid="stFileUploaderDropzone"] * {color:#1B1B1B;}
[data-testid="stFileUploaderDropzone"] button {background:#F2B21B; border:0;}
[data-testid="stFileUploaderFile"] * {color:#fff;}
[data-testid="stImage"] img {border:10px solid #fff; border-bottom-width:28px;}
.menu {background:#fff; color:#1B1B1B; padding:20px 22px; margin-top:20px;
       border-top:10px solid #C8321E;}
.menu h2 {font-family:'Yatra One',serif; color:#8E1F10; margin:0 0 4px; padding:0; font-size:2.2rem;}
.row {display:flex; align-items:baseline; gap:8px; font-size:1.1rem; margin-top:8px;}
.dots {flex:1; border-bottom:3px dotted #999;}
.row b {font-weight:800;}
.list {color:#fff; line-height:2; text-align:center; margin-top:28px;}
</style>
<div class="board">
  <h1>Kya Dish Hai?</h1>
  <p>Show us your plate and we’ll name the dish.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(FOLDER / "food_model.keras")
    names = json.loads((FOLDER / "class_names.json").read_text())
    return model, names


def nice(name):
    return html.escape(name.replace("_", " ").replace("-", " ").title())


try:
    model, CLASSES = load_model()
except Exception as error:
    st.error("The model did not load. Keep food_model.keras and class_names.json "
             f"next to app.py. Details: {error}")
    st.stop()

way = st.radio("How do you want to add a photo?",
               ["Upload a photo", "Use camera"], horizontal=True)
if way == "Upload a photo":
    file = st.file_uploader("Food photo", type=["jpg", "jpeg", "png", "webp"])
else:
    file = st.camera_input("Point at the dish")

if file:
    try:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error("This file could not be opened. Try another JPG or PNG photo.")
        st.stop()

    st.image(img, use_container_width=True)
    with st.spinner("Checking your plate"):
        small = np.array(img.resize((IMG_SIZE, IMG_SIZE)))
        probs = model.predict(small[None], verbose=0)[0]

    top = np.argsort(-probs)[:3]
    sure = probs[top[0]] >= 0.5
    title = nice(CLASSES[top[0]]) if sure else "Not sure about this one"
    rows = "".join(
        f'<div class="row"><span>{nice(CLASSES[k])}</span><span class="dots"></span>'
        f'<b>{probs[k] * 100:.1f}%</b></div>' for k in top)
    st.markdown(f'<div class="menu"><h2>{title}</h2>{rows}</div>', unsafe_allow_html=True)
    if not sure:
        st.caption("Try a closer, brighter photo with one dish in it.")

st.markdown('<div class="list">Dishes we know: '
            + ", ".join(nice(c) for c in CLASSES) + "</div>", unsafe_allow_html=True)

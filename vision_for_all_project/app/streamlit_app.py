import streamlit as st
import cv2
import numpy as np
from PIL import Image
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.inference import load_model, image_to_text
from utils.correction import correct_text_with_gemini, translate_text
from utils.speech import text_to_audio_file

# ── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vision For All – AI Braille Reader",
    page_icon="👁️",
    layout="wide",
)

st.markdown("""
<style>
    .main-title  { font-size:2.5rem; font-weight:800; color:#1a1a2e; }
    .subtitle    { font-size:1.1rem; color:#555; margin-bottom:1.5rem; }
    .result-box  { background:#f0f4ff; border-radius:12px; padding:1.5rem;
                   font-size:1.4rem; font-weight:600; color:#1a1a2e;
                   border-left:5px solid #4361ee; margin:0.5rem 0; }
    .badge       { display:inline-block; background:#4361ee; color:white;
                   border-radius:20px; padding:4px 14px; font-size:0.8rem;
                   margin:2px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">👁️ Vision For All</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-Powered Real-Time Braille Recognition & Accessibility Assistant</div>',
    unsafe_allow_html=True,
)
for badge in ["Real-Time Detection", "AI Error Correction", "Multi-Language", "Text-to-Speech", "Offline Ready"]:
    st.markdown(f'<span class="badge">{badge}</span>', unsafe_allow_html=True)
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    enable_correction  = st.toggle("AI Error Correction (Gemini)", value=True)
    enable_translation = st.toggle("Translate to Hindi", value=False)
    enable_speech      = st.toggle("Text-to-Speech Output", value=True)
    st.markdown("---")
    st.info(
        "**How to use:**\n"
        "1. Upload a Braille image OR use webcam\n"
        "2. Click **Detect Braille**\n"
        "3. Get corrected text + audio"
    )
    st.markdown("---")
    st.markdown("**Project:** Vision For All  \n**Category:** Assistive AI")

# ── Load Model ────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    try:
        return load_model()
    except Exception:
        return None

model = get_model()
if model is None:
    st.warning(
        "⚠️ YOLO model not found at `models/best.pt`.  \n"
        "Run `python training/train.py` first, then copy `best.pt` to `models/`."
    )

# ── Input Tabs ────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📁 Upload Image", "📷 Webcam Capture"])
image_input = None

with tab1:
    uploaded = st.file_uploader("Upload a Braille image", type=["jpg", "jpeg", "png"])
    if uploaded:
        pil_img    = Image.open(uploaded).convert("RGB")
        image_input = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        st.image(pil_img, caption="Uploaded Braille Image", use_column_width=True)

with tab2:
    cam_photo = st.camera_input("Take a photo of Braille text")
    if cam_photo:
        pil_img    = Image.open(cam_photo).convert("RGB")
        image_input = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ── Detection ─────────────────────────────────────────────────────────────
if image_input is not None:
    if st.button("🔍 Detect Braille", type="primary", use_container_width=True):
        col1, col2 = st.columns(2)

        with col1:
            with st.spinner("Detecting Braille patterns..."):
                raw_text = (
                    image_to_text(model, image_input)
                    if model
                    else "DEMO MODE: HELLO WORLD"
                )
            st.markdown("### 📝 Raw Detected Text")
            st.markdown(f'<div class="result-box">{raw_text}</div>', unsafe_allow_html=True)

        final_text = raw_text

        with col2:
            if enable_correction:
                with st.spinner("AI correcting errors with Gemini..."):
                    final_text = correct_text_with_gemini(raw_text)
                st.markdown("### ✅ AI Corrected Text")
                st.markdown(f'<div class="result-box">{final_text}</div>', unsafe_allow_html=True)

        if enable_translation:
            with st.spinner("Translating to Hindi..."):
                hindi = translate_text(final_text, dest_lang="hi")
            st.markdown("### 🌐 Hindi Translation")
            st.markdown(f'<div class="result-box">{hindi}</div>', unsafe_allow_html=True)

        if enable_speech:
            with st.spinner("Generating audio output..."):
                try:
                    audio_path = text_to_audio_file(final_text)
                    st.markdown("### 🔊 Listen to Output")
                    st.audio(audio_path)
                except Exception as e:
                    st.warning(f"Audio generation failed: {e}")

# ── Learning Mode ─────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📚 Braille Learning Mode — Learn the Alphabet"):
    braille_chart = {
        "A":"⠁","B":"⠃","C":"⠉","D":"⠙","E":"⠑","F":"⠋","G":"⠛","H":"⠓",
        "I":"⠊","J":"⠚","K":"⠅","L":"⠇","M":"⠍","N":"⠝","O":"⠕","P":"⠏",
        "Q":"⠟","R":"⠗","S":"⠎","T":"⠞","U":"⠥","V":"⠧","W":"⠺","X":"⠭",
        "Y":"⠽","Z":"⠵",
    }
    cols = st.columns(6)
    for i, (letter, braille) in enumerate(braille_chart.items()):
        with cols[i % 6]:
            st.metric(label=letter, value=braille)

st.markdown("---")
st.caption("Vision For All | AI Accessibility Project | Hackathon 2026")

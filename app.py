import os
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Visual Design AI",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. EXACT GUI CSS (Dark Grid + Green Sphere) ---
st.markdown("""
    <style>
    /* IMPORT FONT */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;900&display=swap');

    /* 1. DARK GRID BACKGROUND */
    .stApp {
        background-color: #0e0e10;
        background-image: 
            linear-gradient(rgba(255, 255, 255, 0.05) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.05) 1px, transparent 1px);
        background-size: 40px 40px; /* Grid Box Size */
        font-family: 'Inter', sans-serif;
    }

    /* 2. THE GREEN SPHERE (CSS Shape) */
    .green-sphere {
        position: fixed;
        right: 10%;
        top: 15%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle at 30% 30%, #4aff4f, #008f05, #002201);
        border-radius: 50%;
        filter: blur(2px);
        opacity: 0.9;
        z-index: 0;
        box-shadow: 0 0 60px rgba(74, 255, 79, 0.2);
    }
    
    /* Small Sphere Decoration */
    .small-sphere {
        position: fixed;
        left: 15%;
        top: 55%;
        width: 100px;
        height: 100px;
        background: radial-gradient(circle at 30% 30%, #8fff93, #115c14);
        border-radius: 50%;
        filter: blur(1px);
        z-index: 0;
        opacity: 0.8;
    }

    /* 3. TYPOGRAPHY (Big Bold Text) */
    .date-label {
        color: #888;
        font-family: monospace;
        font-size: 14px;
        margin-bottom: 20px;
        position: relative;
        z-index: 1;
    }
    
    .main-title {
        font-size: 6rem;
        font-weight: 900;
        color: white;
        line-height: 1;
        text-transform: uppercase;
        margin-bottom: 0px;
        position: relative;
        z-index: 1;
        letter-spacing: -2px;
    }
    
    .subtitle {
        font-size: 2rem;
        color: rgba(255,255,255,0.8);
        font-weight: 300;
        letter-spacing: 5px;
        margin-top: 0px;
        position: relative;
        z-index: 1;
        text-transform: uppercase;
    }

    /* 4. GLASS PANEL FOR CONTENT */
    .glass-panel {
        background: rgba(20, 20, 20, 0.7);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 0px; /* Sharp edges like technical design */
        padding: 30px;
        margin-top: 50px;
        position: relative;
        z-index: 2;
    }

    /* 5. BUTTONS & UI */
    .stButton>button {
        background: white;
        color: black;
        border-radius: 0px;
        font-weight: bold;
        text-transform: uppercase;
        letter-spacing: 1px;
        border: none;
        padding: 10px 30px;
    }
    
    /* Hide Default Header */
    header {visibility: hidden;}
    </style>
    
    <div class="green-sphere"></div>
    <div class="small-sphere"></div>
    """, unsafe_allow_html=True)

# --- 3. HEADER SECTION (Poster Style) ---
st.markdown("""
    
    <div class="main-title">Image<br>Classifier</div>
    <div class="subtitle">By Eman, Muneeb, Shahmir, Adeel</div>
    <div style="width: 100px; height: 4px; background: white; margin-top: 20px; margin-bottom: 40px; position:relative; z-index:1;"></div>
""", unsafe_allow_html=True)

# --- 4. MODEL LOADING ---
@st.cache_resource
def get_model():
    return load_model(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'aesthetic_classifier.h5'))

try:
    model = get_model()
    class_names = ["cyberpunk", "dreamy", "minimalist", "vintage"]
except:
    st.error("Model Error")
    st.stop()

# --- 5. INTERFACE (Technical Layout) ---
col1, col2 = st.columns([1, 1.2])

with col1:
    st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color:white; margin:0;'>INPUT SOURCE</h4>", unsafe_allow_html=True)
    st.markdown("<p style='color:#888; font-size:12px;'>UPLOAD IMAGE FILE (JPG/PNG)</p>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg", "webp"], label_visibility="collapsed")
    
    if uploaded_file is not None:
        image_data = Image.open(uploaded_file).convert('RGB')
        st.image(image_data, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    if uploaded_file is not None:
        st.markdown("<div class='glass-panel' style='border-left: 4px solid #4aff4f;'>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:white; margin:0;'>DIAGNOSTICS</h4>", unsafe_allow_html=True)
        
        with st.spinner('PROCESSING...'):
            img = image_data.resize((224, 224))
            img_array = np.array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            predictions = model.predict(img_array)
            predicted_index = np.argmax(predictions)
            predicted_class = class_names[predicted_index]
            confidence = np.max(predictions) * 100

        # RESULT STYLE (Big & Bold)
        st.markdown(f"""
            <h1 style='font-size: 4rem; color: #4aff4f; margin-bottom: 0;'>{predicted_class.upper()}</h1>
            <p style='color: white; font-family: monospace;'>CONFIDENCE: {confidence:.2f}%</p>
        """, unsafe_allow_html=True)
        
        # Custom Progress Bar (Green)
        st.progress(int(confidence))
        
        st.markdown("</div>", unsafe_allow_html=True)
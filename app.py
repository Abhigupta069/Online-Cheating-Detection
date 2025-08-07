import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load the model once
@st.cache_resource
def load_cheating_model():
    return load_model('best_model.keras')

model = load_cheating_model()

def preprocess_frame(frame, target_size=(150, 150)):
    resized = cv2.resize(frame, target_size)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    img_array = img_to_array(rgb)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    return img_array

def predict_frame(model, processed_frame):
    prediction = model.predict(processed_frame)[0][0]
    label = "Normal" if prediction > 0.5 else "Cheating"
    return label, prediction

st.title("Real-Time Cheating Detection")
start = st.button("Start Webcam")
stop = st.button("Stop Webcam")

# Use session state to track webcam status
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False

FRAME_WINDOW = st.image([])

if start:
    st.session_state.camera_active = True
if stop:
    st.session_state.camera_active = False

if st.session_state.camera_active:
    cap = cv2.VideoCapture(0)
    st.info("Webcam is running...")

    while st.session_state.camera_active:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to read from webcam.")
            break

        processed = preprocess_frame(frame)
        label, confidence = predict_frame(model, processed)

        display_text = f"{label} ({confidence*100:.2f}%)"
        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0) if label == "Cheating" else (255, 0, 0), 2, cv2.LINE_AA)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame)

        # Break if user clicks "Stop Webcam"
        if not st.session_state.camera_active:
            break

    cap.release()
    st.success("Webcam stopped.")

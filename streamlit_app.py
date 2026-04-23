import streamlit as st
import numpy as np
import cv2
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from predict import predict_image
from utils import get_recommendation

st.title("♻️ Smart Waste Segregation System")

uploaded_file = st.file_uploader("Upload Waste Image")

if uploaded_file is not None:

    # Convert file to numpy array
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    if img is None:
        st.error("Invalid image file. Please upload a proper image.")
    else:
        # Save temporarily
        temp_path = "temp.jpg"
        cv2.imwrite(temp_path, img)

        waste_type = predict_image(temp_path)
        recommendation = get_recommendation(waste_type)

        st.image(img, caption="Uploaded Image", use_column_width=True)
        st.success(f"Detected Waste: {waste_type}")
        st.info(f"Recommendation: {recommendation}")
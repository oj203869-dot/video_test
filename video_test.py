import os


import os
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"



from ultralytics import YOLO
import streamlit as st
import cv2
import tempfile

st.set_page_config(page_title="AI Security Camera", layout="wide")

st.title("🚨 AI Security Camera (Online Version)")

model = YOLO("yolov8n.pt")

uploaded_file = st.file_uploader("📂 Upload Video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    cap = cv2.VideoCapture(tfile.name)

    FRAME_WINDOW = st.image([])

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter("processed.avi", fourcc, 20.0, (640, 480))

    st.info("Processing Video...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        frame = results[0].plot()

        out.write(frame)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame)

    cap.release()
    out.release()

    st.success("✅ Processing Done")

    with open("processed.avi", "rb") as f:
        st.download_button("📥 Download Processed Video", f, file_name="output.avi")
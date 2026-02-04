import streamlit as st
import cv2
import tempfile
from PIL import Image
from ultralytics import YOLO

# Load model
model = YOLO("best (1).pt")

st.set_page_config(page_title="YOLO Streamlit", layout="wide")
st.title("🎯 YOLO Detection - Images & Video Upload")

mode = st.sidebar.selectbox(
    "Choose Mode",
    ["Image Detection", "Video Detection"]
)

# ---------------- IMAGE MODE ----------------
if mode == "Image Detection":
    uploaded_image = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image:
        image = Image.open(uploaded_image)

        if st.button("Run Detection"):
            results = model(image)
            detected_img = results[0].plot()

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)

            with col2:
                st.subheader("Detected Image")
                st.image(detected_img, use_container_width=True, channels="BGR",)

# ---------------- VIDEO MODE ----------------
elif mode == "Video Detection":
    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)

        col1, col2 = st.columns(2)

        stframe_original = col1.empty()
        stframe_detected = col2.empty()

        st.subheader("Original vs Detected Video")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)
            detected_frame = results[0].plot()

            stframe_original.image(
                frame,
                channels="BGR",
                use_container_width=True
            )

            stframe_detected.image(
                detected_frame,
                channels="BGR",
                use_container_width=True
            )

        cap.release()

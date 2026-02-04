import streamlit as st
import cv2
import numpy as np
from recognize_face import recognize_face

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Face Recognition System", layout="centered")

st.title("👤 Face Recognition System")
st.markdown(
    "Upload a clear face image to check whether the person is **recognized** or **Unknown**."
)

st.divider()

# ---------- FILE UPLOAD ----------
uploaded_file = st.file_uploader(
    "📤 Upload an image (JPG / PNG)",
    type=["jpg", "png", "jpeg"]
)

# ---------- PROCESS IMAGE ----------
if uploaded_file is not None:
    st.info("📸 Image uploaded successfully. Processing...")

    # Convert uploaded image to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    with st.spinner("🔍 Detecting and recognizing face(s)..."):
        results = recognize_face(img)

    # ---------- NO FACE FOUND ----------
    if len(results) == 0:
        st.warning("😕 No face detected. Please try another image.")

    else:
        recognized_names = []

        # ---------- DRAW FACE BOXES ----------
        for (x, y, w, h, name, conf) in results:
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            # Draw rectangle only (NO text on image)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

            recognized_names.append((name, conf))

        # ---------- SHOW IMAGE ----------
        st.image(img, channels="BGR", caption="📌 Recognition Result")

        # ---------- SHOW NAMES OUTSIDE IMAGE ----------
        st.subheader("🧾 Recognition Details")

        for name, conf in recognized_names:
            if name == "Unknown":
                st.error("❌ Unknown person detected")
            else:
                st.success(f"✅ Recognized: **{name}**")

    st.success("✅ Processing complete!")

# ---------- FOOTER ----------
st.divider()
st.caption("Built with OpenCV • LBPH Face Recognizer • Streamlit")

import streamlit as st
import cv2
import pandas as pd
import numpy as np
from datetime import datetime
import os
import time
import serial.tools.list_ports

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Multi-mode Biometric Attendance", layout="centered")

DB_FOLDER = "student_database"
ATT_FOLDER = "attendance_logs"
os.makedirs(DB_FOLDER, exist_ok=True)
os.makedirs(ATT_FOLDER, exist_ok=True)

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

TODAY = datetime.now().strftime("%d-%m-%Y")
FILE_NAME = os.path.join(ATT_FOLDER, f"Attendance_{TODAY}.csv")
ADMIN_PIN = "1234"

# -----------------------------
# SESSION STATE
# -----------------------------
defaults = {
    "app_step": "FACE_SCAN",
    "student_name": None,
    "temp_img": None,
    "face_message": "",
    "camera_on": False,
    "last_frame": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# -----------------------------
# HELPERS
# -----------------------------
def is_scanner_actually_plugged_in():
    ports = list(serial.tools.list_ports.comports())
    valid_chips = ["CH340", "CP210", "FT232", "PL2303", "USB-SERIAL", "AS608", "R307"]
    for p in ports:
        desc = (p.description or "").upper()
        device = (p.device or "").upper()
        if any(chip in desc for chip in valid_chips) or any(chip in device for chip in valid_chips):
            return True
    return False

def get_attendance_df():
    if os.path.exists(FILE_NAME):
        return pd.read_csv(FILE_NAME)
    return pd.DataFrame(columns=["Student_Name", "Time", "Mode", "Status"])

def save_attendance(entry):
    df = get_attendance_df()
    df = pd.concat([df, pd.DataFrame([entry])], ignore_index=True)
    df.to_csv(FILE_NAME, index=False)

def already_marked_today(student_name):
    df = get_attendance_df()
    if df.empty:
        return False
    return (df["Student_Name"].astype(str).str.lower() == student_name.lower()).any()

def detect_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 4)
    if len(faces) == 0:
        return None, gray
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (200, 200))
    return face, gray

def identify_face(live_face):
    files = [f for f in os.listdir(DB_FOLDER) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    if not files:
        return "UNKNOWN"

    for f in files:
        master_img = cv2.imread(os.path.join(DB_FOLDER, f), 0)
        if master_img is None:
            continue
        master_resized = cv2.resize(master_img, (200, 200))
        score = cv2.matchTemplate(live_face, master_resized, cv2.TM_CCOEFF_NORMED)[0][0]
        if score > 0.4:
            return os.path.splitext(f)[0]
    return "UNKNOWN"

def show_frame_from_camera():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None

# -----------------------------
# UI
# -----------------------------
st.title("Multi-mode Biometric Attendance System")
st.caption(f"Attendance file: {os.path.basename(FILE_NAME)}")

st.divider()

# STEP 1
if st.session_state.app_step == "FACE_SCAN":
    st.subheader("Step 1: Facial Recognition")
    st.session_state.camera_on = st.toggle("Power On Camera", value=st.session_state.camera_on)

    if st.session_state.camera_on:
        frame = show_frame_from_camera()
        if frame is not None:
            st.session_state.last_frame = frame
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Camera Preview", use_container_width=True)

            if st.button("SCAN & IDENTIFY"):
                live_face, _ = detect_face(frame)

                if live_face is None:
                    st.error("No face detected. Try again.")
                else:
                    found_user = identify_face(live_face)
                    if found_user != "UNKNOWN":
                        if already_marked_today(found_user):
                            st.warning(f"{found_user} is already marked present today.")
                        else:
                            st.session_state.student_name = found_user
                            st.session_state.app_step = "FINGER_VERIFY"
                            st.rerun()
                    else:
                        st.session_state.temp_img = frame
                        st.session_state.app_step = "REGISTRATION"
                        st.rerun()
        else:
            st.error("Could not read camera frame. Check webcam access.")

# STEP 1.5
elif st.session_state.app_step == "REGISTRATION":
    st.subheader("Step 1.5: Register New Student")
    st.error("Face not found in records.")
    if st.session_state.temp_img is not None:
        st.image(cv2.cvtColor(st.session_state.temp_img, cv2.COLOR_BGR2RGB), caption="Captured Preview", use_container_width=True)

    new_name = st.text_input("Enter Student Name").strip()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Register & Proceed"):
            if new_name:
                save_path = os.path.join(DB_FOLDER, f"{new_name}.jpg")
                cv2.imwrite(save_path, st.session_state.temp_img)
                st.session_state.student_name = new_name
                st.session_state.app_step = "FINGER_VERIFY"
                st.rerun()
            else:
                st.warning("Please enter a valid name.")

    with col2:
        if st.button("Retake Picture"):
            st.session_state.app_step = "FACE_SCAN"
            st.rerun()

# STEP 2
elif st.session_state.app_step == "FINGER_VERIFY":
    user = st.session_state.student_name
    st.subheader(f"Step 2: Verification for {user}")

    scanner_connected = is_scanner_actually_plugged_in()

    if scanner_connected:
        st.success("Fingerprint scanner detected.")
        st.info("Use fingerprint scan or fallback to PIN if needed.")

        if st.button("Scan Fingerprint"):
            with st.spinner("Reading fingerprint..."):
                time.sleep(1.5)

                match_success = True  # replace with real scanner result

                if match_success:
                    if already_marked_today(user):
                        st.warning(f"{user} is already marked present today.")
                    else:
                        entry = {
                            "Student_Name": user,
                            "Time": datetime.now().strftime("%I:%M %p"),
                            "Mode": "Fingerprint",
                            "Status": "Verified",
                        }
                        save_attendance(entry)
                        st.session_state.app_step = "DONE"
                        st.rerun()
                else:
                    st.error("Fingerprint not matched.")
    else:
        st.error("No fingerprint scanner detected.")
        st.warning("Using manual PIN verification.")

    pin = st.text_input("Faculty PIN", type="password")
    if st.button("Verify via PIN"):
        if pin == ADMIN_PIN:
            if already_marked_today(user):
                st.warning(f"{user} is already marked present today.")
            else:
                mode = "Manual-NoScanner" if not scanner_connected else "Manual-Fallback"
                entry = {
                    "Student_Name": user,
                    "Time": datetime.now().strftime("%I:%M %p"),
                    "Mode": mode,
                    "Status": "Verified",
                }
                save_attendance(entry)
                st.session_state.app_step = "DONE"
                st.rerun()
        else:
            st.error("Invalid PIN.")

    if st.button("Back"):
        st.session_state.app_step = "FACE_SCAN"
        st.rerun()

# STEP 3
elif st.session_state.app_step == "DONE":
    st.success(f"Attendance logged for {st.session_state.student_name}!")
    st.balloons()

    if st.button("Process Next Student"):
        st.session_state.app_step = "FACE_SCAN"
        st.session_state.student_name = None
        st.session_state.temp_img = None
        st.session_state.camera_on = False
        st.rerun()

# ATTENDANCE TABLE
st.divider()
st.caption(f"Activity Log: {datetime.now().strftime('%d %b %Y')}")

if os.path.exists(FILE_NAME):
    st.table(pd.read_csv(FILE_NAME).iloc[::-1])
else:
    st.info("No attendance recorded yet.")
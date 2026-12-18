import cv2
import numpy as np
import os
import subprocess
import tensorflow as tf
from keras.models import load_model
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import threading

# --- 1. Configurations & Paths ---
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(base_dir, 'models', 'psl_ann_model.h5')
task_path = os.path.join(base_dir, 'models', 'hand_landmarker.task')
classes_path = os.path.join(base_dir, 'data', 'processed', 'classes.npy')

print("Loading trained PSL AI Model Brain...")
model = load_model(model_path)
TARGET_SIGNS = np.load(classes_path)

print("Connecting to hand_landmarker.task inside the models folder...")
base_options = python.BaseOptions(model_asset_path=task_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# --- Text-to-Speech via Windows System.Speech (Non-Blocking) ---
tts_lock = threading.Lock()


def speak_text(text):
    def run_speech():
        with tts_lock:
            try:
                safe_text = str(text).replace("'", "''")
                ps_cmd = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.Speak('{safe_text}');"
                )
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as e:
                print("Speech Error:", e)

    threading.Thread(target=run_speech, daemon=True).start()


def normalize_hand(hand_landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords = coords - wrist
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords = coords / max_val
    return coords


def extract_live_features(detection_result):
    """Matches the exact wrist-normalized 126-feature structure used during training."""
    hand_0 = normalize_hand(detection_result.hand_landmarks[0])
    hand_1 = (
        normalize_hand(detection_result.hand_landmarks[1])
        if len(detection_result.hand_landmarks) > 1
        else np.zeros((21, 3), dtype=np.float32)
    )
    return np.concatenate([hand_0.flatten(), hand_1.flatten()])


cap = cv2.VideoCapture(0)
sentence = []
predictions = []
threshold = 0.70
last_spoken_word = ""
current_display_text = "Waiting for Sign..."
current_confidence = 0.0
is_uncertain = False

print("Activating Webcam Stream window safely...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Camera frame capture failure.")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)
    if avg_brightness < 60:
        cv2.putText(
            frame,
            "Warning: Low Lighting! Move to a brighter place.",
            (15, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    )
    detection_result = detector.detect(mp_image)

    if detection_result.hand_landmarks:
        keypoints = extract_live_features(detection_result)
        input_data = np.expand_dims(keypoints, axis=0)  # Shape: (1, 126)
        res = model.predict(input_data, verbose=0)

        confidence_scores = res.flatten()
        predicted_idx = int(np.argmax(confidence_scores))
        current_confidence = float(confidence_scores[predicted_idx])
        predictions.append(predicted_idx)

        # Predict instantly once 4 consecutive frames agree
        if len(predictions) >= 4 and np.all(np.array(predictions[-4:]) == predicted_idx):
            if current_confidence >= threshold:
                predicted_sign = str(TARGET_SIGNS[predicted_idx])
                current_display_text = f"{predicted_sign} ({current_confidence * 100:.1f}%)"
                is_uncertain = False
                print(f"Detected Live Sign: {predicted_sign} ({current_confidence * 100:.1f}%)")

                if len(sentence) == 0 or predicted_sign != sentence[-1]:
                    sentence.append(predicted_sign)
                    last_spoken_word = predicted_sign
                    speak_text(predicted_sign)
            else:
                current_display_text = f"Uncertain ({current_confidence * 100:.1f}%) - Hold Steady"
                is_uncertain = True

        if len(sentence) > 4:
            sentence = sentence[-4:]

        # Draw green hand landmarks
        for hand_landmarks in detection_result.hand_landmarks:
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
    else:
        predictions.clear()
        current_confidence = 0.0
        is_uncertain = False
        current_display_text = "Waiting for Sign..."

    # --- Color-Coded Top Status Bar ---
    if current_display_text == "Waiting for Sign...":
        bar_color = (245, 117, 16)
    elif is_uncertain or current_confidence < threshold:
        bar_color = (0, 140, 255)
    else:
        bar_color = (40, 140, 40)

    cv2.rectangle(frame, (0, 0), (w, 45), bar_color, -1)
    display_sentence = ' '.join(sentence)
    top_label = (
        f"SIGN: {current_display_text}"
        if not display_sentence
        else f"SIGN: {current_display_text}  |  [{display_sentence}]"
    )
    cv2.putText(
        frame,
        top_label,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Bottom Guidance Text
    cv2.putText(
        frame,
        "Press 'S' to Replay Sound | 'C' to Clear | 'Q' to Quit",
        (15, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.imshow('PSL Live Sign Translation Engine', frame)

    if cv2.getWindowProperty('PSL Live Sign Translation Engine', cv2.WND_PROP_VISIBLE) < 1:
        break

    key = cv2.waitKey(20) & 0xFF
    if key in (ord('s'), ord('S')):
        if last_spoken_word:
            print(f"Replaying Sound for: {last_spoken_word}")
            speak_text(last_spoken_word)

    elif key in (ord('c'), ord('C')):
        sentence.clear()
        predictions.clear()
        current_confidence = 0.0
        is_uncertain = False
        current_display_text = "Waiting for Sign..."
        print("Cleared predictions and history.")

    elif key in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()

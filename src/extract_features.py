import os
import cv2
import numpy as np
import mediapipe as mp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def normalize_hand(hand_landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords = coords - wrist
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords = coords / max_val
    return coords

def augment_landmarks(coords):
    augmented = [coords]
    # 1. Slight scale & shift variation
    scale = np.random.uniform(0.92, 1.08)
    noise = np.random.normal(0, 0.015, coords.shape)
    aug1 = coords * scale + noise
    max_v = np.max(np.abs(aug1))
    if max_v > 0:
        aug1 = aug1 / max_v
    augmented.append(aug1)

    # 2. Horizontal mirror (for left/right hand variation)
    aug2 = coords.copy()
    aug2[:, 0] = -aug2[:, 0]
    augmented.append(aug2)
    return augmented

def extract_and_clean_dataset():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'hand_landmarker.task')
    raw_data_dir = os.path.join(base_dir, 'data', 'raw')
    processed_data_dir = os.path.join(base_dir, 'data', 'processed')
    os.makedirs(processed_data_dir, exist_ok=True)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5
    )

    X_list, y_list = [], []
    skipped_images = 0

    print("Starting Data Cleaning & Feature Extraction...")

    with HandLandmarker.create_from_options(options) as landmarker:
        classes = sorted([d for d in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, d))])
        
        for sign_name in classes:
            sign_folder = os.path.join(raw_data_dir, sign_name)
            valid_count = 0

            for file_name in os.listdir(sign_folder):
                file_path = os.path.join(sign_folder, file_name)
                frame = cv2.imread(file_path)
                if frame is None:
                    skipped_images += 1
                    continue

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect(mp_image)

                if result.hand_landmarks:
                    # Process primary & secondary hands with normalization
                    hand_0 = normalize_hand(result.hand_landmarks[0])
                    hand_1 = normalize_hand(result.hand_landmarks[1]) if len(result.hand_landmarks) > 1 else np.zeros((21, 3), dtype=np.float32)

                    aug_h0 = augment_landmarks(hand_0)
                    aug_h1 = augment_landmarks(hand_1)

                    for h0, h1 in zip(aug_h0, aug_h1):
                        combined = np.concatenate([h0.flatten(), h1.flatten()])
                        X_list.append(combined)
                        y_list.append(sign_name)
                    valid_count += 1
                else:
                    skipped_images += 1

            print(f"Class '{sign_name}': {valid_count} clean images -> {valid_count * 3} samples")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)

    # Encode labels and save class mapping
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    np.save(os.path.join(processed_data_dir, 'classes.npy'), le.classes_)

    # 70% Train, 15% Validation, 15% Test Split (Teacher's Requirement)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y_encoded, test_size=0.30, random_state=42, stratify=y_encoded)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

    np.save(os.path.join(processed_data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(processed_data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(processed_data_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(processed_data_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(processed_data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(processed_data_dir, 'y_test.npy'), y_test)

    print(f"\nCleaning & Extraction Complete! Skipped noisy images: {skipped_images}")
    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]} | Classes: {len(le.classes_)}")

if __name__ == "__main__":
    extract_and_clean_dataset()

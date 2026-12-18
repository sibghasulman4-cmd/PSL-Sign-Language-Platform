import os
import time
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def slice_hands(arr):
    if arr.ndim == 3 and arr.shape[-1] == 258:
        return arr[:, :, 132:]
    return arr

def run_model_comparison():
    # compare_models.py is inside src/, so project root is one level up
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(project_root, "data", "processed")
    model_path = os.path.join(project_root, "models", "psl_ann_model.h5")

    X_train = slice_hands(np.load(os.path.join(processed_dir, "X_train.npy")))
    y_train = np.load(os.path.join(processed_dir, "y_train.npy"))
    X_test = slice_hands(np.load(os.path.join(processed_dir, "X_test.npy")))
    y_test = np.load(os.path.join(processed_dir, "y_test.npy"))

    print(f"X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
    print(f"X_test  shape: {X_test.shape}  | y_test  shape: {y_test.shape}")

    # Handle one-hot or string/numeric labels cleanly
    if y_train.ndim > 1 and y_train.shape[-1] > 1:
        y_train_cls = np.argmax(y_train, axis=-1)
        y_test_cls = np.argmax(y_test, axis=-1)
    else:
        le = LabelEncoder()
        y_train_cls = le.fit_transform(np.ravel(y_train))
        y_test_cls = le.transform(np.ravel(y_test))

    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    models = {
        "KNN (Baseline)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "SVM (RBF Kernel)": SVC(kernel="rbf", random_state=42),
    }

    print("\n" + "=" * 62)
    print("   MODEL COMPARISON RESULTS ON TEST SET (X_test / y_test)")
    print("=" * 62)

    for name, clf in models.items():
        print(f"Training & evaluating {name}...", flush=True)
        clf.fit(X_train_flat, y_train_cls)

        _ = clf.predict(X_test_flat[:1])
        start = time.perf_counter()
        preds = clf.predict(X_test_flat)
        end = time.perf_counter()

        acc = accuracy_score(y_test_cls, preds) * 100
        lat_ms = ((end - start) / len(X_test_flat)) * 1000
        print(f"{name:<20} | Accuracy: {acc:6.2f}% | Latency: {lat_ms:6.3f} ms/seq")

    ann_model = tf.keras.models.load_model(model_path, compile=False)

    _ = ann_model.predict(X_test[:1], verbose=0)
    start = time.perf_counter()
    ann_probs = ann_model.predict(X_test, verbose=0)
    end = time.perf_counter()

    ann_preds = np.argmax(ann_probs, axis=-1)
    ann_acc = accuracy_score(y_test_cls, ann_preds) * 100
    ann_lat_ms = ((end - start) / len(X_test)) * 1000

    print(f"{'Proposed ANN':<20} | Accuracy: {ann_acc:6.2f}% | Latency: {ann_lat_ms:6.3f} ms/seq")
    print("=" * 62)

if __name__ == "__main__":
    run_model_comparison()
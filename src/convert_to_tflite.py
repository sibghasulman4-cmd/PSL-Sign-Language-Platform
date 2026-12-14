import os
import numpy as np
import tensorflow as tf
from keras.models import load_model

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
h5_path = os.path.join(base_dir, 'models', 'psl_ann_model.h5')
tflite_path = os.path.join(base_dir, 'models', 'psl_ann_model.tflite')

TARGET_SIGNS = [
    'A', 'Alif', 'B', 'Bay', 'C', 'Come', 'D', 'Drink', 'E', 'Eat',
    'Father', 'Food', 'Go', 'Good', 'Hello', 'Help', 'Mother', 'No',
    'Pakistan', 'Pay', 'Please', 'School', 'Se', 'Sleep', 'Sorry', 'Stop',
    'Student', 'Te', 'Teacher', 'ThankYou', 'Water', 'Yes'
]

model = load_model(h5_path)
print("H5 Input Shape:", model.input_shape)
print("H5 Output Shape:", model.output_shape)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open(tflite_path, "wb") as f:
    f.write(tflite_model)

print("Saved TFLite model to:", tflite_path)

# --- Verify .tflite ---
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("TFLite Input Shape:", input_details[0]['shape'], "Dtype:", input_details[0]['dtype'])
print("TFLite Output Shape:", output_details[0]['shape'], "Dtype:", output_details[0]['dtype'])

dummy_input = np.zeros(input_details[0]['shape'], dtype=np.float32)
interpreter.set_tensor(input_details[0]['index'], dummy_input)
interpreter.invoke()
output_data = interpreter.get_tensor(output_details[0]['index']).flatten()

top_idx = int(np.argmax(output_data))
print("Dummy Test Top Sign:", TARGET_SIGNS[top_idx], "Score:", float(output_data[top_idx]))
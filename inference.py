import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from PIL import Image
import numpy as np
import os

# Load trained models and tokenizer
text_model = tf.keras.models.load_model('advisory_text_model.h5')
cnn_model = tf.keras.models.load_model('plant_disease_cnn_model.h5')
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

# Map of class indices to class names.
# You should save and load this dictionary when preparing/loading datasets.
class_map = {
    0: "Apple leaf",
    1: "Grape leaf",
    2: "Tomato leaf",
    # etc., match your actual dataset class names here
}

def predict_advisory(text):
    sequence = tokenizer.texts_to_sequences([text.lower()])
    padded = pad_sequences(sequence, maxlen=20)
    pred = text_model.predict(padded)[0][0]
    return "Pesticide advice" if pred > 0.5 else "Irrigation advice"

def predict_disease(image_path, class_map):
    if not os.path.exists(image_path):
        return f"Error: Image file not found at '{image_path}'"
    try:
        img = Image.open(image_path).convert('RGB').resize((128, 128))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        preds = cnn_model.predict(img_array)
        class_idx = np.argmax(preds)
        return class_map.get(class_idx, f"Unknown class index {class_idx}")
    except Exception as e:
        return f"Error processing image: {e}"

# Example usage for testing
print(predict_advisory("Should I use pesticide for wheat?"))

# Replace the path below with a real test image full path on your machine
test_image_path = r"C:\Users\Rohitasva Parashar\PycharmProjects\Krishi Mitra\PlantDoc-Dataset-master\test\Apple leaf\apple-leaf-14319997.jpg"
print(predict_disease(test_image_path, class_map))

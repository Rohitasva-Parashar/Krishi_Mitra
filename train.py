import os
import requests
import zipfile
import io
import pandas as pd
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
import pickle


# ------------- Step 1: Download Crop Advisory Data (Example CSV) -------------
def download_crop_advisory(url, save_path="advisory_data.csv"):
    print("Downloading crop advisory data...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(response.content)
        print(f"Saved advisory data to {save_path}")
    except Exception as e:
        print(f"Could not download advisory data: {e}")


# Use a placeholder or replace with actual advisory CSV URL if available
advisory_url = "https://raw.githubusercontent.com/sample/agri-advisory-data/main/advisory.csv"


# ------------- Step 2: Preprocess Advisory CSV Data -------------
def preprocess_advisory_text(csv_path):
    print("Loading and preprocessing advisory text data...")
    df = pd.read_csv(csv_path)
    df.dropna(subset=["crop", "advice"], inplace=True)
    df["crop"] = df["crop"].str.lower()
    df["advice"] = df["advice"].str.lower()
    # Add a mock label column for demo purposes (0 or 1 binary)
    df["label"] = df.index % 2
    print(f"Loaded {len(df)} records from advisory data")
    return df


# ------------- Step 3: Load & Preprocess PlantDoc Images -------------
def load_plantdoc_images(base_path, img_size=(128, 128)):
    print("Loading PlantDoc images for training...")
    data = []
    labels = []
    classes = sorted(os.listdir(base_path))
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    for cls in classes:
        cls_folder = os.path.join(base_path, cls)
        if os.path.isdir(cls_folder):
            for img_file in os.listdir(cls_folder):
                img_path = os.path.join(cls_folder, img_file)
                try:
                    img = Image.open(img_path).convert("RGB").resize(img_size)
                    img_array = np.array(img) / 255.0
                    data.append(img_array)
                    labels.append(class_to_idx[cls])
                except Exception as e:
                    print(f"Skipping image {img_path}: {e}")
    print(f"Loaded {len(data)} images from {len(classes)} classes.")
    return np.array(data), np.array(labels), class_to_idx


# ------------- Step 4: Train Text Classification Model (simple demo) -------------
def train_text_model(df):
    print("Training text classification model...")
    texts = df["advice"].values
    labels = df["label"].values
    tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=1000)
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded_seq = tf.keras.preprocessing.sequence.pad_sequences(sequences, maxlen=20)
    X_train, X_test, y_train, y_test = train_test_split(padded_seq, labels, test_size=0.2, random_state=42)
    model = tf.keras.Sequential([
        layers.Embedding(1000, 16, input_length=20),
        layers.GlobalAveragePooling1D(),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))
    print("Text model training complete.")

    # Save text model and tokenizer
    model.save('advisory_text_model.h5')
    print("Text model saved to advisory_text_model.h5")
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    print("Tokenizer saved to tokenizer.pkl")

    return model, tokenizer


# ------------- Step 5: Train CNN on PlantDoc Images -------------
def train_cnn_model(data, labels, num_classes):
    print("Training CNN model on images...")
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = tf.keras.utils.to_categorical(y_test, num_classes)
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=X_train.shape[1:]),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train_cat, epochs=5, validation_data=(X_test, y_test_cat))
    print("CNN model training complete.")

    # Save CNN model
    model.save('plant_disease_cnn_model.h5')
    print("CNN model saved to plant_disease_cnn_model.h5")

    return model


# ------------- Main Execution -------------
if __name__ == "__main__":
    # Download advisory data (optional - can comment if no real URL)
    # download_crop_advisory(advisory_url)

    # If advisory CSV exists, load and preprocess; else use mock data
    if os.path.exists("advisory_data.csv"):
        advisory_df = preprocess_advisory_text("advisory_data.csv")
    else:
        print("advisory_data.csv not found, creating mock advisory data")
        advisory_df = pd.DataFrame({
            "crop": ["wheat", "rice", "corn", "soybean"],
            "advice": [
                "Apply nitrogen fertilizer carefully.",
                "Water early in the morning.",
                "Use pesticides to control insects.",
                "Use balanced fertilizers for better yield."
            ],
            "label": [0, 1, 0, 1]
        })

    # Train the text advisory model
    text_model, tokenizer = train_text_model(advisory_df)

    # Load and train on PlantDoc dataset
    plantdoc_path = r"C:\Users\Rohitasva Parashar\PycharmProjects\Krishi Mitra\PlantDoc-Dataset-master\train"
    if os.path.exists(plantdoc_path):
        images, labels, class_map = load_plantdoc_images(plantdoc_path)
        cnn_model = train_cnn_model(images, labels, len(class_map))
    else:
        print(f"PlantDoc dataset path '{plantdoc_path}' not found. Please verify.")

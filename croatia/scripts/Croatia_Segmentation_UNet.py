#!/usr/bin/env python
# coding: utf-8

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Force CPU; avoid CUDA init errors

import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, Model
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint

# ---------------- Load config ----------------
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

data_path     = config["data_path"]
patients_root = config["patients_root"]
raw_subpath   = config["raw_subpath"]
mask_subpath  = config["mask_subpath"]
num_patients  = config["num_patients"]
output_path   = config["output_path"]

cfg_bs    = int(config.get("batch_size", 4))
cfg_epochs = int(config.get("epochs", 10))

# Make it lighter for CPU:
#   - shrink batch size
#   - cap epochs to 10
batch_size = max(1, cfg_bs // 8 or 1)   # e.g., 16 -> 2, 8 -> 1
epochs     = min(cfg_epochs, 10)

os.makedirs(output_path, exist_ok=True)

print(f"Using batch_size={batch_size}, epochs={epochs}")

# ---------------- Data loading ----------------
raw_images_data = []
masks_data      = []

for patient_num in range(1, num_patients + 1):

    patient_id      = f"patient{patient_num}"
    raw_images_path = os.path.join(data_path, patients_root, patient_id, raw_subpath)
    masks_path      = os.path.join(data_path, patients_root, patient_id, mask_subpath)

    if not os.path.exists(raw_images_path) or not os.path.exists(masks_path):
        print(f"Skipping {patient_id} - directories not found.")
        continue

    raw_files = sorted(os.listdir(raw_images_path))

    for raw_file in raw_files:
        if not (raw_file.endswith(".png") or raw_file.endswith(".jpg")):
            continue

        raw_image_path = os.path.join(raw_images_path, raw_file)
        mask_file      = raw_file
        mask_path      = os.path.join(masks_path, mask_file)

        if not os.path.exists(mask_path):
            # print(f"No mask for {raw_image_path}")
            continue

        raw_img  = cv2.imread(raw_image_path, cv2.IMREAD_COLOR)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if raw_img is None or mask_img is None:
            continue

        # Resize to 512 x 256 (H x W), consistent with other scripts
        raw_img_resized  = cv2.resize(raw_img, (256, 512), interpolation=cv2.INTER_AREA)
        mask_img_resized = cv2.resize(mask_img, (256, 512), interpolation=cv2.INTER_NEAREST)

        raw_images_data.append(raw_img_resized)
        masks_data.append(mask_img_resized)

    print(f"Patient {patient_num} Done")

raw_images_data = np.array(raw_images_data)
masks_data      = np.array(masks_data)

print(f"Number of samples: {len(raw_images_data)}")
print(f"Raw images shape: {raw_images_data.shape}")
print(f"Masks shape: {masks_data.shape}")

if len(raw_images_data) == 0:
    print("❌ No samples were loaded. Please check paths and filenames.")
    import sys
    sys.exit(1)

# ---------------- Preprocessing ----------------
X = raw_images_data.astype(np.float32) / 255.0     # (N, 512, 256, 3)
y = masks_data.astype(np.int32)                   # (N, 512, 256)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train shapes:", X_train.shape, y_train.shape)
print("Val shapes:", X_val.shape, y_val.shape)

# ---------------- Lightweight U-Net model ----------------
def unet_light(input_shape=(512, 256, 3), num_classes=8):
    inputs = layers.Input(input_shape)

    # Encoder (smaller)
    c1 = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    c1 = layers.Conv2D(32, 3, activation="relu", padding="same")(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(64, 3, activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(64, 3, activation="relu", padding="same")(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(128, 3, activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(128, 3, activation="relu", padding="same")(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # Bottleneck
    c4 = layers.Conv2D(256, 3, activation="relu", padding="same")(p3)
    c4 = layers.Dropout(0.5)(c4)
    c4 = layers.Conv2D(256, 3, activation="relu", padding="same")(c4)

    # Decoder
    u5 = layers.Conv2DTranspose(128, 2, strides=(2, 2), padding="same")(c4)
    u5 = layers.concatenate([u5, c3])
    c5 = layers.Conv2D(128, 3, activation="relu", padding="same")(u5)
    c5 = layers.Conv2D(128, 3, activation="relu", padding="same")(c5)

    u6 = layers.Conv2DTranspose(64, 2, strides=(2, 2), padding="same")(c5)
    u6 = layers.concatenate([u6, c2])
    c6 = layers.Conv2D(64, 3, activation="relu", padding="same")(u6)
    c6 = layers.Conv2D(64, 3, activation="relu", padding="same")(c6)

    u7 = layers.Conv2DTranspose(32, 2, strides=(2, 2), padding="same")(c6)
    u7 = layers.concatenate([u7, c1])
    c7 = layers.Conv2D(32, 3, activation="relu", padding="same")(u7)
    c7 = layers.Conv2D(32, 3, activation="relu", padding="same")(c7)

    outputs = layers.Conv2D(num_classes, (1, 1), activation="softmax")(c7)

    return Model(inputs=[inputs], outputs=[outputs])

model = unet_light(input_shape=(512, 256, 3), num_classes=8)
model.summary()

loss_fn = SparseCategoricalCrossentropy()
model.compile(optimizer="adam", loss=loss_fn, metrics=["accuracy"])

checkpoint_path = os.path.join(output_path, "best_unet_model_light.h5")

checkpoint_cb = ModelCheckpoint(
    checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epochs,
    batch_size=batch_size,
    callbacks=[checkpoint_cb],
    verbose=1
)

# ---------------- Save training history ----------------
history_df = pd.DataFrame(history.history)
history_csv_path = os.path.join(output_path, "training_history_unet_light.csv")
history_df.to_csv(history_csv_path, index=False)
print(f"Saved training history to: {history_csv_path}")

# ---------------- Load best model ----------------
best_model = tf.keras.models.load_model(
    checkpoint_path,
    compile=False
)

# ---------------- Inference on a sample image ----------------
sample_patient = "patient9"
sample_raw_dir = os.path.join(data_path, patients_root, sample_patient, raw_subpath)

sample_files = [f for f in os.listdir(sample_raw_dir)
                if f.endswith(".png") or f.endswith(".jpg")]
sample_files.sort()

if len(sample_files) == 0:
    print("No sample files found for visualization in:", sample_raw_dir)
else:
    sample_file = sample_files[0]
    image_path = os.path.join(sample_raw_dir, sample_file)

    input_image = Image.open(image_path).convert("RGB")
    input_image = input_image.resize((256, 512))

    input_image_array = np.array(input_image).astype(np.float32) / 255.0
    input_image_array = np.expand_dims(input_image_array, axis=0)  # (1, 512, 256, 3)

    predicted_mask = best_model.predict(input_image_array)
    predicted_mask_classes = np.argmax(predicted_mask[0], axis=-1)

    class_colors = np.array([
        [0, 0, 0],
        [255, 0, 0],
        [255, 255, 0],
        [255, 255, 255],
        [0, 0, 255],
        [0, 255, 255],
        [255, 0, 255],
        [0, 255, 0],
    ], dtype=np.uint8)

    colored_predicted_mask = class_colors[predicted_mask_classes]

    plt.figure(figsize=(10, 7))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(input_image)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Predicted Mask")
    plt.imshow(colored_predicted_mask)
    plt.axis("off")

    vis_path = os.path.join(output_path, "unet_light_sample_prediction.png")
    plt.tight_layout()
    plt.savefig(vis_path, dpi=150)
    plt.close()
    print(f"Saved sample prediction visualization to: {vis_path}")


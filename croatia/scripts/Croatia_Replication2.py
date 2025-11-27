#!/usr/bin/env python3
# coding: utf-8

import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint
from PIL import Image
import random

# ---------------- LOAD CONFIG ----------------
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

data_path = config["data_path"]
patients_root = config["patients_root"]
raw_subpath = config["raw_subpath"]
mask_subpath = config["mask_subpath"]
num_patients = config["num_patients"]
output_path = config["output_path"]

os.makedirs(output_path, exist_ok=True)

# ---------------- DATA PREPARATION ----------------
raw_images_data = []
masks_data = []

for patient_num in range(1, num_patients + 1):
    patient_id = f"patient{patient_num}"
    raw_images_path = os.path.join(data_path, patients_root, patient_id, raw_subpath)
    masks_path = os.path.join(data_path, patients_root, patient_id, mask_subpath)

    if not os.path.exists(raw_images_path) or not os.path.exists(masks_path):
        print(f"Skipping {patient_id} - directories not found.")
        continue

    raw_images = os.listdir(raw_images_path)
    for raw_image in raw_images:
        mask_name = raw_image
        raw_image_path = os.path.join(raw_images_path, raw_image)
        mask_path = os.path.join(masks_path, mask_name)

        if os.path.exists(mask_path):
            raw_img = cv2.imread(raw_image_path, cv2.IMREAD_COLOR)
            mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            # Resize
            raw_img_resized = cv2.resize(raw_img, (256, 512), interpolation=cv2.INTER_AREA)
            mask_img_resized = cv2.resize(mask_img, (256, 512), interpolation=cv2.INTER_NEAREST)

            # Augmentation (flip + small rotation)
            if random.random() < 0.2:
                raw_img_resized = cv2.flip(raw_img_resized, 1)
                mask_img_resized = cv2.flip(mask_img_resized, 1)

            if random.random() < 0.2:
                angle = random.uniform(-8, 8)
                center = (raw_img_resized.shape[1] // 2, raw_img_resized.shape[0] // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                raw_img_resized = cv2.warpAffine(raw_img_resized, rotation_matrix, (256, 512))
                mask_img_resized = cv2.warpAffine(mask_img_resized, rotation_matrix, (256, 512),
                                                  flags=cv2.INTER_NEAREST)

            raw_images_data.append(raw_img_resized)
            masks_data.append(mask_img_resized)

    print(f"Patient {patient_num} Done")

raw_images_data = np.array(raw_images_data)
masks_data = np.array(masks_data)

print(f"Samples: {len(raw_images_data)} | Raw: {raw_images_data.shape} | Masks: {masks_data.shape}")

# Convert raw to grayscale + normalize
raw_images_data_grayscale = raw_images_data[..., 0] / 255.0

# ---------------- MODEL ----------------
def unet_model(input_shape, num_classes):
    inputs = layers.Input(input_shape)

    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(p4)
    c5 = layers.Dropout(0.5)(c5)
    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(c5)

    u6 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(u6)

    u7 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u7)

    u8 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u8)

    u9 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u9)

    outputs = layers.Conv2D(num_classes, (1, 1), activation="softmax")(c9)

    return Model(inputs, outputs)


input_shape = (512, 256, 1)
num_classes = 9

model = unet_model(input_shape, num_classes)
model.compile(optimizer=Adam(learning_rate=config["learning_rate"]),
              loss=SparseCategoricalCrossentropy(),
              metrics=["accuracy"])

# ---------------- TRAINING ----------------
best_model_path = os.path.join(output_path, "best_unet_replication2.keras")
checkpoint = ModelCheckpoint(best_model_path, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1)

history = model.fit(
    raw_images_data_grayscale[..., np.newaxis],
    masks_data,
    batch_size=config["batch_size"],
    epochs=config["epochs"],
    validation_split=0.2,
    callbacks=[checkpoint]
)

# Save final model
final_model_path = os.path.join(output_path, "final_unet_replication2.keras")
model.save(final_model_path)
print(f"✅ Model saved to {final_model_path}")


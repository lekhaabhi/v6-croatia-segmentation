#!/usr/bin/env python
# coding: utf-8

import os
import random
import yaml

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Linux/headless
import matplotlib.pyplot as plt
import cv2
import albumentations as A  # pip install albumentations

# ==========================
# Load config
# ==========================
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

data_path     = config["data_path"]
patients_root = config["patients_root"]
raw_subpath   = config["raw_subpath"]
mask_subpath  = config["mask_subpath"]
num_patients  = config["num_patients"]
output_path   = config["output_path"]

os.makedirs(output_path, exist_ok=True)

# ==========================
# Data loading
# ==========================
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
            continue

        raw_img  = cv2.imread(raw_image_path, cv2.IMREAD_COLOR)   # (H, W, 3), uint8
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)   # (H, W), uint8

        if raw_img is None or mask_img is None:
            continue

        # Resize to 512 x 256 (H x W) like other scripts
        raw_img_resized  = cv2.resize(raw_img, (256, 512), interpolation=cv2.INTER_AREA)
        mask_img_resized = cv2.resize(mask_img, (256, 512), interpolation=cv2.INTER_NEAREST)

        # Light geometric augmentation (same as your original logic)
        if random.random() < 0.2:  # 20% chance horizontal flip
            raw_img_resized  = cv2.flip(raw_img_resized, 1)
            mask_img_resized = cv2.flip(mask_img_resized, 1)

        if random.random() < 0.2:  # 20% chance rotation
            angle  = random.uniform(-8, 8)
            center = (raw_img_resized.shape[1] // 2, raw_img_resized.shape[0] // 2)
            mat    = cv2.getRotationMatrix2D(center, angle, 1.0)
            raw_img_resized  = cv2.warpAffine(raw_img_resized, mat, (256, 512), flags=cv2.INTER_AREA)
            mask_img_resized = cv2.warpAffine(mask_img_resized, mat, (256, 512), flags=cv2.INTER_NEAREST)

        raw_images_data.append(raw_img_resized)
        masks_data.append(mask_img_resized)

    print(f"Patient {patient_num} Done")

raw_images_data = np.array(raw_images_data)   # (N, 512, 256, 3), uint8
masks_data      = np.array(masks_data)       # (N, 512, 256), uint8

print(f"Number of samples: {len(raw_images_data)}")
print(f"Raw images shape: {raw_images_data.shape}")
print(f"Masks shape: {masks_data.shape}")

# ==========================
# Class colors (for plotting)
# ==========================
class_colors = np.array([
    [0, 0, 0],       # 0
    [255, 0, 0],     # 1
    [255, 255, 0],   # 2
    [255, 255, 255], # 3
    [0, 0, 255],     # 4
    [0, 255, 255],   # 5
    [255, 0, 255],   # 6
    [0, 255, 0],     # 7
])
class_colors_rgb = class_colors / 255.0

# ==========================
# Representation BEFORE oversampling
# ==========================
unique_classes, class_counts = np.unique(masks_data, return_counts=True)
print("Pixel counts BEFORE oversampling:", class_counts)
print("Classes:", unique_classes)

num_images_per_class = {int(cls): 0 for cls in unique_classes}
for mask in masks_data:
    present = np.unique(mask)
    for cls in present:
        num_images_per_class[int(cls)] += 1

print("Image counts BEFORE oversampling:", num_images_per_class)

# Plot 1: Pixel distribution before
plt.figure(figsize=(8, 4))
plt.bar(unique_classes, class_counts, color=class_colors_rgb[unique_classes],
        edgecolor="black", linewidth=0.5)
plt.xlabel("Segmentation Class")
plt.ylabel("Pixel Count")
plt.title("Class Distribution in Mask Images (Before Oversampling)")
plt.xticks(unique_classes)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "minority_before_pixel_distribution.png"), dpi=150)
plt.close()

# Plot 2: Image counts per class before
classes      = list(num_images_per_class.keys())
image_counts = list(num_images_per_class.values())

plt.figure(figsize=(8, 4))
plt.bar(classes, image_counts, color=class_colors_rgb[classes],
        edgecolor="black", linewidth=0.5)
plt.xlabel("Segmentation Class")
plt.ylabel("Number of Images Containing Class")
plt.title("Images Containing Each Class (Before Oversampling)")
plt.xticks(classes)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "minority_before_image_distribution.png"), dpi=150)
plt.close()

# ==========================
# Prepare grayscale for augmentation
# ==========================
raw_images_gray = raw_images_data[..., 0].astype(np.uint8)  # (N, 512, 256), uint8

# ==========================
# Minority oversampling using Albumentations
# ==========================
augmentation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=20, p=0.5),
    A.RandomBrightnessContrast(p=0.2),
])

augmented_images = []
augmented_masks  = []

for img, mask in zip(raw_images_gray, masks_data):

    # ---- CRITICAL FIX: enforce uint8 for both ----
    img  = img.astype(np.uint8)
    mask = mask.astype(np.uint8)

    if 6 in mask or 7 in mask:   # augment minority classes only
        for _ in range(2):
            aug = augmentation(image=img, mask=mask)
            augmented_images.append(aug["image"].astype(np.uint8))
            augmented_masks.append(aug["mask"].astype(np.uint8))

# Append augmented samples
if len(augmented_images) > 0:
    augmented_images = np.array(augmented_images, dtype=np.uint8)
    augmented_masks  = np.array(augmented_masks, dtype=np.uint8)

    raw_images_gray = np.concatenate((raw_images_gray, augmented_images), axis=0).astype(np.uint8)
    masks_data      = np.concatenate((masks_data, augmented_masks), axis=0).astype(np.uint8)

print("After augmentation:")
print("raw_images_gray shape:", raw_images_gray.shape)
print("masks_data shape:", masks_data.shape)

# ==========================
# Representation AFTER oversampling
# ==========================
unique_classes, class_counts = np.unique(masks_data, return_counts=True)
print("Pixel counts AFTER oversampling:", class_counts)
print("Classes:", unique_classes)

num_images_per_class = {int(cls): 0 for cls in unique_classes}
for mask in masks_data:
    present = np.unique(mask)
    for cls in present:
        num_images_per_class[int(cls)] += 1

print("Image counts AFTER oversampling:", num_images_per_class)

# Plot 3: Pixel distribution after
plt.figure(figsize=(8, 4))
plt.bar(unique_classes, class_counts, color=class_colors_rgb[unique_classes],
        edgecolor="black", linewidth=0.5)
plt.xlabel("Segmentation Class")
plt.ylabel("Pixel Count")
plt.title("Class Distribution in Mask Images (After Oversampling)")
plt.xticks(unique_classes)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "minority_after_pixel_distribution.png"), dpi=150)
plt.close()

# Plot 4: Image counts per class after
classes      = list(num_images_per_class.keys())
image_counts = list(num_images_per_class.values())

plt.figure(figsize=(8, 4))
plt.bar(classes, image_counts, color=class_colors_rgb[classes],
        edgecolor="black", linewidth=0.5)
plt.xlabel("Segmentation Class")
plt.ylabel("Number of Images Containing Class")
plt.title("Images Containing Each Class (After Oversampling)")
plt.xticks(classes)
plt.tight_layout()
plt.savefig(os.path.join(output_path, "minority_after_image_distribution.png"), dpi=150)
plt.close()

print("✅ Minority oversampling completed and plots saved to:", output_path)


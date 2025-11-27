import numpy as np
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for headless/Linux
import matplotlib.pyplot as plt
from PIL import Image
import os
import cv2
import random
import seaborn as sns
from itertools import combinations
import yaml

# ========== Load Config ==========
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

data_path = config["data_path"]
patients_root = config["patients_root"]
raw_subpath = config["raw_subpath"]
mask_subpath = config["mask_subpath"]
num_patients = config["num_patients"]
output_path = config["output_path"]

# ========== Import Masks ==========
masks_data = []

for patient_num in range(1, num_patients + 1):
    patient_id = f"patient{patient_num}"
    masks_path = os.path.join(data_path, patients_root, patient_id, mask_subpath)

    for file_name in os.listdir(masks_path):
        if file_name.endswith(".png") or file_name.endswith(".jpg"):
            mask_path = os.path.join(masks_path, file_name)
            mask_image = Image.open(mask_path)
            mask_array = np.array(mask_image)

            masks_data.append(mask_array)

    print(f"Patient {patient_num} Done")

masks_data = np.array(masks_data)
print("Masks Data Shape:", masks_data.shape)

# ========== Class Colors ==========
class_colors = np.array([
    [0, 0, 0],       # Class 0: Black
    [255, 0, 0],     # Class 1: Red
    [255, 255, 0],   # Class 2: Yellow
    [255, 255, 255], # Class 3: White
    [0, 0, 255],     # Class 4: Blue
    [0, 255, 255],   # Class 5: Cyan
    [255, 0, 255],   # Class 6: Magenta
    [0, 255, 0],     # Class 7: Green
])
class_colors_rgb = class_colors / 255

# ========== Pixel Count per Class ==========
unique_classes, class_counts = np.unique(masks_data, return_counts=True)
unique_classes = unique_classes.astype(int)  # ✅ Ensure integer indices

print("Class counts:", dict(zip(unique_classes, class_counts)))

plt.figure(figsize=(8, 4))
plt.bar(
    unique_classes,
    class_counts,
    color=class_colors_rgb[unique_classes],
    edgecolor="black",
    linewidth=0.5,
)
plt.xlabel("Segmentation Class")
plt.ylabel("Pixel Count")
plt.title("Class Distribution in Mask Images")
plt.xticks(unique_classes)

# Save plot instead of showing it interactively
os.makedirs(output_path, exist_ok=True)
plot_path = os.path.join(output_path, "class_distribution.png")
plt.tight_layout()
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"Saved class distribution plot to: {plot_path}")


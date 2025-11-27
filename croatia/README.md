
# 📘 Croatia OCT Segmentation Pipeline — Updated CPU-Friendly Version

This project performs end-to-end OCT image segmentation using a multi-stage pipeline that includes:

- Data exploration (EDA)
- Minority class oversampling using Albumentations
- Lightweight U-Net segmentation model
- Replication experiments
- Evaluation

This README is updated to reflect all recent fixes, including dtype handling, CPU optimization, UNet simplification, and improvements to Albumentations.

---

## 📂 Project Structure

```bash
croatia_pipeline_local_updated/
│
├── main.py
├── config.yaml
├── output/                # Generated plots, predictions, logs
│
└── scripts/
    ├── Croatia_Masks_EDA.py
    ├── Croatia_MinorityTechniques.py
    ├── Croatia_Segmentation_UNet.py
    ├── Croatia_Replication2.py
    ├── Croatia_Replication3_LossFn.py
    └── Croatia_Evaluation1_1.py
```

---

## 🔧 Requirements

Install dependencies (adjust to your venv as needed):

```bash
pip install -r requirements.txt
# or manually:
pip install albumentations==1.3.1 opencv-python-headless numpy matplotlib tensorflow scikit-learn pillow pyyaml
```

---

## ⚙️ Configuration (`config.yaml`)

Edit `config.yaml` to match your dataset structure:

```yaml
data_path: /home/lekha/Desktop/croatia_pipeline_local_updated/data/24 patient-20250910T112855Z-1-001
patients_root: "24 patient"
raw_subpath: raw/labeled
mask_subpath: mask/number
output_path: ./output

num_patients: 24
batch_size: 16      # UNet script scales this down for CPU
epochs: 20          # UNet script caps this at 10
model: unet
```

Expected folder layout:

```bash
data/24 patient-.../
└── 24 patient/
    ├── patient1/
    │   ├── raw/labeled/*.png
    │   └── mask/number/*.png
    ├── patient2/
    └── ...
```

Raw and mask filenames must match exactly (same name, different folders).

---

## ▶️ Running the Pipeline

### Run the full pipeline

```bash
python3 main.py
```

### Run a specific step

```bash
python3 main.py --step 1   # EDA
python3 main.py --step 2   # Minority oversampling
python3 main.py --step 3   # Lightweight UNet segmentation
python3 main.py --step 4   # Replication 2
python3 main.py --step 5   # Replication 3 (loss fn)
python3 main.py --step 6   # Evaluation
```

---

## 🔍 Step-by-Step Description

### 1️⃣ `Croatia_Masks_EDA.py`

- Loads mask images for all patients.
- Computes pixel-wise label distribution across 8 classes.
- Uses non-interactive matplotlib backend (`Agg`), so it is safe on Linux/SSH.
- Saves:

  - `output/class_distribution.png`

---

### 2️⃣ `Croatia_MinorityTechniques.py` (UPDATED)

Goals:

- Inspect class imbalance at **image-level** and **pixel-level**.
- Perform **minority oversampling** using Albumentations for classes 6 and 7.
- Save all plots to `output/` (no blocking `plt.show()`).

Key implementation details:

- Loads raw color images and grayscale masks per patient using `config.yaml` paths.
- Resizes all images to **512 × 256** (H × W).
- Performs light geometric augmentation (flip + small rotation).
- Converts to grayscale for augmentation:

saves : 

- Before oversampling:

  - `output/minority_before_pixel_distribution.png`
  - `output/minority_before_image_distribution.png`

- After oversampling:

  - `output/minority_after_pixel_distribution.png`
  - `output/minority_after_image_distribution.png`

---

### 3️⃣ `Croatia_Segmentation_UNet.py` (UPDATED, CPU-friendly)

Goals:

- Train a **lightweight U-Net** for OCT segmentation on CPU.
- Avoid GPU/CUDA issues and out-of-memory crashes.

Key changes:

- Forces TensorFlow to use CPU:

  ```python
  import os
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  ```

- Loads raw/mask pairs using the same paths as EDA/minority scripts:

  ```python
  raw_images_path = os.path.join(data_path, patients_root, patient_id, raw_subpath)
  masks_path      = os.path.join(data_path, patients_root, patient_id, mask_subpath)
  mask_file       = raw_file  # exact filename match
  ```

- Resizes to **512 × 256** (H × W) and normalizes X to [0, 1].

- Splits into train/validation via `train_test_split`.

- Uses a **smaller U-Net** to avoid out-of-memory:

  ```python
  def unet_light(input_shape=(512, 256, 3), num_classes=8):
      # Encoder: 32 → 64 → 128
      # Bottleneck: 256
      # Decoder: symmetric upsampling
  ```

- Adjusts batch size and epochs for CPU:

  ```python
  cfg_bs    = int(config.get("batch_size", 4))
  cfg_epochs = int(config.get("epochs", 10))

  batch_size = max(1, cfg_bs // 8 or 1)   # e.g., 16 -> 2
  epochs     = min(cfg_epochs, 10)
  ```

- Uses `ModelCheckpoint` to save best weights:

  ```python
  best_unet_model_light.h5
  ```

- Saves training logs:

  ```bash
  output/training_history_unet_light.csv
  ```

- Generates a **sample prediction visualization** for one patient:

  ```bash
  output/unet_light_sample_prediction.png
  ```

All plots use `Agg` backend and are saved to disk; no GUI calls.

---

### 4️⃣ `Croatia_Replication2.py` / `Croatia_Replication3_LossFn.py`

These scripts:

- Reuse the dataset loading and preprocessing flow.
- Train alternative models / loss functions for replication of the original paper.
- May use different architectures or class-balanced loss for comparison.
- You can run them individually with:

  ```bash
  python3 main.py --step 4
  python3 main.py --step 5
  ```

---

### 5️⃣ `Croatia_Evaluation1_1.py`

- Loads trained models and predictions.
- Computes metrics such as IoU, Dice, pixel accuracy, etc.
- Summarizes performance across classes and runs.
- Generates evaluation plots and tables under `output/`.

---




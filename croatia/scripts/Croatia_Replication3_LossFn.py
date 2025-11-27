import yaml, os

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

data_path = config["data_path"]
patients_root = config["patients_root"]
raw_subpath = config["raw_subpath"]
mask_subpath = config["mask_subpath"]
num_patients = config["num_patients"]

for i in range(1, num_patients + 1):
    patient = f"patient{i}"
    base_raw_path = os.path.join(data_path, patients_root, patient, raw_subpath)
    base_mask_path = os.path.join(data_path, patients_root, patient, mask_subpath)
    # Use base_raw_path, base_mask_path in your code below

#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# removed google.colab import
drive.mount('/content/drive')


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os
import shutil
import tensorflow
from PIL import Image
import random


# # Sample Visuals

# In[ ]:


path = "/home/lekha/Downloads/croatia_pipeline_local_updated/data/24 patient-20250910T112855Z-1-001/24 patient/patient1/raw/labeled/patient1_raw0035.png"
image = cv2.imread(path)
plt.imshow(image)


# In[ ]:


path = "/home/lekha/Downloads/croatia_pipeline_local_updated/data/24 patient-20250910T112855Z-1-001/24 patient/patient1/mask/colour/patient1_raw0035.png"
image = cv2.imread(path)
plt.imshow(image)


# # Data Prep

# ## Loading

# With all 24 patients data

# In[ ]:


base_raw_path = "/content/drive/MyDrive/AROI - online/24 patient/{patient}/raw/labeled/"
base_mask_path = "/content/drive/MyDrive/AROI - online/24 patient/{patient}/mask/number/"

raw_images_data = []
masks_data = []

num_patients = 24


# In[ ]:


def load_images_and_masks(num_patients, base_raw_path, base_mask_path):
    raw_images_data = []
    masks_data = []

    for patient_num in range(1, num_patients + 1):
        patient_id = f"patient{patient_num}"
        raw_images_path = base_raw_path.format(patient=patient_id)
        masks_path = base_mask_path.format(patient=patient_id)

        if not os.path.exists(raw_images_path) or not os.path.exists(masks_path):
            print(f"Skipping {patient_id} - directories not found.")
            continue

        raw_images = os.listdir(raw_images_path)

        for image_name in raw_images:
            raw_image_path = os.path.join(raw_images_path, image_name)
            mask_path = os.path.join(masks_path, image_name)

            if os.path.exists(mask_path):
                raw_img = cv2.imread(raw_image_path, cv2.IMREAD_COLOR)
                mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

                if raw_img is not None and mask_img is not None:
                    raw_images_data.append(raw_img)
                    masks_data.append(mask_img)

        print(f"{patient_id} - Done")

    return raw_images_data, masks_data

raw_images, masks = load_images_and_masks(num_patients, base_raw_path, base_mask_path)


# ## Preprocessing

# In[ ]:


def preprocess_images(raw_images, masks, target_size=(256, 512)):
    raw_processed = []
    mask_processed = []

    for raw_img, mask_img in zip(raw_images, masks):

        # Resize
        raw_img_resized = cv2.resize(raw_img, target_size, interpolation=cv2.INTER_AREA)
        mask_img_resized = cv2.resize(mask_img, target_size, interpolation=cv2.INTER_NEAREST)

        # Augmentations
        if random.random() < 0.2:
            raw_img_resized = cv2.flip(raw_img_resized, 1)
            mask_img_resized = cv2.flip(mask_img_resized, 1)

        if random.random() < 0.2:
            angle = random.uniform(-8, 8)
            center = (target_size[0] // 2, target_size[1] // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            raw_img_resized = cv2.warpAffine(raw_img_resized, rotation_matrix, target_size, flags=cv2.INTER_AREA)
            mask_img_resized = cv2.warpAffine(mask_img_resized, rotation_matrix, target_size, flags=cv2.INTER_NEAREST)

        # Normalization
        raw_min = raw_img_resized.min()
        raw_max = raw_img_resized.max()
        if raw_max > raw_min:  # Avoid division by zero
            raw_img_resized = (raw_img_resized - raw_min) / (raw_max - raw_min)
        else:
            raw_img_resized = np.zeros_like(raw_img_resized, dtype=np.float32)

        raw_processed.append(raw_img_resized.astype(np.float32))
        mask_processed.append(mask_img_resized)

    return np.array(raw_processed), np.array(mask_processed)

raw_images_data, masks_data = preprocess_images(raw_images, masks)


# In[ ]:


print(f"Number of samples: {len(raw_images_data)}")
print(f"Raw images shape: {raw_images_data.shape}")
print(f"Masks shape: {masks_data.shape}")


# ## Raw Images to Grayscale

# Convert Raw images into grayscale, because THEY ARE !!

# In[ ]:


raw_images_data_grayscale = raw_images_data[..., 0]
raw_images_data_grayscale.shape


# In[ ]:


np.min(raw_images_data_grayscale), np.max(raw_images_data_grayscale)


# ## Train Test Split

# In[ ]:


from sklearn.model_selection import train_test_split


# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(raw_images_data_grayscale, masks_data, test_size=0.15, random_state=42)


# In[ ]:


X_train.shape, X_test.shape, y_train.shape, y_test.shape


# # MODEL

# In[ ]:


import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras import layers
from tensorflow.keras import backend as K
from tensorflow import keras


# ## Architecture:

# In[ ]:


def conv_block(x, filter_size, size, dropout, batch_norm=False):
    conv = layers.Conv2D(size, (filter_size, filter_size), padding="same")(x)
    if batch_norm is True:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)

    conv = layers.Conv2D(size, (filter_size, filter_size), padding="same")(conv)
    if batch_norm is True:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)

    if dropout > 0:
        conv = layers.Dropout(dropout)(conv)

    return conv

def repeat_elem(tensor, rep):
    return layers.Lambda(lambda x, repnum: K.repeat_elements(x, repnum, axis=3),
                          arguments={'repnum': rep})(tensor)

def gating_signal(input, out_size, batch_norm=False):
    x = layers.Conv2D(out_size, (1, 1), padding='same')(input)
    if batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def attention_block(x, gating, inter_shape):
    shape_x = K.int_shape(x)
    shape_g = K.int_shape(gating)

# Getting the x signal to the same shape as the gating signal
    theta_x = layers.Conv2D(inter_shape, (2, 2), strides=(2, 2), padding='same')(x)  # 16
    shape_theta_x = K.int_shape(theta_x)

# Getting the gating signal to the same number of filters as the inter_shape
    phi_g = layers.Conv2D(inter_shape, (1, 1), padding='same')(gating)
    upsample_g = layers.Conv2DTranspose(inter_shape, (3, 3),
                                 strides=(shape_theta_x[1] // shape_g[1], shape_theta_x[2] // shape_g[2]),
                                 padding='same')(phi_g)  # 16

    concat_xg = layers.add([upsample_g, theta_x])
    act_xg = layers.Activation('relu')(concat_xg)
    psi = layers.Conv2D(1, (1, 1), padding='same')(act_xg)
    sigmoid_xg = layers.Activation('sigmoid')(psi)
    shape_sigmoid = K.int_shape(sigmoid_xg)
    upsample_psi = layers.UpSampling2D(size=(shape_x[1] // shape_sigmoid[1], shape_x[2] // shape_sigmoid[2]))(sigmoid_xg)  # 32

    upsample_psi = repeat_elem(upsample_psi, shape_x[3])

    y = layers.multiply([upsample_psi, x])

    result = layers.Conv2D(shape_x[3], (1, 1), padding='same')(y)
    result_bn = layers.BatchNormalization()(result)
    return result_bn


def get_model (img_size, num_classes, dropout_rate=0.0, batch_norm=True):

    # network structure
    FILTER_NUM = 64 # number of basic filters for the first layer
    FILTER_SIZE = 3 # size of the convolutional filter
    UP_SAMP_SIZE = 2 # size of upsampling filters
    inputs = keras.Input(shape=img_size + (1,))

    # Downsampling layers

    conv_128 = conv_block(inputs, 3, 64, dropout_rate, batch_norm)
    pool_64 = layers.MaxPooling2D(pool_size=(2,2))(conv_128)

    conv_64 = conv_block(pool_64, 3, 128, dropout_rate, batch_norm)
    pool_32 = layers.MaxPooling2D(pool_size=(2,2))(conv_64)

    conv_32 = conv_block(pool_32, 3, 256, dropout_rate, batch_norm)
    pool_16 = layers.MaxPooling2D(pool_size=(2,2))(conv_32)

    conv_16 = conv_block(pool_16, 3, 512, dropout_rate, batch_norm)
    pool_8 = layers.MaxPooling2D(pool_size=(2,2))(conv_16)

    conv_8 = conv_block(pool_8, 3, 1024, dropout_rate, batch_norm)

    # Upsampling layers

    gating_16 = gating_signal(conv_8, 512, batch_norm)
    att_16 = attention_block(conv_16, gating_16, 512)
    up_16 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(conv_8)
    up_16 = layers.concatenate([up_16, att_16], axis=3)
    up_conv_16 = conv_block(up_16, 3, 512, dropout_rate, batch_norm)

    gating_32 = gating_signal(up_conv_16, 256, batch_norm)
    att_32 = attention_block(conv_32, gating_32, 256)
    up_32 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(up_conv_16)
    up_32 = layers.concatenate([up_32, att_32], axis=3)
    up_conv_32 = conv_block(up_32, 3, 256, dropout_rate, batch_norm)

    gating_64 = gating_signal(up_conv_32, 128, batch_norm)
    att_64 = attention_block(conv_64, gating_64, 128)
    up_64 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(up_conv_32)
    up_64 = layers.concatenate([up_64, att_64], axis=3)
    up_conv_64 = conv_block(up_64, 3, 128, dropout_rate, batch_norm)

    gating_128 = gating_signal(up_conv_64, 128, batch_norm)
    att_128 = attention_block(conv_128, gating_128, 128)
    up_128 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(up_conv_64)
    up_128 = layers.concatenate([up_128, att_128], axis=3)
    up_conv_128 = conv_block(up_128, 3, 128, dropout_rate, batch_norm)

    # 1*1 convolutional layers
    conv_final = layers.Conv2D(num_classes, kernel_size=(1,1))(up_conv_128)
    conv_final = layers.BatchNormalization(axis=3)(conv_final)
    conv_final = layers.Activation('softmax')(conv_final)

    # Model integration
    model = keras.Model(inputs, conv_final)
    return model


# ## Loss Function:

# In[ ]:


def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true = tf.one_hot(tf.cast(y_true, tf.int32), depth=tf.shape(y_pred)[-1])  # Convert labels to one-hot
    y_true = tf.cast(y_true, tf.float32)  # Ensure correct dtype

    intersection = tf.reduce_sum(y_true * y_pred)
    denominator = tf.reduce_sum(tf.square(y_true)) + tf.reduce_sum(tf.square(y_pred))

    return 1 - (2. * intersection + smooth) / (denominator + smooth)

def focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        y_true = tf.one_hot(tf.cast(y_true, tf.int32), depth=tf.shape(y_pred)[-1])  # Convert labels to one-hot
        y_true = tf.cast(y_true, tf.float32)

        y_pred = K.clip(y_pred, 1e-7, 1 - 1e-7)  # Prevent log(0)
        cross_entropy = -y_true * K.log(y_pred)
        weight = alpha * K.pow(1 - y_pred, gamma)
        return K.mean(weight * cross_entropy)

    return loss

def dice_focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        return dice_loss(y_true, y_pred) + focal_loss(alpha, gamma)(y_true, y_pred)

    return loss


# In[ ]:


img_size = (512, 256)
num_classes = 8

model = get_model(img_size, num_classes, dropout_rate=0.0, batch_norm=True)
model.compile(
    optimizer="adam",
    loss = dice_focal_loss(alpha=0.25, gamma=2.0),
    metrics=["accuracy"]
)

model.summary()


# ## Training

# In[ ]:


from tensorflow.keras.callbacks import ModelCheckpoint
best_model_path = "/content/drive/MyDrive/best_unet_model2_2.keras"
checkpoint = ModelCheckpoint(
    best_model_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


# In[ ]:


history = model.fit(
    X_train,
    y_train,
    batch_size=4,
    epochs=15,
    validation_split=0.2,
    callbacks=[checkpoint]
)


# In[ ]:


model.save("/content/drive/MyDrive/loss_model4_3.keras")


# In[ ]:


model.save("/content/drive/MyDrive/loss_model4_3.h5")
model.save("loss_model4_3.h5")


# # Post Processing Module:

# Topmost segment is always black and the bottom most is blue. Model sometimes predict patches of black within blue and vice versa. We know that whatever lies above red is black. And there cannot be patches of black within the major blue segment, and vice versa. So we create a rule based post processing technique that modifies the segmentation model's output mask, taking these into consideration

# In[ ]:


def post_process_segmentation(mask):

    height, width = mask.shape
    processed_mask = np.copy(mask)

    for col in range(width):
        # Find the red boundary (mask pixel value for Red = 1)
        red_boundary_row = np.where(processed_mask[:, col] == 1)[0]

        if len(red_boundary_row) > 0:
            red_boundary_row = red_boundary_row[0]  # Take the first occurrence of red in this column

            # Enforce black (0) above the red boundary
            processed_mask[:red_boundary_row, col] = 0

            # Below the red boundary, fix black between blue regions
            blue_rows = np.where(processed_mask[red_boundary_row + 1 :, col] == 4)[0] + red_boundary_row + 1

            if len(blue_rows) > 1:
                # Iterate through consecutive blue segments and fix any black in between
                for i in range(len(blue_rows) - 1):
                    start, end = blue_rows[i], blue_rows[i + 1]
                    # Replace black (0) with blue (4) between blue regions
                    processed_mask[start + 1 : end, col] = 4

    return processed_mask


# # TESTING

# In[ ]:


predictions = model.predict(X_test)
predictions.shape


# In[ ]:


predicted_labels = np.argmax(predictions, axis=-1)
predicted_labels.shape


# In[ ]:


np.unique(predicted_labels), np.unique(masks_data)


# In[ ]:


processed_predictions = np.array([post_process_segmentation(mask) for mask in predicted_labels])
processed_predictions.shape


# Intersection over Union:

# In[ ]:


def compute_iou(y_true, y_pred, num_classes=8):
    iou_scores = []
    for cls in range(num_classes):
        true_mask = (y_true == cls)
        pred_mask = (y_pred == cls)

        intersection = np.logical_and(true_mask, pred_mask).sum()
        union = np.logical_or(true_mask, pred_mask).sum()

        if union == 0:
            iou_scores.append(float('nan'))  # Avoid division by zero
        else:
            iou_scores.append(intersection / union)

    return iou_scores


# In[ ]:


iou_scores = compute_iou(y_test, processed_predictions)
iou_scores, np.mean(iou_scores)


# Pixel Accuracy:

# In[ ]:


pixel_accuracy = np.mean(y_test == processed_predictions)
print(f"Pixel Accuracy: {pixel_accuracy:.4f}")


# DICE:

# In[ ]:


def dice_coefficient(y_true, y_pred, num_classes=8):
    dice_scores = []
    for cls in range(num_classes):
        true_mask = (y_true == cls)
        pred_mask = (y_pred == cls)

        intersection = np.logical_and(true_mask, pred_mask).sum()
        dice = (2. * intersection) / (true_mask.sum() + pred_mask.sum() + 1e-7)

        dice_scores.append(dice)

    return dice_scores


# In[ ]:


dice_scores = dice_coefficient(y_test, processed_predictions)
dice_scores, np.mean(dice_scores)


# # Sample Image Check

# ## From same Dataset

# In[ ]:


image_path = "/content/drive/MyDrive/AROI - online/24 patient/patient9/raw/labeled/patient9_raw0036.png"
mask_path = "/content/drive/MyDrive/AROI - online/24 patient/patient9/mask/colour/patient9_raw0036.png"
input_image = Image.open(image_path).convert("L")
input_image = input_image.resize((256, 512))
plt.imshow(input_image, cmap='gray')


# In[ ]:


X_train[0].shape


# In[ ]:


input_image_array = np.array(input_image) / 255.0
input_image_array = np.expand_dims(input_image_array, axis = 0) # Add batch dimension


# In[ ]:


print(np.min(input_image_array))
print(np.max(input_image_array))
input_image_array.shape, input_image_array.dtype


# In[ ]:


print("Model Input Shape:", model.input_shape)
print("Input Image Shape:", input_image_array.shape)


# In[ ]:


predicted_mask = model.predict(input_image_array)
predicted_mask.shape


# In[ ]:


predicted_mask_classes = np.argmax(predicted_mask[0], axis=-1)
predicted_mask_classes.shape


# In[ ]:


post_processed_mask = post_process_segmentation(predicted_mask_classes)
post_processed_mask.shape


# In[ ]:


np.max(predicted_mask_classes)


# In[ ]:


class_colors = np.array([
    [0, 0, 0],       # Class 0: Black
    [255, 0, 0],     # Class 1: Red
    [255, 255, 0],   # Class 2: Yellow
    [0,255,0],       # Class 3: Green
    [0, 0, 255],     # Class 4: Blue
    [0, 255, 255],   # Class 5: Cyan
    [255, 0, 255],   # Class 6: Magenta
    [255, 255, 255], # Class 7: White
], dtype=np.uint8)

# Map the classes to colors
colored_predicted_mask = class_colors[predicted_mask_classes]  # Shape: (1024, 512, 3)
colored_post_processed_mask = class_colors[post_processed_mask]
ground_truth_mask = np.array(Image.open(mask_path))


# In[ ]:


plt.figure(figsize=(10, 5))

# Original grayscale scan
plt.subplot(1, 4, 1)
plt.title("Scan")
plt.imshow(input_image, cmap="gray")
plt.axis("off")

# Ground truth mask
plt.subplot(1, 4, 2)
plt.title("Ground Truth Mask")
plt.imshow(ground_truth_mask)
plt.axis("off")

# Predicted mask
plt.subplot(1, 4, 3)
plt.title("Predicted Mask")
plt.imshow(colored_predicted_mask)
plt.axis("off")

# Post-processed mask
plt.subplot(1, 4, 4)
plt.title("Post-Processed Mask")
plt.imshow(colored_post_processed_mask)
plt.axis("off")

plt.tight_layout()
plt.show()


# ## From Rady's DICOM

# ### Init

# #### DICOM

# In[ ]:


get_ipython().system('pip install pydicom')
import pydicom


# In[ ]:


dicom_path = "/content/JAYAN01A_oct_0.dcm"
dicom_data = pydicom.dcmread(dicom_path)
dicom_data


# In[ ]:


images = dicom_data.pixel_array


# In[ ]:


fig, axes = plt.subplots(1, 3, figsize=(12, 4))
frame_indices = [0, len(images) // 2, len(images) - 1]

for i, idx in enumerate(frame_indices):
    axes[i].imshow(images[idx], cmap="gray")
    axes[i].axis("off")
    axes[i].set_title(f"Frame {idx+1}")

plt.show()


# #### MODEL:

# In[ ]:


from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras import layers
from tensorflow.keras import backend as K
from tensorflow import keras


# In[ ]:


def conv_block(x, filter_size, size, dropout, batch_norm=False):
    conv = layers.Conv2D(size, (filter_size, filter_size), padding="same")(x)
    if batch_norm is True:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)

    conv = layers.Conv2D(size, (filter_size, filter_size), padding="same")(conv)
    if batch_norm is True:
        conv = layers.BatchNormalization(axis=3)(conv)
    conv = layers.Activation("relu")(conv)

    if dropout > 0:
        conv = layers.Dropout(dropout)(conv)

    return conv

def repeat_elem(tensor, rep):
    return layers.Lambda(lambda x, repnum: K.repeat_elements(x, repnum, axis=3),
                          arguments={'repnum': rep})(tensor)

def gating_signal(input, out_size, batch_norm=False):
    x = layers.Conv2D(out_size, (1, 1), padding='same')(input)
    if batch_norm:
        x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

def attention_block(x, gating, inter_shape):
    shape_x = K.int_shape(x)
    shape_g = K.int_shape(gating)

# Getting the x signal to the same shape as the gating signal
    theta_x = layers.Conv2D(inter_shape, (2, 2), strides=(2, 2), padding='same')(x)  # 16
    shape_theta_x = K.int_shape(theta_x)

# Getting the gating signal to the same number of filters as the inter_shape
    phi_g = layers.Conv2D(inter_shape, (1, 1), padding='same')(gating)
    upsample_g = layers.Conv2DTranspose(inter_shape, (3, 3),
                                 strides=(shape_theta_x[1] // shape_g[1], shape_theta_x[2] // shape_g[2]),
                                 padding='same')(phi_g)  # 16

    concat_xg = layers.add([upsample_g, theta_x])
    act_xg = layers.Activation('relu')(concat_xg)
    psi = layers.Conv2D(1, (1, 1), padding='same')(act_xg)
    sigmoid_xg = layers.Activation('sigmoid')(psi)
    shape_sigmoid = K.int_shape(sigmoid_xg)
    upsample_psi = layers.UpSampling2D(size=(shape_x[1] // shape_sigmoid[1], shape_x[2] // shape_sigmoid[2]))(sigmoid_xg)  # 32

    upsample_psi = repeat_elem(upsample_psi, shape_x[3])

    y = layers.multiply([upsample_psi, x])

    result = layers.Conv2D(shape_x[3], (1, 1), padding='same')(y)
    result_bn = layers.BatchNormalization()(result)
    return result_bn


def get_model (img_size, num_classes, dropout_rate=0.0, batch_norm=True):

    # network structure
    FILTER_NUM = 64 # number of basic filters for the first layer
    FILTER_SIZE = 3 # size of the convolutional filter
    UP_SAMP_SIZE = 2 # size of upsampling filters
    inputs = keras.Input(shape=img_size + (1,))

    # Downsampling layers

    conv_128 = conv_block(inputs, 3, 64, dropout_rate, batch_norm)
    pool_64 = layers.MaxPooling2D(pool_size=(2,2))(conv_128)

    conv_64 = conv_block(pool_64, 3, 128, dropout_rate, batch_norm)
    pool_32 = layers.MaxPooling2D(pool_size=(2,2))(conv_64)

    conv_32 = conv_block(pool_32, 3, 256, dropout_rate, batch_norm)
    pool_16 = layers.MaxPooling2D(pool_size=(2,2))(conv_32)

    conv_16 = conv_block(pool_16, 3, 512, dropout_rate, batch_norm)
    pool_8 = layers.MaxPooling2D(pool_size=(2,2))(conv_16)

    conv_8 = conv_block(pool_8, 3, 1024, dropout_rate, batch_norm)

    # Upsampling layers

    gating_16 = gating_signal(conv_8, 512, batch_norm)
    att_16 = attention_block(conv_16, gating_16, 512)
    up_16 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(conv_8)
    up_16 = layers.concatenate([up_16, att_16], axis=3)
    up_conv_16 = conv_block(up_16, 3, 512, dropout_rate, batch_norm)

    gating_32 = gating_signal(up_conv_16, 256, batch_norm)
    att_32 = attention_block(conv_32, gating_32, 256)
    up_32 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(up_conv_16)
    up_32 = layers.concatenate([up_32, att_32], axis=3)
    up_conv_32 = conv_block(up_32, 3, 256, dropout_rate, batch_norm)

    gating_64 = gating_signal(up_conv_32, 128, batch_norm)
    att_64 = attention_block(conv_64, gating_64, 128)
    up_64 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(up_conv_32)
    up_64 = layers.concatenate([up_64, att_64], axis=3)
    up_conv_64 = conv_block(up_64, 3, 128, dropout_rate, batch_norm)

    gating_128 = gating_signal(up_conv_64, 128, batch_norm)
    att_128 = attention_block(conv_128, gating_128, 128)
    up_128 = layers.UpSampling2D(size=(2, 2), data_format="channels_last")(up_conv_64)
    up_128 = layers.concatenate([up_128, att_128], axis=3)
    up_conv_128 = conv_block(up_128, 3, 128, dropout_rate, batch_norm)

    # 1*1 convolutional layers
    conv_final = layers.Conv2D(num_classes, kernel_size=(1,1))(up_conv_128)
    conv_final = layers.BatchNormalization(axis=3)(conv_final)
    conv_final = layers.Activation('softmax')(conv_final)

    # Model integration
    model = keras.Model(inputs, conv_final)
    return model


# In[ ]:


img_size = (512, 256)
num_classes = 8

model = get_model(img_size, num_classes, dropout_rate=0.0, batch_norm=True)
model.compile(
    optimizer="adam",
    loss = dice_focal_loss(alpha=0.25, gamma=2.0),
    metrics=["accuracy"]
)


# In[ ]:


weights_path = "/content/drive/MyDrive/best_unet_model2_2.keras"
model.load_weights(weights_path)


# ### Pred

# In[ ]:


image = images[0]
image = np.array(image, dtype=np.float32)

raw_min = image.min()
raw_max = image.max()
if raw_max > raw_min:  # Avoid division by zero
    image = (image - raw_min) / (raw_max - raw_min)
else:
    image = np.zeros_like(image, dtype=np.float32)

# Resize to (256, 512)
resized_image = cv2.resize(image, (256,512), interpolation=cv2.INTER_AREA)
print(resized_image.dtype)

# Display the resized image
plt.figure(figsize=(6, 6))
plt.imshow(resized_image, cmap="gray")
plt.axis("off")
plt.title("Resized OCT Frame (256, 512)")
plt.show()


# In[ ]:


#resized_image = np.expand_dims(resized_image, axis=-1)
resized_image = np.expand_dims(resized_image, axis=0)
resized_image.shape, resized_image.dtype


# In[ ]:


print(np.min(resized_image))
print(np.max(resized_image))


# In[ ]:


predictions = model.predict(resized_image)
predictions.shape


# In[ ]:


predicted_labels = np.argmax(predictions, axis=-1)
predicted_labels.shape


# In[ ]:


np.unique(predicted_labels)


# In[ ]:


class_colors = np.array([
    [0, 0, 0],       # Class 0: Black
    [255, 0, 0],     # Class 1: Red
    [255, 255, 0],   # Class 2: Yellow
    [0,255,0],       # Class 3: Green
    [0, 0, 255],     # Class 4: Blue
    [0, 255, 255],   # Class 5: Cyan
    [255, 0, 255],   # Class 6: Magenta
    [255, 255, 255], # Class 7: White
], dtype=np.uint8)

# Map the classes to colors
colored_predicted_mask = class_colors[predicted_labels]
colored_predicted_mask.shape


# In[ ]:


grayscale_image = resized_image.squeeze()
colored_predicted_mask = colored_predicted_mask.squeeze()
grayscale_image.shape, colored_predicted_mask.shape


# In[ ]:


# Create a subplot with 1 row and 2 columns
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

# Plot grayscale image
axes[0].imshow(grayscale_image, cmap="gray")  # Use 'gray' colormap
axes[0].axis("off")
axes[0].set_title("Resized Grayscale Image")

# Plot RGB mask
axes[1].imshow(colored_predicted_mask)  # No colormap, already RGB
axes[1].axis("off")
axes[1].set_title("Predicted Mask")

# Show the subplot
plt.tight_layout()
plt.show()


# In[ ]:





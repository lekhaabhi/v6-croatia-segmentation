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


# # Test Data Prep

# In[ ]:



raw_images_data = []
masks_data = []

num_patients = 24


# In[ ]:


for patient_num in range(1, num_patients + 1):

    patient_id = f"patient{patient_num}"
    raw_images_path = base_raw_path.format(patient=patient_id)
    masks_path = base_mask_path.format(patient=patient_id)

    # Check if the directories exist
    if not os.path.exists(raw_images_path) or not os.path.exists(masks_path):
        print(f"Skipping {patient_id} - directories not found.")
        continue

    raw_images = os.listdir(raw_images_path)
    for raw_image in raw_images:

        # So that only random 20% of the scans go to our test dataset
        if random.random() > 0.05:
            continue

        mask_name = raw_image
        raw_image_path = os.path.join(raw_images_path, raw_image)
        mask_path = os.path.join(masks_path, mask_name)

        if os.path.exists(mask_path):

            raw_img = cv2.imread(raw_image_path, cv2.IMREAD_COLOR)
            mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            # Resize to 512 x 256
            raw_img_resized = cv2.resize(raw_img, (256, 512), interpolation=cv2.INTER_AREA)
            mask_img_resized = cv2.resize(mask_img, (256, 512), interpolation=cv2.INTER_NEAREST)

            # Append to the lists
            raw_images_data.append(raw_img_resized)
            masks_data.append(mask_img_resized)

    print("Patient", patient_num, "Done")

# Convert lists to NumPy arrays for easier processing
raw_images_data = np.array(raw_images_data)
masks_data = np.array(masks_data)


# In[ ]:


print(f"Number of samples: {len(raw_images_data)}")
print(f"Raw images shape: {raw_images_data.shape}")
print(f"Masks shape: {masks_data.shape}")


# # Preprocessing Inputs

# Raw Images to Grayscale

# In[ ]:


raw_images_data = raw_images_data[..., 0]
raw_images_data.shape


# Normalize

# In[ ]:


raw_images_data = raw_images_data / 255.0


# # EVALUATION

# We will measure the following evaluation metrics:
# 
# 1.   Test Accuracy
# 2.   IOU (per class)
# 
# 

# # Vanilla UNet

# In[ ]:


model = tensorflow.keras.models.load_model("/content/drive/MyDrive/best_unet_model1.keras")


# In[ ]:


model.input_shape


# In[ ]:


predictions = model.predict(raw_images_data)
predictions.shape


# In[ ]:


predicted_labels = np.argmax(predictions, axis=-1)
predicted_labels.shape


# In[ ]:


np.unique(predicted_labels), np.unique(masks_data)


# ### Post Processing

# In[ ]:





# In[ ]:





# # UNET + PreProcessing

# ## Prediction

# In[ ]:


model = tensorflow.keras.models.load_model("/content/drive/MyDrive/best_.keras")


# In[ ]:


model.input_shape


# In[ ]:


predictions = model.predict(raw_images_data)


# In[ ]:


predictions.shape


# In[ ]:


predicted_labels = np.argmax(predictions, axis=-1)
predicted_labels.shape


# In[ ]:


np.unique(predicted_labels), np.unique(masks_data)


# ## Post Processing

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


# In[ ]:


processed_predictions = np.array([post_process_segmentation(mask) for mask in predicted_labels])
processed_predictions.shape


# ## Intersection over Union (IOU)

# In[ ]:


def compute_iou(y_true, y_pred, num_classes=9):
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


compute_iou(masks_data, processed_predictions)


# ## Pixel Accuracy

# In[ ]:


pixel_accuracy = np.mean(masks_data == processed_predictions)
print(f"Pixel Accuracy: {pixel_accuracy:.4f}")


# ## Dice Coefficient

# In[ ]:


def dice_coefficient(y_true, y_pred, num_classes=9):
    dice_scores = []
    for cls in range(num_classes):
        true_mask = (y_true == cls)
        pred_mask = (y_pred == cls)

        intersection = np.logical_and(true_mask, pred_mask).sum()
        dice = (2. * intersection) / (true_mask.sum() + pred_mask.sum() + 1e-7)

        dice_scores.append(dice)

    return np.mean(dice_scores)


# In[ ]:


dice_score = dice_coefficient(masks_data, processed_predictions)
print(f"Mean Dice Coefficient: {dice_score:.4f}")


# # Attention Enhanced U-Net (Croatia Paper)

# ## Load Model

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
num_classes = 9

model = get_model(img_size, num_classes, dropout_rate=0.0, batch_norm=True)
model.compile(
    optimizer="adam",
    loss=tensorflow.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=["accuracy"]
)


# In[ ]:


weights_path = "/content/drive/MyDrive/best_attn_model3.keras"
model.load_weights(weights_path)


# ## Prediction

# In[ ]:


predictions = model.predict(raw_images_data)
predictions.shape


# In[ ]:


predicted_labels = np.argmax(predictions, axis=-1)
predicted_labels.shape


# In[ ]:


np.unique(predicted_labels), np.unique(masks_data)


# ## Post Processing

# In[ ]:


processed_predictions = np.array([post_process_segmentation(mask) for mask in predicted_labels])
processed_predictions.shape


# ## Evaluation

# In[ ]:


compute_iou(masks_data, processed_predictions)


# In[ ]:


pixel_accuracy = np.mean(masks_data == processed_predictions)
print(f"Pixel Accuracy: {pixel_accuracy:.4f}")


# In[ ]:


dice_score = dice_coefficient(masks_data, processed_predictions)
print(f"Mean Dice Coefficient: {dice_score:.4f}")


# In[ ]:





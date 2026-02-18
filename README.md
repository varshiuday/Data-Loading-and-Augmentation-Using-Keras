# Data-Loading-and-Augmentation-Using-Keras
# Module 1: Data Loading and Augmentation Using Keras

import os
import random
import numpy as np
from glob import glob
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Define directories
base_dir = './images_dataSAT/'
dir_non_agri = os.path.join(base_dir, 'class_0_non_agri/')
dir_agri = os.path.join(base_dir, 'class_1_agri/')

# -------------------------------
# Task 1: Create list of all image paths for both folders
# -------------------------------
all_image_paths = sorted(glob(os.path.join(dir_non_agri, '*')) +
                         glob(os.path.join(dir_agri, '*')))
print("Total images:", len(all_image_paths))

# -------------------------------
# Task 2: Create temp list with image paths and labels, select 5 randomly
# -------------------------------
# Assign labels: 0 = non-agri, 1 = agri
labels_non_agri = [0] * len(glob(os.path.join(dir_non_agri, '*')))
labels_agri = [1] * len(glob(os.path.join(dir_agri, '*')))

# Zip paths and labels
temp = list(zip(all_image_paths, labels_non_agri + labels_agri))

# Randomly select 5 images
sample = random.sample(temp, 5)
for path, label in sample:
    print("Path:", path, "| Label:", label)

# -------------------------------
# Task 3: Custom data generator (batch_size=8)
# -------------------------------
def custom_data_generator(data, batch_size=8, target_size=(128,128)):
    while True:
        batch_paths = random.sample(data, batch_size)
        batch_images = []
        batch_labels = []
        for img_path, label in batch_paths:
            img = load_img(img_path, target_size=target_size)
            img_array = img_to_array(img) / 255.0
            batch_images.append(img_array)
            batch_labels.append(label)
        yield np.array(batch_images), np.array(batch_labels)

# Generate one batch
generator = custom_data_generator(temp, batch_size=8)
X_batch, y_batch = next(generator)
print("Batch shape:", X_batch.shape, y_batch)

# -------------------------------
# Task 4: Create validation data using batch size of 8
# -------------------------------
# For simplicity, use 20% of data for validation
val_size = int(0.2 * len(temp))
val_data = temp[:val_size]
val_generator = custom_data_generator(val_data, batch_size=8)
X_val, y_val = next(val_generator)
print("Validation batch shape:", X_val.shape, y_val)

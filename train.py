# ============================================================
# LIBRARIES REQUIRED FOR BRAIN TUMOUR DETECTION
# ============================================================

# Operating system and file handling
import os

# Numerical operations
import numpy as np

# Data handling
import pandas as pd

# Image processing
from PIL import Image

# Data visualization
import matplotlib.pyplot as plt
import seaborn as sns

# TensorFlow
import tensorflow as tf

# Keras model and layers
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)

# Image data preprocessing and augmentation
from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator,
    load_img,
    img_to_array
)

# Model training callbacks
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# Model evaluation
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Random seed
import random

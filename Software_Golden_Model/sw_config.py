import os

IMG_DIR = '/content/datasets/train2014'
NUM_TASKS = 14
EMBED_DIM = 16
ROI_SIZE = 7
USE_CBAM = True

# Increased Resolution for MobileNetV2!
IMG_SIZE = 320

BATCH_SIZE = 32
NUM_EPOCHS = 5
USE_AMP = True
NUM_WORKERS = 4

FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0

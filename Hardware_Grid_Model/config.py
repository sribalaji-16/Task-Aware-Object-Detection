import os

# Model Spatial Geometry
IMG_SIZE = 224
NUM_TASKS = 14
USE_CBAM = True
GRID_SIZE = 14         # 14x14 Upgraded Grid Resolution
EMBED_DIM = 16         # Task embedding dimension for FiLM
ROI_SIZE = 7

# Hyperparameters & Pipeline Tuning
BATCH_SIZE = 16        # Halved to 16 per GPU to relieve the CPU
NUM_EPOCHS = 30        # Extended training window for full geometric convergence
USE_AMP = True
NUM_WORKERS = 2        # 2 workers per DDP process × 2 processes = 4 total streams (Safe)

# Focal Loss Parameters
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0

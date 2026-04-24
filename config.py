"""
Configuration file for ECG Arrhythmia Detection System
Contains all hyperparameters and settings
"""

import os

# ============================================================================
# DATA CONFIGURATION
# ============================================================================

# Path to MIT-BIH Arrhythmia Database
DATA_DIR = "/Users/osamaahmed/Desktop/ECG/mit-bih-arrhythmia-database-1.0.0"

# Sampling frequency of MIT-BIH database (Hz)
SAMPLING_FREQ = 360

# Window size for ECG segments (samples)
# 180 samples = 0.5 seconds at 360 Hz, captures complete heartbeat
WINDOW_SIZE = 180

# Number of samples before and after R-peak
BEFORE_PEAK = 90
AFTER_PEAK = 90

# ============================================================================
# AAMI CLASSIFICATION MAPPING
# ============================================================================

# Original MIT-BIH annotations to AAMI standard classes
# AAMI EC57 standard: 5 classes
AAMI_CLASSES = ['N', 'S', 'V', 'F', 'Q']
NUM_CLASSES = len(AAMI_CLASSES)

# Mapping from MIT-BIH beat annotations to AAMI classes
BEAT_TO_AAMI = {
    # Normal beats (N)
    'N': 0,   # Normal beat
    'L': 0,   # Left bundle branch block beat
    'R': 0,   # Right bundle branch block beat
    'e': 0,   # Atrial escape beat
    'j': 0,   # Nodal (junctional) escape beat
    
    # Supraventricular ectopic beats (S)
    'A': 1,   # Atrial premature beat
    'a': 1,   # Aberrated atrial premature beat
    'J': 1,   # Nodal (junctional) premature beat
    'S': 1,   # Supraventricular premature beat
    
    # Ventricular ectopic beats (V)
    'V': 2,   # Premature ventricular contraction
    'E': 2,   # Ventricular escape beat
    
    # Fusion beats (F)
    'F': 3,   # Fusion of ventricular and normal beat
    
    # Unknown beats (Q)
    '/': 4,   # Paced beat
    'f': 4,   # Fusion of paced and normal beat
    'Q': 4,   # Unclassifiable beat
    '?': 4,   # Beat not classified during learning
}

# Records with paced beats (excluded per AAMI recommendation)
PACED_RECORDS = ['102', '104', '107', '217']

# ============================================================================
# DATA SPLIT CONFIGURATION
# ============================================================================

# Patient-based split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# CNN Architecture
CNN_CHANNELS = [1, 32, 64, 128]  # Input channel, then feature channels
CNN_KERNEL_SIZES = [7, 5, 3]      # Kernel sizes for each conv layer
CNN_POOL_SIZE = 2                  # Max pooling size
CNN_DROPOUT = 0.3                  # Dropout rate in CNN

# LSTM Architecture
LSTM_HIDDEN_SIZE = 128             # Hidden size for LSTM
LSTM_NUM_LAYERS = 2                # Number of LSTM layers
LSTM_BIDIRECTIONAL = True          # Use bidirectional LSTM
LSTM_DROPOUT = 0.3                 # Dropout rate in LSTM

# Fully Connected Layers
FC_HIDDEN_SIZE = 64                # Hidden size for FC layer
FC_DROPOUT = 0.5                   # Dropout rate in FC layer

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Training hyperparameters
BATCH_SIZE = 128
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

# Learning rate scheduler
LR_SCHEDULER = 'cosine'  # 'cosine', 'step', or None
LR_MIN = 1e-6            # Minimum learning rate for cosine annealing

# Early stopping
EARLY_STOPPING_PATIENCE = 10  # Stop if no improvement for N epochs
MIN_DELTA = 0.001              # Minimum change to qualify as improvement

# Class weights for handling imbalance (will be computed from data)
USE_CLASS_WEIGHTS = True

# ============================================================================
# PATHS CONFIGURATION
# ============================================================================

# Output directories
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"
LOGS_DIR = "runs"
FIGURES_DIR = "figures"

# Create directories if they don't exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Model checkpoint path
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth")

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================

import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================

# Figure settings
FIGURE_DPI = 150
FIGURE_SIZE = (12, 8)

# Class colors for visualization
CLASS_COLORS = {
    'N': '#2ecc71',  # Green
    'S': '#3498db',  # Blue
    'V': '#e74c3c',  # Red
    'F': '#f39c12',  # Orange
    'Q': '#95a5a6',  # Gray
}

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================

# Confidence threshold for predictions
CONFIDENCE_THRESHOLD = 0.5

# Number of example records to show in web interface
NUM_EXAMPLES = 5

"""Hyperparameters. The agent edits this (through exp_N), except the FROZEN block."""

# Per-channel normalization (computed on full CIFAR-100 train set, 5k sample)
NORM_MEAN = [0.5155, 0.4607, 0.4541]
NORM_STD  = [0.2787, 0.2519, 0.2642]

# ---- FROZEN: the harness rejects any change to these ----
DATA_DIR = "/kaggle/working"
IMAGE_SIZE = 32
NUM_CLASSES = 100
TRAIN_IMAGES_PER_CLASS = 300   # images 0..299 of each class
VAL_IMAGES_PER_CLASS = 100     # images 300..399 of each class: held-out validation
BATCH_SIZE = 512
EPOCHS = 40
# ----------------------------------------------------------

# Optimizer (AdamW) and OneCycleLR
BASE_LEARNING_RATE = 1e-3      # peak of the cycle
WEIGHT_DECAY = 0.1
PCT_START = 0.3
DIV_FACTOR = 25.0
FINAL_DIV_FACTOR = 5000
GRAD_CLIP = 0.0                # 0 = off

# Augmentation
JITTER = 0.2                   # brightness / contrast / saturation strength
MIXUP_ALPHA = 0.8
CUTMIX_ALPHA = 1.0
MIXUP_PROB = 1.0
MIXUP_SWITCH_PROB = 0.5
LABEL_SMOOTHING = 0.1

# Model
STEM_CHANNELS = 64
BLOCK_CHANNELS = [64, 128, 128, 128]
BLOCK_LAYERS = [2, 3, 2, 1]
STRIDES = [1, 2, 1, 1]
PARTITION_SIZES = [8, 8, 8, 8]
HEAD_DIM = 32
STOCHASTIC_DEPTH = 0.2
SQUEEZE_RATIO = 0.25
EXPANSION_RATIO = 4
MLP_RATIO = 4
MLP_DROPOUT = 0.0
ATTENTION_DROPOUT = 0.0

# Inherited quirks. Defaults reproduce the original recipe (see CLAUDE.md).
BN_MOMENTUM = 0.01             # MBConv BatchNorm; PyTorch default is 0.1
ATTN_SCALE_BY_HEAD_DIM = True # False: logits * feat_dim**-0.5 (original); True: head_dim**-0.5
DECAY_NORM_WEIGHTS = True      # True: LayerNorm/BatchNorm weights get weight decay (original)

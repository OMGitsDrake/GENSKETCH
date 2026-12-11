"""Configurazione della classificazione locale.

Modificare qui i parametri di una nuova run: main, rete e Dataset usano
questi stessi valori. Le costanti che descrivono la struttura del ResBlock
sono validate dalla rete, perché cambiarle richiede anche codice nuovo.
"""

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau


BASE_SEED = 42
K_FOLDS = 5
SELECTED_CATEGORIES = [
    "airplane",
    "alarm_clock",
    "ant",
    "ape",
    "apple",
    "armor",
    "axe",
    "banana",
    "bat",
    "bear",
    "cat",
    "dog",
    "cow",
    "horse",
    "lion",
    "tiger",
    "deer",
    "elephant",
    "giraffe",
    "rabbit",
    "bicycle",
    "car_(sedan)",
    "motorcycle",
    "helicopter",
    "sailboat",
    # Aggiunte altre categorie fino a 50
    "bee",
    "beetle",
    "butterfly",
    "camel",
    "chicken",
    "duck",
    "fish",
    "frog",
    "owl",
    "penguin",
    "blimp",
    "hot-air_balloon",
    "pickup_truck",
    "rocket",
    "tank",
    "bread",
    "hamburger",
    "pizza",
    "pear",
    "strawberry",
    "hotdog",
    "pretzel",
    "chair",
    "cup",
    "table",
    # aggiunte 50 categorie, siamo a 100
    "hedgehog",
    "kangaroo",
    "lizard",
    "mouse",
    "pig",
    "raccoon",
    "rhinoceros",
    "sheep",
    "squirrel",
    "zebra",
    "crab",
    "crocodilian",
    "dolphin",
    "hermit_crab",
    "jellyfish",
    "lobster",
    "ray",
    "sea_turtle",
    "seal",
    "shark",
    "turtle",
    "parrot",
    "scorpion",
    "seagull",
    "snail",
    "snake",
    "songbird",
    "spider",
    "starfish",
    "swan",
    "wading_bird",
    "guitar",
    "harp",
    "piano",
    "saxophone",
    "trumpet",
    "violin",
    "hammer",
    "knife",
    "rifle",
    "saw",
    "scissors",
    "sword",
    "racket",
    "flower",
    "geyser",
    "mushroom",
    "pineapple",
    "tree",
    "volcano",
    # da qui siamo a 125
    "bench",
    "cabin",
    "castle",
    "church",
    "couch",
    "door",
    "skyscraper",
    "windmill",
    "window",
    "bell",
    "candle",
    "eyeglasses",
    "fan",
    "hat",
    "hourglass",
    "shoe",
    "spoon",
    "teapot",
    "teddy_bear",
    "umbrella",
    "wine_bottle",
    "cannon",
    "jack-o-lantern",
    "pistol",
    "wheelchair",
]

MODEL_NAME = "CNN"
IN_CHANNELS = 1
OUT_CLASSES = 125
HIDDEN_LAYERS = 4
STARTING_HIDDEN_CHANNELS = 32 # 24 prima
CONVS_PER_BLOCK = 3
RESIDUAL_BLOCKS = True
NORMALIZATION = "GroupNorm"
GROUPS = 4
DROPOUT = 0.2
DROPOUT2D = 0.075
MID_DROPOUT2D = 0.05
GLOBAL_POOLING = "avg_max_concat"
IMAGE_SIZE = 128 # 256
USE_COMPILE = True

TRAIN_AUGMENTATION = {
    "name": "RandomAffine",
    "degrees": 8,
    "translate": (0.05, 0.05),
    "scale": (0.90, 1.10),
    "interpolation": "BILINEAR",
    "fill": 255,
}

OPTIMIZER_CLASS = torch.optim.AdamW
LR = 3e-4
WEIGHT_DECAY = 1e-3 # era 1e-4
BATCH_SIZE = 32
EPOCHS = 225
PATIENCE = 20
MIN_DELTA = None

SCHEDULER_CLASS = ReduceLROnPlateau
SCHED_MODE = "min"
SCHED_PATIENCE = 7
SCHED_FACTOR = 0.5
SCHED_THRESHOLD = 0.0
SCHED_THRESHOLD_MODE = "abs"
SCHED_MIN_LR = 1e-6

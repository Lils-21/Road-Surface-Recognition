"""Shared constants for the road surface grid classification baseline."""

IMG_WIDTH = 3568
IMG_HEIGHT = 2048
GRID_COLS = 35
GRID_ROWS = 20
NUM_CLASSES = 4

CLASS_NAMES = ["normal", "crack", "repair", "markline"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

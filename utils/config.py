from typing import Tuple


class ModelConstants:
    TRAFFIC_LIGHT_COCO_ID: int = 9
    DEFAULT_FEATURE_LAYER_IDX: int = 9
    YOLO_DOWNSAMPLE_RATIO: float = 32.0
    DEFAULT_IMG_SIZE: int = 640
    DEFAULT_ROI_OUTPUT_SIZE: Tuple[int, int] = (3, 3)
    MIN_BOX_SIZE_PIXELS: float = 1.0
    COLOR_CLASSIFICATION_THRESHOLD: float = 0.5
    DEFAULT_CONFIDENCE_THRESHOLD: float = 0.25
    GREEN_CLASS_ID: int = 0
    RED_CLASS_ID: int = 1
    NUM_CLASSES: int = 2
    MIN_ADAPTER_CHANNELS: int = 8



import torch
import torch.nn as nn
from typing import Tuple, Optional

from models.yolo_detector import YOLODetector
from models.adapter import SpatialAdapter
from utils.roi_pooler import ROIPooler
from utils.validation import validate_boxes
from utils.config import ModelConstants
from utils.logger import setup_logger

logger = setup_logger(__name__)


class YOLOFeatureExtractor(nn.Module):
    
    def __init__(self, yolo_model_path: str = 'yolov8n.pt',
                 feature_layer_idx: int = ModelConstants.DEFAULT_FEATURE_LAYER_IDX,
                 traffic_light_id: int = ModelConstants.TRAFFIC_LIGHT_COCO_ID,
                 roi_output_size: Tuple[int, int] = None,
                 use_adapter: bool = False,
                 adapter_reduction: int = 4):
        if roi_output_size is None:
            roi_output_size = ModelConstants.DEFAULT_ROI_OUTPUT_SIZE
        super().__init__()
        
        self.detector = YOLODetector(yolo_model_path, traffic_light_id)
        self.model = self.detector.model
        self.traffic_light_id = traffic_light_id
        self.feature_layer_idx = feature_layer_idx
        self.roi_pooler = ROIPooler(output_size=roi_output_size, aligned=True)
        
        self.hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self._downsample_ratio: Optional[float] = None
        self._feature_channels: Optional[int] = None
        self._current_features: Optional[torch.Tensor] = None
        self._register_hook()
        
        self.use_adapter = use_adapter
        self.adapter: Optional[SpatialAdapter] = None
        
        if use_adapter:
            dummy_device = next(self.model.parameters()).device
            dummy = torch.randn(1, 3, 640, 640, device=dummy_device)
            
            with torch.no_grad():
                features = self._extract_features(dummy)
                feature_channels = features.shape[1]
            
            self.adapter = SpatialAdapter(
                in_channels=feature_channels,
                reduction=adapter_reduction
            )
            
            adapter_params = sum(p.numel() for p in self.adapter.parameters())
            logger.debug(f"Added adapter: {adapter_params:,} params (reduction={adapter_reduction})")
    
    def _register_hook(self) -> None:
        def hook_fn(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            self._current_features = output.detach()
        
        target_layer = self.model.model[self.feature_layer_idx]
        self.hook_handle = target_layer.register_forward_hook(hook_fn)
        logger.debug(f"Registered hook on layer {self.feature_layer_idx}")
    
    def _extract_features(self, image: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        
        self._current_features = None
        
        with torch.no_grad():
            try:
                _ = self.model(image)
            except Exception as e:
                raise RuntimeError(f"Feature extraction failed: {e}") from e
        
        if self._current_features is None:
            raise RuntimeError("Hook did not capture features")
        
        if self._downsample_ratio is None:
            _, _, h_img, _ = image.shape
            _, _, h_feat, _ = self._current_features.shape
            self._downsample_ratio = h_img / h_feat
            self._feature_channels = self._current_features.shape[1]
            logger.debug(f"Feature extraction: {self._feature_channels} channels, "
                        f"{self._downsample_ratio}x downsample")
        
        features = self._current_features
        self._current_features = None
        return features
    
    def _remove_hook(self) -> None:
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
            logger.debug(f"Removed hook from layer {self.feature_layer_idx}")
    
    def __del__(self) -> None:
        try:
            self._remove_hook()
        except Exception:
            pass
    
    def normalize_to_feature_space(self, boxes: torch.Tensor, feature_map: torch.Tensor) -> torch.Tensor:
        validate_boxes(boxes, normalized=True, name="boxes")
        
        if len(boxes) == 0:
            return boxes
        
        _, _, h_feat, w_feat = feature_map.shape
        
        boxes_feat = boxes.clone()
        boxes_feat[:, [0, 2]] *= w_feat
        boxes_feat[:, [1, 3]] *= h_feat
        
        min_size = ModelConstants.MIN_BOX_SIZE_PIXELS
        
        boxes_feat[:, 0] = torch.clamp(boxes_feat[:, 0], 0, w_feat - min_size)
        boxes_feat[:, 1] = torch.clamp(boxes_feat[:, 1], 0, h_feat - min_size)
        boxes_feat[:, 2] = torch.clamp(boxes_feat[:, 2], min_size, w_feat)
        boxes_feat[:, 3] = torch.clamp(boxes_feat[:, 3], min_size, h_feat)
        
        widths = boxes_feat[:, 2] - boxes_feat[:, 0]
        heights = boxes_feat[:, 3] - boxes_feat[:, 1]
        
        too_narrow = widths < min_size
        if too_narrow.any():
            can_expand_right = boxes_feat[too_narrow, 2] + (min_size - widths[too_narrow]) <= w_feat
            boxes_feat[too_narrow, 2] = torch.where(
                can_expand_right,
                boxes_feat[too_narrow, 0] + min_size,
                boxes_feat[too_narrow, 2]
            )
            boxes_feat[too_narrow, 0] = torch.where(
                ~can_expand_right,
                torch.clamp(boxes_feat[too_narrow, 2] - min_size, 0, w_feat - min_size),
                boxes_feat[too_narrow, 0]
            )
        
        too_short = heights < min_size
        if too_short.any():
            can_expand_down = boxes_feat[too_short, 3] + (min_size - heights[too_short]) <= h_feat
            boxes_feat[too_short, 3] = torch.where(
                can_expand_down,
                boxes_feat[too_short, 1] + min_size,
                boxes_feat[too_short, 3]
            )
            boxes_feat[too_short, 1] = torch.where(
                ~can_expand_down,
                torch.clamp(boxes_feat[too_short, 3] - min_size, 0, h_feat - min_size),
                boxes_feat[too_short, 1]
            )
        
        return boxes_feat
    
    def detect_traffic_lights(self, image: torch.Tensor,
                             conf_threshold: float = 0.25) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.detector.detect_traffic_lights(image, conf_threshold)
    
    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        features = self._extract_features(image)
        if self.use_adapter and self.adapter is not None:
            features = self.adapter(features)
        return features
    
    def extract_box_features(self, feature_map: torch.Tensor, 
                            boxes: torch.Tensor,
                            output_size: Tuple[int, int] = None) -> torch.Tensor:
        out_size = output_size if output_size is not None else self.roi_pooler.output_size
        
        if len(boxes) == 0:
            return torch.zeros((0, feature_map.shape[1], *out_size),
                             device=feature_map.device)
        
        boxes_feat = self.normalize_to_feature_space(boxes, feature_map)
        
        if output_size is not None and output_size != self.roi_pooler.output_size:
            pooler = ROIPooler(output_size=output_size, aligned=True)
            box_features = pooler.pool(feature_map, boxes_feat)
        else:
            box_features = self.roi_pooler.pool(feature_map, boxes_feat)
        
        return box_features
    
    def extract_features_for_boxes(self, image: torch.Tensor, boxes: torch.Tensor,
                                   output_size: Tuple[int, int] = None) -> torch.Tensor:
        if output_size is None:
            output_size = ModelConstants.DEFAULT_ROI_OUTPUT_SIZE
        feature_map = self.forward_features(image)
        return self.extract_box_features(feature_map, boxes, output_size)

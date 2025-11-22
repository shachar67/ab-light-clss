import os
import torch
from typing import Tuple
from torchvision.ops import nms

os.environ['YOLO_VERBOSE'] = 'False'
from ultralytics import YOLO

from utils.logger import setup_logger
from utils.config import ModelConstants

logger = setup_logger(__name__)


class YOLODetector:
    
    def __init__(
        self, 
        model_path: str = 'yolov8n.pt', 
        traffic_light_id: int = ModelConstants.TRAFFIC_LIGHT_COCO_ID
    ) -> None:
        self.yolo = YOLO(model_path)
        self.model = self.yolo.model
        self.traffic_light_id = traffic_light_id
        
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
    
    def detect_traffic_lights(
        self, 
        image: torch.Tensor, 
        conf_threshold: float = ModelConstants.DEFAULT_CONFIDENCE_THRESHOLD,
        nms_iou_threshold: float = 0.45
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            results = self.yolo.predict(
                image, 
                conf=conf_threshold, 
                verbose=False,
                device=image.device if isinstance(image, torch.Tensor) else None
            )
        
        boxes_list = []
        confs_list = []
        
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxyn
                classes = result.boxes.cls
                confs = result.boxes.conf
                
                mask = classes == self.traffic_light_id
                
                if mask.any():
                    filtered_boxes = boxes[mask]
                    filtered_confs = confs[mask]
                    
                    if len(filtered_boxes) > 1:
                        keep_indices = nms(filtered_boxes, filtered_confs, nms_iou_threshold)
                        filtered_boxes = filtered_boxes[keep_indices]
                        filtered_confs = filtered_confs[keep_indices]
                    
                    boxes_list.append(filtered_boxes)
                    confs_list.append(filtered_confs)
        
        if boxes_list:
            all_boxes = torch.cat(boxes_list, dim=0)
            all_confs = torch.cat(confs_list, dim=0)
        else:
            device = image.device if isinstance(image, torch.Tensor) else 'cpu'
            all_boxes = torch.zeros((0, 4), device=device)
            all_confs = torch.zeros((0,), device=device)
        
        return all_boxes, all_confs

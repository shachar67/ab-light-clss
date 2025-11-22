
import torch
from typing import Tuple, List
from torchvision.ops import roi_align
from utils.config import ModelConstants


class ROIPooler:
    """Extract and pool features for regions of interest."""
    
    def __init__(self, output_size: Tuple[int, int] = None, aligned: bool = True) -> None:
        if output_size is None:
            output_size = ModelConstants.DEFAULT_ROI_OUTPUT_SIZE
        self.output_size = output_size
        self.aligned = aligned
    
    def pool(self, feature_map: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_map: [B, C, H, W] feature map
            boxes: [N, 4] boxes in feature map coordinates (x1, y1, x2, y2)
            
        Returns:
            pooled_features: [N, C, output_size[0], output_size[1]]
        """
        if len(boxes) == 0:
            return torch.zeros((0, feature_map.shape[1], *self.output_size),
                             device=feature_map.device)
        
        batch_indices = torch.zeros((len(boxes), 1), device=boxes.device, dtype=boxes.dtype)
        boxes_with_batch = torch.cat([batch_indices, boxes], dim=1)
        
        pooled_features = roi_align(
            feature_map,
            boxes_with_batch,
            output_size=self.output_size,
            spatial_scale=1.0,
            aligned=self.aligned
        )
        
        return pooled_features
    
    def pool_multi_batch(
        self, 
        feature_maps: torch.Tensor, 
        boxes_list: List[torch.Tensor], 
        batch_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            feature_maps: [B, C, H, W] feature maps for batch
            boxes_list: List of [N_i, 4] boxes for each image
            batch_indices: [sum(N_i)] which batch each box belongs to
            
        Returns:
            pooled_features: [sum(N_i), C, output_size[0], output_size[1]]
        """
        if len(boxes_list) == 0 or all(len(b) == 0 for b in boxes_list):
            return torch.zeros((0, feature_maps.shape[1], *self.output_size),
                             device=feature_maps.device)
        
        all_boxes = torch.cat(boxes_list, dim=0)
        
        boxes_with_batch = torch.cat([batch_indices.unsqueeze(1).float(), all_boxes], dim=1)
        
        pooled_features = roi_align(
            feature_maps,
            boxes_with_batch,
            output_size=self.output_size,
            spatial_scale=1.0,
            aligned=self.aligned
        )
        
        return pooled_features
    

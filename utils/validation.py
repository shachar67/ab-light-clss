import torch


class ValidationError(Exception):
    """Raised when input validation fails."""
    pass

def validate_boxes(boxes: torch.Tensor, normalized: bool = True, name: str = "boxes") -> None:
    if not isinstance(boxes, torch.Tensor):
        raise ValidationError(f"{name} must be a torch.Tensor, got {type(boxes)}")
    
    if boxes.ndim != 2:
        raise ValidationError(f"{name} must be 2D [N, 4], got shape {boxes.shape}")
    
    if boxes.shape[1] != 4:
        raise ValidationError(f"{name} must have 4 coordinates, got {boxes.shape[1]}")
    
    if len(boxes) > 0:
        if (boxes[:, 2] < boxes[:, 0]).any() or (boxes[:, 3] < boxes[:, 1]).any():
            raise ValidationError(f"{name} has invalid box coordinates (x2 < x1 or y2 < y1)")
        
        if normalized:
            if (boxes < 0).any() or (boxes > 1).any():
                raise ValidationError(f"{name} must be normalized to [0, 1], got min={boxes.min()}, max={boxes.max()}")
        
        if torch.isnan(boxes).any():
            raise ValidationError(f"{name} contains NaN values")
        
        if torch.isinf(boxes).any():
            raise ValidationError(f"{name} contains infinite values")

def validate_labels(labels: torch.Tensor, num_classes: int = 2, name: str = "labels") -> None:
    if not isinstance(labels, torch.Tensor):
        raise ValidationError(f"{name} must be a torch.Tensor, got {type(labels)}")
    
    if labels.ndim != 1:
        raise ValidationError(f"{name} must be 1D, got shape {labels.shape}")
    
    if len(labels) > 0:
        if (labels < 0).any() or (labels >= num_classes).any():
            raise ValidationError(f"{name} must be in [0, {num_classes}), got min={labels.min()}, max={labels.max()}")

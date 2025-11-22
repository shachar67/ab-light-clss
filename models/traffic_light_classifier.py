import torch
import torch.nn as nn
from typing import Tuple
from utils.config import ModelConstants


class TrafficLightClassifier(nn.Module):
    """Binary classifier: GREEN=0, RED=1."""
    
    def __init__(
        self, 
        input_channels: int, 
        feature_size: int,
        hidden_dim: int = 128, 
        hidden_dim2: int = 64, 
        dropout_rate: float = 0.3
    ) -> None:
        super().__init__()
        
        self.input_channels = input_channels
        self.feature_size = feature_size
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim2, 1)  # No sigmoid - using BCEWithLogitsLoss
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits


class TrafficLightColorClassificationModel(nn.Module):
    """End-to-end model: YOLO detection + color classification."""
    
    def __init__(self, yolo_extractor, classifier):
        super().__init__()
        self.yolo_extractor = yolo_extractor
        self.classifier = classifier
    
    def train(self, mode=True):
        self.classifier.train(mode)
        if hasattr(self.yolo_extractor, 'adapter') and self.yolo_extractor.adapter is not None:
            self.yolo_extractor.adapter.train(mode)
        self.yolo_extractor.model.eval()
        return self
    
    def forward(self, image: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            box_features = self.yolo_extractor.extract_features_for_boxes(image, boxes)
        return self.classifier(box_features)
    
    def predict(
        self, 
        image: torch.Tensor, 
        conf_threshold: float = ModelConstants.DEFAULT_CONFIDENCE_THRESHOLD,
        color_threshold: float = ModelConstants.COLOR_CLASSIFICATION_THRESHOLD
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.classifier.eval()
        self.yolo_extractor.model.eval()
        
        with torch.no_grad():
            boxes, confidences = self.yolo_extractor.detect_traffic_lights(image, conf_threshold)
            
            if len(boxes) == 0:
                return boxes, confidences, torch.tensor([], device=boxes.device)
            
            box_features = self.yolo_extractor.extract_features_for_boxes(image, boxes)
            color_logits = self.classifier(box_features)
            color_probs = torch.sigmoid(color_logits)
            colors = (color_probs > color_threshold).long().squeeze(-1)
        
        return boxes, confidences, colors

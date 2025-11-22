import torch
import torch.nn as nn
from utils.config import ModelConstants


class SpatialAdapter(nn.Module):
    """Adapter for somewhat fine-tuning of yolo backbone.
    in_channels -> mid_channels -> in_channels
    """
    
    def __init__(
        self,
        in_channels: int,
        reduction: int = 4,
        kernel_size: int = 1
    ):
        super().__init__()
        
        mid_channels = max(in_channels // reduction, ModelConstants.MIN_ADAPTER_CHANNELS)
        
        self.adapter = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size, padding=kernel_size//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size, padding=kernel_size//2)
        )
        
        # Initialize to near-identity
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.adapter(x)


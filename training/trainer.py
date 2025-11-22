import torch
import torch.nn as nn
import torch.optim as optim
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from typing import Tuple, Optional, List
from training.metrics_tracker import AverageMeter
from utils.logger import setup_logger
from utils.config import ModelConstants

logger = setup_logger(__name__)


class Trainer:
    def __init__(
        self, 
        model: nn.Module, 
        train_loader, 
        device: str = 'cuda', 
        use_amp: bool = True,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: Optional[float] = None
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.device = device
        self.use_amp = use_amp
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        
        if isinstance(device, torch.device):
            self.autocast_device = 'cuda' if device.type == 'cuda' else 'cpu'
        else:
            self.autocast_device = 'cuda' if 'cuda' in str(device) else 'cpu'
        
        self.model.yolo_extractor.model.eval()
        
        logger.info(f"Trainer initialized - AMP: {use_amp}, Gradient accumulation: {gradient_accumulation_steps}")
    
    def _prepare_batch_boxes_and_labels(
        self,
        boxes_list: List[torch.Tensor],
        labels_list: List[torch.Tensor],
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_boxes = []
        all_labels = []
        batch_indices = []
        
        for img_idx, (boxes, labels) in enumerate(zip(boxes_list, labels_list)):
            if len(boxes) > 0:
                boxes_device = boxes.to(device, non_blocking=True)
                labels_device = labels.to(device, non_blocking=True)
                
                all_boxes.append(boxes_device)
                all_labels.append(labels_device)
                batch_indices.extend([img_idx] * len(boxes))
        
        if not all_boxes:
            raise ValueError("No valid boxes found in batch")
        
        all_boxes = torch.cat(all_boxes, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        batch_indices = torch.tensor(batch_indices, dtype=torch.long, device=device)
        
        return all_boxes, all_labels, batch_indices
    
    def _prepare_boxes_per_image(
        self,
        boxes_feat: torch.Tensor,
        batch_indices: torch.Tensor,
        batch_size: int,
        device: torch.device
    ) -> List[torch.Tensor]:
        boxes_per_image = []
        for i in range(batch_size):
            mask = batch_indices == i
            if mask.any():
                boxes_per_image.append(boxes_feat[mask])
            else:
                boxes_per_image.append(torch.empty((0, 4), device=device))
        
        return boxes_per_image
    
    def train_epoch(
        self, 
        criterion: nn.Module, 
        optimizer: optim.Optimizer, 
        scaler: GradScaler, 
        epoch: int
    ) -> Tuple[float, float]:
        self.model.classifier.train()
        
        loss_meter = AverageMeter()
        correct = 0
        total = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, (images, boxes_list, labels_list, _) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            batch_size = len(images)
            
            try:
                autocast_ctx = autocast(device_type=self.autocast_device, enabled=self.use_amp)
            except TypeError:
                autocast_ctx = autocast(enabled=self.use_amp)
            
            try:
                all_boxes, all_labels, batch_indices = self._prepare_batch_boxes_and_labels(
                    boxes_list, labels_list, self.device
                )
            except ValueError:
                continue
            
            with autocast_ctx:
                with torch.no_grad():
                    feature_maps = self.model.yolo_extractor.forward_features(images)
                    
                    boxes_feat = self.model.yolo_extractor.normalize_to_feature_space(all_boxes, feature_maps)
                    
                    boxes_per_image = self._prepare_boxes_per_image(
                        boxes_feat, batch_indices, batch_size, self.device
                    )
                    
                    box_features = self.model.yolo_extractor.roi_pooler.pool_multi_batch(
                        feature_maps, 
                        boxes_per_image,
                        batch_indices
                    )
                
                logits = self.model.classifier(box_features).squeeze(1)
                loss = criterion(logits, all_labels.float())
                loss = loss / self.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            loss_meter.update(loss.item() * self.gradient_accumulation_steps, len(all_labels))
            predictions = torch.sigmoid(logits)
            pred_classes = (predictions > ModelConstants.COLOR_CLASSIFICATION_THRESHOLD).long()
            correct += (pred_classes == all_labels.long()).sum().item()
            total += len(all_labels)
            num_batches = batch_idx + 1
            
            accuracy = 100.0 * correct / total if total > 0 else 0.0
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}', 
                'acc': f'{accuracy:.2f}%'
            })
        
        if num_batches > 0 and num_batches % self.gradient_accumulation_steps != 0:
            if self.max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        
        optimizer.zero_grad()
        
        accuracy = 100.0 * correct / total if total > 0 else 0.0
        return loss_meter.avg, accuracy

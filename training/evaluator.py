import torch
import numpy as np
from tqdm import tqdm
from typing import List, Tuple
from training.metrics_tracker import AverageMeter
from utils.config import ModelConstants


class Evaluator:
    
    def __init__(self, device='cuda'):
        self.device = device
    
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
    
    def validate(self, model, dataloader, criterion):
        model.eval()
        
        loss_meter = AverageMeter()
        tp, fp, tn, fn = 0, 0, 0, 0
        
        with torch.no_grad():
            for images, boxes_list, labels_list, _ in tqdm(dataloader, desc="Validation"):
                images = images.to(self.device, non_blocking=True)
                batch_size = len(images)
                
                try:
                    all_boxes, all_labels, batch_indices = self._prepare_batch_boxes_and_labels(
                        boxes_list, labels_list, self.device
                    )
                except ValueError:
                    continue
                
                feature_maps = model.yolo_extractor.forward_features(images)
                
                boxes_feat = model.yolo_extractor.normalize_to_feature_space(all_boxes, feature_maps)
                
                boxes_per_image = self._prepare_boxes_per_image(
                    boxes_feat, batch_indices, batch_size, self.device
                )
                
                box_features = model.yolo_extractor.roi_pooler.pool_multi_batch(
                    feature_maps, 
                    boxes_per_image,
                    batch_indices
                )
                
                logits = model.classifier(box_features).squeeze(1)
                loss = criterion(logits, all_labels.float())
                
                loss_meter.update(loss.item(), len(all_labels))
                
                predictions = torch.sigmoid(logits)
                pred_classes = (predictions > ModelConstants.COLOR_CLASSIFICATION_THRESHOLD).long()
                labels_int = all_labels.long()
                
                tp += ((pred_classes == 1) & (labels_int == 1)).sum().item()
                fp += ((pred_classes == 1) & (labels_int == 0)).sum().item()
                tn += ((pred_classes == 0) & (labels_int == 0)).sum().item()
                fn += ((pred_classes == 0) & (labels_int == 1)).sum().item()
        
        total = tp + fp + tn + fn
        accuracy = 100.0 * (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        return loss_meter.avg, accuracy, precision, recall
    
    def calibrate_threshold(self, model, dataloader):
        model.eval()
        
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for images, boxes_list, labels_list, _ in tqdm(dataloader, desc="Calibrating threshold"):
                images = images.to(self.device, non_blocking=True)
                batch_size = len(images)
                
                try:
                    all_boxes, batch_labels, batch_indices = self._prepare_batch_boxes_and_labels(
                        boxes_list, labels_list, self.device
                    )
                except ValueError:
                    continue
                
                feature_maps = model.yolo_extractor.forward_features(images)
                
                boxes_feat = model.yolo_extractor.normalize_to_feature_space(all_boxes, feature_maps)
                
                boxes_per_image = self._prepare_boxes_per_image(
                    boxes_feat, batch_indices, batch_size, self.device
                )
                
                box_features = model.yolo_extractor.roi_pooler.pool_multi_batch(
                    feature_maps, boxes_per_image, batch_indices
                )
                
                logits = model.classifier(box_features).squeeze(1)
                probs = torch.sigmoid(logits)
                
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
        
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        
        best_f1 = 0
        best_threshold = 0.5
        
        thresholds = np.arange(0.1, 0.9, 0.05)
        for thresh in thresholds:
            preds = (all_probs > thresh).astype(int)
            tp = ((preds == 1) & (all_labels == 1)).sum()
            fp = ((preds == 1) & (all_labels == 0)).sum()
            fn = ((preds == 0) & (all_labels == 1)).sum()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh
        
        return best_threshold, best_f1

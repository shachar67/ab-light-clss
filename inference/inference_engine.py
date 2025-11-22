import torch
from tqdm import tqdm
from typing import List, Tuple
from pathlib import Path


class InferenceEngine:
    
    def __init__(self, model, device='cuda', color_threshold=0.5):
        self.model = model
        self.device = device
        self.color_threshold = color_threshold
        self.model.yolo_extractor.model.eval()
        self.model.classifier.eval()
    
    def _prepare_batch_boxes_inference(
        self,
        boxes_list: List[torch.Tensor],
        confidences_list: List[torch.Tensor],
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_boxes = []
        all_confs = []
        batch_indices = []
        
        for img_idx, (boxes, confs) in enumerate(zip(boxes_list, confidences_list)):
            if len(boxes) > 0:
                all_boxes.append(boxes)
                all_confs.append(confs)
                batch_indices.extend([img_idx] * len(boxes))
        
        if not all_boxes:
            raise ValueError("No detections found in batch")
        
        all_boxes = torch.cat(all_boxes, dim=0)
        all_confs = torch.cat(all_confs, dim=0)
        batch_indices = torch.tensor(batch_indices, dtype=torch.long, device=device)
        
        return all_boxes, all_confs, batch_indices
    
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
    
    def run(self, dataloader, conf_threshold=0.25):
        all_detections = []
        
        with torch.no_grad():
            for images, _, _, img_files in tqdm(dataloader, desc="Inference"):
                images = images.to(self.device, non_blocking=True)
                batch_size = len(images)
                
                all_batch_boxes = []
                all_batch_confs = []
                
                for img_idx in range(batch_size):
                    image = images[img_idx:img_idx+1]
                    boxes, confidences = self.model.yolo_extractor.detect_traffic_lights(
                        image, conf_threshold=conf_threshold
                    )
                    
                    if len(boxes) > 0:
                        all_batch_boxes.append(boxes)
                        all_batch_confs.append(confidences)
                
                if not all_batch_boxes:
                    continue
                
                try:
                    all_boxes, all_confs, batch_indices = self._prepare_batch_boxes_inference(
                        all_batch_boxes, all_batch_confs, self.device
                    )
                except ValueError:
                    continue
                
                feature_maps = self.model.yolo_extractor.forward_features(images)
                
                boxes_feat = self.model.yolo_extractor.normalize_to_feature_space(all_boxes, feature_maps)
                
                boxes_per_image = self._prepare_boxes_per_image(
                    boxes_feat, batch_indices, batch_size, self.device
                )
                
                box_features = self.model.yolo_extractor.roi_pooler.pool_multi_batch(
                    feature_maps, boxes_per_image, batch_indices
                )
                
                logits = self.model.classifier(box_features).squeeze(1)
                color_probs = torch.sigmoid(logits)
                colors = (color_probs > self.color_threshold).long()
                
                for img_idx in range(batch_size):
                    mask = batch_indices == img_idx
                    num_detections = mask.sum().item()
                    
                    if num_detections == 0:
                        continue
                    
                    img_file = img_files[img_idx]
                    # Extract basename as required by assignment specification
                    image_name = Path(img_file).name
                    img_boxes = all_boxes[mask]
                    img_confs = all_confs[mask]
                    img_colors = colors[mask]
                    
                    for box, conf, color in zip(img_boxes, img_confs, img_colors):
                        x1, y1, x2, y2 = box.cpu().numpy()
                        conf_val = conf.cpu().item()
                        color_val = color.cpu().item()
                        
                        all_detections.append({
                            'image_name': image_name,
                            'x1': float(x1),
                            'y1': float(y1),
                            'x2': float(x2),
                            'y2': float(y2),
                            'confidence': float(conf_val),
                            'class': int(color_val)
                        })
        
        return all_detections

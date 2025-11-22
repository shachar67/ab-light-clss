import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import Tuple, List
import torchvision.transforms as transforms

from utils.validation import validate_labels, validate_boxes, ValidationError
from utils.logger import setup_logger
from utils.config import ModelConstants

logger = setup_logger(__name__)


class TrafficLightDataset(Dataset):
    
    def __init__(self, data_dir: str, img_size: int = 640, augment: bool = False) -> None:
        self.data_dir = data_dir
        self.img_dir = os.path.join(data_dir, 'images')
        self.label_dir = os.path.join(data_dir, 'labels')
        self.img_size = img_size
        self.augment = augment
        
        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Images directory not found: {self.img_dir}")
        if not os.path.exists(self.label_dir):
            raise FileNotFoundError(f"Labels directory not found: {self.label_dir}")
        
        self.image_files = sorted([f for f in os.listdir(self.img_dir)
                                   if f.endswith(('.jpg', '.jpeg', '.png'))])
        
        if not self.image_files:
            raise ValueError(f"No valid image files found in {self.img_dir}")
        
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
            ])
        
        self.stats = {
            'total_labels': 0,
            'skipped_invalid_class': 0,
            'skipped_invalid_dims': 0,
            'skipped_out_of_bounds': 0,
            'valid_labels': 0
        }
        
        logger.info(f"Loaded {len(self.image_files)} images from {data_dir} (augment={augment})")
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        img_file = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_file)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise IOError(f"Failed to load image {img_path}: {e}") from e
        
        label_file = img_file.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
        label_path = os.path.join(self.label_dir, label_file)
        
        boxes_list = []
        labels_list = []
        
        if os.path.exists(label_path):
            try:
                with open(label_path, 'r') as f:
                    for line_num, line in enumerate(f, 1):
                        self.stats['total_labels'] += 1
                        parts = line.strip().split()
                        if len(parts) != 5:
                            logger.warning(f"{label_file}:{line_num} - Invalid format, skipping")
                            continue
                        
                        color_class = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        if color_class not in [ModelConstants.GREEN_CLASS_ID, ModelConstants.RED_CLASS_ID]:
                            self.stats['skipped_invalid_class'] += 1
                            logger.warning(f"{label_file}:{line_num} - Invalid class {color_class}, skipping")
                            continue
                        
                        if width <= 0 or height <= 0 or width > 1 or height > 1:
                            self.stats['skipped_invalid_dims'] += 1
                            logger.warning(f"{label_file}:{line_num} - Invalid dimensions (w={width}, h={height}), skipping")
                            continue
                    
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                            self.stats['skipped_out_of_bounds'] += 1
                            logger.warning(f"{label_file}:{line_num} - Coordinates out of bounds (x={x_center}, y={y_center}), skipping")
                            continue
                        
                        x1 = max(0.0, x_center - width / 2)
                        y1 = max(0.0, y_center - height / 2)
                        x2 = min(1.0, x_center + width / 2)
                        y2 = min(1.0, y_center + height / 2)
                        
                        boxes_list.append([x1, y1, x2, y2])
                        labels_list.append(color_class)
                        self.stats['valid_labels'] += 1
            except Exception as e:
                logger.error(f"Error reading {label_path}: {e}")
        
        if boxes_list:
            boxes = torch.tensor(boxes_list, dtype=torch.float32)
            labels = torch.tensor(labels_list, dtype=torch.long)
            
            try:
                validate_boxes(boxes, normalized=True, name=f"{img_file} boxes")
                validate_labels(labels, num_classes=2, name=f"{img_file} labels")
            except ValidationError as e:
                logger.error(f"Validation error in {img_file}: {e}")
                boxes = torch.zeros((0, 4), dtype=torch.float32)
                labels = torch.zeros((0,), dtype=torch.long)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        
        image = self.transform(image)
        
        return image, boxes, labels, img_file
    
    def collate_fn(self, batch: List) -> Tuple:
        images, boxes_list, labels_list, img_files = zip(*batch)
        images = torch.stack(images, dim=0)
        return images, list(boxes_list), list(labels_list), list(img_files)


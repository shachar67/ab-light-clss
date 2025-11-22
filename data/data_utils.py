import torch
from torch.utils.data import DataLoader, Subset
from typing import Tuple
from data.traffic_light_dataset import TrafficLightDataset
from utils.logger import setup_logger
import numpy as np

logger = setup_logger(__name__)


def create_train_val_loaders(
    data_dir: str,
    img_size: int = 640,
    batch_size: int = 4,
    val_split: float = 0.2,
    num_workers: int = 4,
    seed: int = 42,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    base_train_dataset = TrafficLightDataset(data_dir, img_size=img_size, augment=True)
    base_val_dataset = TrafficLightDataset(data_dir, img_size=img_size, augment=False)
    
    np.random.seed(seed)
    num_samples = len(base_train_dataset)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    
    train_size = int((1 - val_split) * num_samples)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    train_dataset = Subset(base_train_dataset, train_indices)
    val_dataset = Subset(base_val_dataset, val_indices)
    
    logger.info(f"Dataset split: {len(train_dataset)} train, {len(val_dataset)} val")
    
    use_pin_memory = pin_memory and torch.cuda.is_available()
    
    prefetch = 2 if num_workers > 0 else None
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers, 
        collate_fn=base_train_dataset.collate_fn,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch,
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers, 
        collate_fn=base_val_dataset.collate_fn,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch,
    )
    
    return train_loader, val_loader


def create_test_loader(
    data_dir: str,
    img_size: int = 640,
    batch_size: int = 4,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    test_dataset = TrafficLightDataset(data_dir, img_size=img_size, augment=False)
    use_pin_memory = pin_memory and torch.cuda.is_available()
    
    prefetch = 2 if num_workers > 0 else None
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers, 
        collate_fn=test_dataset.collate_fn,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch,
    )
    
    logger.info(f"Test dataset: {len(test_dataset)} images")
    
    return test_loader


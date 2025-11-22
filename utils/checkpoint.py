import os
import torch
from typing import Optional
from utils.config import ModelConstants
from utils.logger import setup_logger

logger = setup_logger(__name__)


def save_checkpoint(
    output_dir: str,
    classifier,
    optimizer,
    scaler,
    epoch: int,
    metrics: dict,
    config: dict,
    filename: str = 'model.pt',
    adapter=None
):
    """Save training checkpoint.
    
    Args:
        output_dir: Directory to save checkpoint
        classifier: Classifier model to save
        optimizer: Optimizer state
        scaler: GradScaler state
        epoch: Current epoch
        metrics: Training metrics dict
        config: Model configuration dict
        filename: Checkpoint filename
        adapter: Optional adapter model to save
        
    Returns:
        Path to saved checkpoint
    """
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, filename)
    
    checkpoint = {
        'epoch': epoch,
        'classifier_state_dict': classifier.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'train_loss': metrics.get('train_loss'),
        'train_accuracy': metrics.get('train_accuracy'),
        'val_loss': metrics.get('val_loss'),
        'val_accuracy': metrics.get('val_accuracy'),
        'val_precision': metrics.get('val_precision'),
        'val_recall': metrics.get('val_recall'),
        'feature_channels': config['feature_channels'],
        'config': {
            'hidden_dim': config.get('hidden_dim', 128),
            'hidden_dim2': config.get('hidden_dim2', 64),
            'dropout': config.get('dropout', 0.3),
            'img_size': config.get('img_size', 640),
            'yolo_model': config.get('yolo_model', 'yolov8n.pt'),
            'use_adapter': config.get('use_adapter', False),
            'adapter_reduction': config.get('adapter_reduction', 4),
            'optimal_threshold': config.get('optimal_threshold', 0.5),
            'feature_layer_idx': config.get('feature_layer_idx', ModelConstants.DEFAULT_FEATURE_LAYER_IDX),
        },
    }
    
    if adapter is not None:
        checkpoint['adapter_state_dict'] = adapter.state_dict()
    
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: Optional[str] = None,
    strict: bool = True
):
    from models.yolo_feature_extractor import YOLOFeatureExtractor
    from models.traffic_light_classifier import (
        TrafficLightClassifier,
        TrafficLightColorClassificationModel
    )
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'classifier_state_dict' not in checkpoint or 'config' not in checkpoint:
        raise ValueError("Invalid checkpoint: missing required keys")
    
    ckpt_config = checkpoint['config']
    feature_channels = checkpoint['feature_channels']
    
    yolo_model_path = ckpt_config.get('yolo_model', 'yolov8n.pt')
    hidden_dim = ckpt_config.get('hidden_dim', 128)
    hidden_dim2 = ckpt_config.get('hidden_dim2', 64)
    dropout_rate = ckpt_config.get('dropout', 0.3)
    use_adapter = ckpt_config.get('use_adapter', False)
    adapter_reduction = ckpt_config.get('adapter_reduction', 4)
    feature_layer_idx = ckpt_config.get('feature_layer_idx', ModelConstants.DEFAULT_FEATURE_LAYER_IDX)
    
    yolo_extractor = YOLOFeatureExtractor(
        yolo_model_path=yolo_model_path,
        use_adapter=use_adapter,
        adapter_reduction=adapter_reduction,
        feature_layer_idx=feature_layer_idx
    ).to(device)
    
    classifier = TrafficLightClassifier(
        input_channels=feature_channels,
        feature_size=ModelConstants.DEFAULT_ROI_OUTPUT_SIZE[0],  
        hidden_dim=hidden_dim,
        hidden_dim2=hidden_dim2,
        dropout_rate=dropout_rate
    ).to(device)
    
    classifier.load_state_dict(checkpoint['classifier_state_dict'], strict=strict)
    
    if 'adapter_state_dict' in checkpoint and yolo_extractor.adapter is not None:
        yolo_extractor.adapter.load_state_dict(checkpoint['adapter_state_dict'], strict=strict)
        logger.info("Loaded adapter weights from checkpoint")
    
    model = TrafficLightColorClassificationModel(yolo_extractor, classifier)
    model.eval()
    
    if 'epoch' in checkpoint:
        logger.info(f"Loaded model from epoch {checkpoint['epoch']}")
    val_acc = checkpoint.get('val_accuracy')
    if val_acc is not None:
        logger.info(f"Validation accuracy: {val_acc:.2f}%")
    
    return model, checkpoint['config']


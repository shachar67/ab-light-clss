import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
try:
    from torch.amp import GradScaler
except ImportError:
    from torch.cuda.amp import GradScaler
import numpy as np
import time

from models.yolo_feature_extractor import YOLOFeatureExtractor
from models.traffic_light_classifier import TrafficLightClassifier, TrafficLightColorClassificationModel
from data import create_train_val_loaders
from training import Trainer, Evaluator, MetricsTracker
from utils.checkpoint import save_checkpoint
from visualization import save_training_curves
from utils import setup_logger
from utils.config import ModelConstants

logger = setup_logger(__name__, 'training.log')


def compute_class_weights(train_loader, device):
    class_counts = torch.zeros(2, device=device)
    
    for _, _, labels_list, _ in train_loader:
        for labels in labels_list:
            if len(labels) > 0:
                labels = labels.to(device)
                class_counts[0] += (labels == 0).sum()
                class_counts[1] += (labels == 1).sum()
    
    total = class_counts.sum()
    weights = total / (2 * class_counts)
    weights = weights / weights.sum()
    
    logger.info(f"Class counts: GREEN={int(class_counts[0])}, RED={int(class_counts[1])}")
    logger.info(f"Class weights: GREEN={weights[0]:.4f}, RED={weights[1]:.4f}")
    
    return weights[1] / weights[0]


def main(train_args):
    logger.info("="*80)
    logger.info("Traffic Light Color Classifier Training")
    logger.info("="*80)
    
    torch.manual_seed(train_args.seed)
    np.random.seed(train_args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    os.makedirs(train_args.output_dir, exist_ok=True)
    
    train_loader, val_loader = create_train_val_loaders(
        train_args.data_dir, train_args.img_size, train_args.batch_size,
        train_args.val_split, train_args.num_workers, train_args.seed
    )
    
    yolo_extractor = YOLOFeatureExtractor(
        yolo_model_path=train_args.yolo_model,
        use_adapter=train_args.use_adapter,
        adapter_reduction=train_args.adapter_reduction
    ).to(device)
    
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, train_args.img_size, train_args.img_size).to(device)
        dummy_features = yolo_extractor.forward_features(dummy_input)
        feature_channels = dummy_features.shape[1]
    
    classifier = TrafficLightClassifier(
        input_channels=feature_channels,
        feature_size=ModelConstants.DEFAULT_ROI_OUTPUT_SIZE[0],
        hidden_dim=train_args.hidden_dim,
        hidden_dim2=train_args.hidden_dim2,
        dropout_rate=train_args.dropout
    ).to(device)
    
    model = TrafficLightColorClassificationModel(yolo_extractor, classifier)
    
    max_grad_norm = train_args.max_grad_norm 
    trainer = Trainer(model, train_loader, device, train_args.use_amp, max_grad_norm=max_grad_norm)
    evaluator = Evaluator(device)
    metrics_tracker = MetricsTracker()
    
    pos_weight = compute_class_weights(train_loader, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    if train_args.use_adapter and model.yolo_extractor.adapter is not None:
        optimizer = optim.Adam([
            {'params': model.classifier.parameters(), 'lr': train_args.lr},
            {'params': model.yolo_extractor.adapter.parameters(), 'lr': train_args.adapter_lr}
        ], weight_decay=train_args.weight_decay)
        logger.info(f"Using separate learning rates: classifier={train_args.lr}, adapter={train_args.adapter_lr}")
    else:
        optimizer = optim.Adam(model.classifier.parameters(), lr=train_args.lr, weight_decay=train_args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=train_args.scheduler_factor,
        patience=train_args.scheduler_patience, verbose=True
    )
    try:
        scaler = GradScaler(device='cuda', enabled=train_args.use_amp)
    except TypeError:
        scaler = GradScaler(enabled=train_args.use_amp)
    
    logger.info(f"Starting training for {train_args.epochs} epochs")
    logger.info(f"Mixed precision: {train_args.use_amp}")
    logger.info("="*80)
    
    start_time = time.time()
    model_checkpoint_path = os.path.join(train_args.output_dir, 'model.pt')
    
    # Initialize validation metrics to avoid undefined variable errors
    val_loss = 0.0
    val_acc = 0.0
    val_prec = 0.0
    val_rec = 0.0
    
    for epoch in range(1, train_args.epochs + 1):
        train_loss, train_acc = trainer.train_epoch(criterion, optimizer, scaler, epoch)
        metrics_tracker.update_train(train_loss, train_acc)
        
        logger.info(f"Epoch {epoch}/{train_args.epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        if epoch % train_args.val_freq == 0 or epoch == train_args.epochs:
            val_loss, val_acc, val_prec, val_rec = evaluator.validate(model, val_loader, criterion)
            
            is_best = metrics_tracker.update_val(epoch, val_loss, val_acc, val_prec, val_rec)
            
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Precision: {val_prec:.3f}, Recall: {val_rec:.3f}")
            
            scheduler.step(val_acc)
            
            if is_best:
                best_threshold, _ = evaluator.calibrate_threshold(model, val_loader)
                config = {
                    'feature_channels': feature_channels,
                    'hidden_dim': train_args.hidden_dim,
                    'hidden_dim2': train_args.hidden_dim2,
                    'dropout': train_args.dropout,
                    'img_size': train_args.img_size,
                    'yolo_model': train_args.yolo_model,
                    'use_adapter': train_args.use_adapter,
                    'adapter_reduction': train_args.adapter_reduction,
                    'optimal_threshold': best_threshold,
                    'feature_layer_idx': yolo_extractor.feature_layer_idx,
                }
                metrics = {
                    'train_loss': train_loss,
                    'train_accuracy': train_acc,
                    'val_loss': val_loss,
                    'val_accuracy': val_acc,
                    'val_precision': val_prec,
                    'val_recall': val_rec,
                }
                adapter = model.yolo_extractor.adapter if train_args.use_adapter else None
                model_checkpoint_path = save_checkpoint(
                    train_args.output_dir,
                    model.classifier, optimizer, scaler, epoch, metrics, config, 
                    filename='model.pt', adapter=adapter
                )
                logger.info(f"[BEST] Saved best model (val acc: {val_acc:.2f}%, thresh: {best_threshold:.3f})")
    
    logger.info("="*80)
    logger.info("Calibrating optimal threshold on validation set...")
    optimal_threshold, best_f1 = evaluator.calibrate_threshold(model, val_loader)
    logger.info(f"Optimal threshold: {optimal_threshold:.3f} (F1={best_f1:.4f})")
    logger.info("="*80)
    
    logger.info("Saving last epoch model...")
    config = {
        'feature_channels': feature_channels,
        'hidden_dim': train_args.hidden_dim,
        'hidden_dim2': train_args.hidden_dim2,
        'dropout': train_args.dropout,
        'img_size': train_args.img_size,
        'yolo_model': train_args.yolo_model,
        'use_adapter': train_args.use_adapter,
        'adapter_reduction': train_args.adapter_reduction,
        'optimal_threshold': optimal_threshold,
        'feature_layer_idx': yolo_extractor.feature_layer_idx,
    }
    last_metrics = {
        'train_loss': train_loss,
        'train_accuracy': train_acc,
        'val_loss': val_loss,
        'val_accuracy': val_acc,
        'val_precision': val_prec,
        'val_recall': val_rec,
    }
    adapter = model.yolo_extractor.adapter if train_args.use_adapter else None
    last_checkpoint_path = save_checkpoint(
        train_args.output_dir,
        model.classifier, optimizer, scaler, epoch, last_metrics, config, 
        filename='last.pt', adapter=adapter
    )
    logger.info(f"[LAST] Saved last model (epoch {epoch})")
    
    elapsed = time.time() - start_time
    logger.info("="*80)
    logger.info("Training Complete!")
    logger.info(f"Time: {elapsed/60:.2f} min")
    logger.info(f"Best val accuracy: {metrics_tracker.best_val_acc:.2f}% (epoch {metrics_tracker.best_epoch})")
    logger.info(f"Optimal threshold: {optimal_threshold:.3f}")
    logger.info("Models saved:")
    logger.info(f"  - model.pt: {os.path.abspath(model_checkpoint_path)} (best model)")
    logger.info(f"  - last.pt:  {os.path.abspath(last_checkpoint_path)} (final epoch)")
    logger.info("="*80)
    
    save_training_curves(metrics_tracker.get_history(), train_args.output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description='Train traffic light color classifier')
    
    parser.add_argument('--data_dir', type=str, required=True, help='Path to training data')
    parser.add_argument('--output_dir', type=str, default='./checkpoints', help='Output directory')
    parser.add_argument('--yolo_model', type=str, default='yolov8n.pt', help='YOLO model')
    parser.add_argument('--img_size', type=int, default=640, help='Image size')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--hidden_dim2', type=int, default=64, help='Second hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--val_freq', type=int, default=5, help='Validation frequency')
    parser.add_argument('--use_adapter', action='store_true', help='Use trainable adapter layer')
    parser.add_argument('--adapter_reduction', type=int, default=4, help='Adapter reduction factor')
    parser.add_argument('--adapter_lr', type=float, default=0.0001, help='Learning rate for adapter')
    parser.add_argument('--val_split', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--use_amp', action='store_true', default=True, help='Use mixed precision')
    parser.add_argument('--no_amp', dest='use_amp', action='store_false', help='Disable mixed precision')
    parser.add_argument('--scheduler_factor', type=float, default=0.5, help='LR scheduler factor')
    parser.add_argument('--scheduler_patience', type=int, default=5, help='LR scheduler patience')
    parser.add_argument('--max_grad_norm', type=float, default=None, help='Max gradient norm for clipping')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)

import os
import matplotlib.pyplot as plt
from utils.logger import setup_logger

logger = setup_logger(__name__)


def save_training_curves(history, output_dir):
    train_losses = history['train_losses']
    train_accs = history['train_accs']
    val_losses = history['val_losses']
    val_accs = history['val_accs']
    val_epochs = history['val_epochs']
    best_epoch = history['best_epoch']
    
    _, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(train_losses) + 1)
    
    axes[0].plot(epochs, train_losses, 'b-o', label='Train', linewidth=2, markersize=4)
    axes[0].plot(val_epochs, val_losses, 'r-s', label='Val', linewidth=2, markersize=6)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, train_accs, 'b-o', label='Train', linewidth=2, markersize=4)
    axes[1].plot(val_epochs, val_accs, 'r-s', label='Val', linewidth=2, markersize=6)
    axes[1].axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, alpha=0.7)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    logger.info(f"Training curves saved: {os.path.abspath(plot_path)}")


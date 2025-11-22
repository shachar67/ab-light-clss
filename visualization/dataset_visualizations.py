from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from utils.logger import setup_logger

logger = setup_logger(__name__)

CLASS_NAMES = {0: 'GREEN', 1: 'RED'}
CLASS_COLORS = {0: '#4CAF50', 1: '#F44336'}


def plot_dataset_statistics(train_stats, test_stats, output_dir='analysis_results'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.style.use('default')
    
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    train_classes = train_stats['label_stats']['class_distribution']
    test_classes = test_stats['label_stats']['class_distribution']
    
    x = np.arange(len(CLASS_NAMES))
    width = 0.35
    
    axes[0].bar(x - width/2, [train_classes.get(i, 0) for i in CLASS_NAMES.keys()], 
                width, label='Train', color='#2196F3', alpha=0.8)
    axes[0].bar(x + width/2, [test_classes.get(i, 0) for i in CLASS_NAMES.keys()], 
                width, label='Test', color='#FF9800', alpha=0.8)
    axes[0].set_xlabel('Traffic Light Color', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
    axes[0].set_title('Traffic Light Color Distribution', fontsize=14, fontweight='bold', pad=20)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_NAMES.values())
    axes[0].legend(frameon=True, fancybox=True, shadow=True)
    axes[0].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    for i, (train_val, test_val) in enumerate(zip(
        [train_classes.get(i, 0) for i in CLASS_NAMES.keys()],
        [test_classes.get(i, 0) for i in CLASS_NAMES.keys()]
    )):
        axes[0].text(i - width/2, train_val, str(train_val), ha='center', va='bottom', fontsize=10)
        axes[0].text(i + width/2, test_val, str(test_val), ha='center', va='bottom', fontsize=10)
    
    train_values = [train_classes.get(i, 0) for i in CLASS_NAMES.keys()]
    colors = [CLASS_COLORS[i] for i in CLASS_NAMES.keys()]
    axes[1].pie(train_values, labels=CLASS_NAMES.values(), autopct='%1.1f%%', 
                colors=colors, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[1].set_title('Train Set Class Balance', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    _, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    train_boxes = np.array(train_stats['label_stats']['box_sizes'])
    test_boxes = np.array(test_stats['label_stats']['box_sizes'])
    
    axes[0, 0].scatter(train_boxes[:, 0], train_boxes[:, 1], alpha=0.5, label='Train', 
                       c='#2196F3', s=30, edgecolors='white', linewidth=0.5)
    axes[0, 0].scatter(test_boxes[:, 0], test_boxes[:, 1], alpha=0.5, label='Test', 
                       c='#FF9800', s=30, edgecolors='white', linewidth=0.5)
    axes[0, 0].set_xlabel('Width (normalized)', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Height (normalized)', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Bounding Box Size Distribution', fontsize=12, fontweight='bold', pad=15)
    axes[0, 0].legend(frameon=True, fancybox=True, shadow=True)
    axes[0, 0].grid(True, linestyle='--', alpha=0.3)
    
    axes[0, 1].hist(train_boxes[:, 0], bins=30, alpha=0.6, label='Train', color='#2196F3')
    axes[0, 1].hist(test_boxes[:, 0], bins=30, alpha=0.6, label='Test', color='#FF9800')
    axes[0, 1].set_xlabel('Box Width (normalized)', fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[0, 1].set_title('Box Width Distribution', fontsize=12, fontweight='bold', pad=15)
    axes[0, 1].legend(frameon=True)
    axes[0, 1].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    axes[1, 0].hist(train_boxes[:, 1], bins=30, alpha=0.6, label='Train', color='#2196F3')
    axes[1, 0].hist(test_boxes[:, 1], bins=30, alpha=0.6, label='Test', color='#FF9800')
    axes[1, 0].set_xlabel('Box Height (normalized)', fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[1, 0].set_title('Box Height Distribution', fontsize=12, fontweight='bold', pad=15)
    axes[1, 0].legend(frameon=True)
    axes[1, 0].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    train_areas = train_stats['label_stats']['box_areas']
    test_areas = test_stats['label_stats']['box_areas']
    axes[1, 1].hist(train_areas, bins=30, alpha=0.6, label='Train', color='#2196F3')
    axes[1, 1].hist(test_areas, bins=30, alpha=0.6, label='Test', color='#FF9800')
    axes[1, 1].set_xlabel('Box Area (normalized)', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Box Area Distribution', fontsize=12, fontweight='bold', pad=15)
    axes[1, 1].legend(frameon=True)
    axes[1, 1].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'box_sizes.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    train_positions = np.array(train_stats['label_stats']['box_positions'])
    test_positions = np.array(test_stats['label_stats']['box_positions'])
    
    axes[0].hexbin(train_positions[:, 0], train_positions[:, 1], gridsize=20, cmap='Blues', alpha=0.8)
    axes[0].set_xlabel('X Position (normalized)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Y Position (normalized)', fontsize=11, fontweight='bold')
    axes[0].set_title('Train: Traffic Light Position Heat Map', fontsize=12, fontweight='bold', pad=15)
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])
    axes[0].invert_yaxis()
    axes[0].grid(True, linestyle='--', alpha=0.3)
    
    axes[1].hexbin(test_positions[:, 0], test_positions[:, 1], gridsize=20, cmap='Oranges', alpha=0.8)
    axes[1].set_xlabel('X Position (normalized)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Y Position (normalized)', fontsize=11, fontweight='bold')
    axes[1].set_title('Test: Traffic Light Position Heat Map', fontsize=12, fontweight='bold', pad=15)
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1])
    axes[1].invert_yaxis()
    axes[1].grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'position_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    train_lights_per_img = train_stats['label_stats']['lights_per_image']
    test_lights_per_img = test_stats['label_stats']['lights_per_image']
    
    axes[0].hist(train_lights_per_img, bins=range(0, max(train_lights_per_img)+2), 
                 alpha=0.7, label='Train', color='#2196F3', edgecolor='white', linewidth=1.2)
    axes[0].hist(test_lights_per_img, bins=range(0, max(test_lights_per_img)+2), 
                 alpha=0.7, label='Test', color='#FF9800', edgecolor='white', linewidth=1.2)
    axes[0].set_xlabel('Number of Traffic Lights per Image', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Number of Images', fontsize=11, fontweight='bold')
    axes[0].set_title('Traffic Lights per Image Distribution', fontsize=12, fontweight='bold', pad=15)
    axes[0].legend(frameon=True, fancybox=True, shadow=True)
    axes[0].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    axes[1].boxplot([train_lights_per_img, test_lights_per_img], 
                     labels=['Train', 'Test'],
                     patch_artist=True,
                     boxprops=dict(facecolor='#2196F3', alpha=0.6),
                     medianprops=dict(color='red', linewidth=2))
    axes[1].set_ylabel('Number of Traffic Lights', fontsize=11, fontweight='bold')
    axes[1].set_title('Traffic Lights per Image (Box Plot)', fontsize=12, fontweight='bold', pad=15)
    axes[1].grid(True, linestyle='--', alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'lights_per_image.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    _, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    train_box_ar = train_stats['label_stats']['box_aspect_ratios']
    test_box_ar = test_stats['label_stats']['box_aspect_ratios']
    
    axes[0].hist(train_box_ar, bins=30, alpha=0.6, label='Train', color='#2196F3', edgecolor='white', linewidth=1)
    axes[0].hist(test_box_ar, bins=30, alpha=0.6, label='Test', color='#FF9800', edgecolor='white', linewidth=1)
    axes[0].set_xlabel('Box Aspect Ratio (width/height)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[0].set_title('Bounding Box Aspect Ratio Distribution', fontsize=12, fontweight='bold', pad=15)
    axes[0].legend(frameon=True, fancybox=True, shadow=True)
    axes[0].grid(True, linestyle='--', alpha=0.3, axis='y')
    axes[0].axvline(x=1.0, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Square (1:1)')
    
    axes[1].boxplot([train_box_ar, test_box_ar], 
                     labels=['Train', 'Test'],
                     patch_artist=True,
                     boxprops=dict(facecolor='#2196F3', alpha=0.6),
                     medianprops=dict(color='red', linewidth=2),
                     showmeans=True,
                     meanprops=dict(marker='D', markerfacecolor='green', markersize=8))
    axes[1].set_ylabel('Box Aspect Ratio', fontsize=11, fontweight='bold')
    axes[1].set_title('Box Aspect Ratio Comparison', fontsize=12, fontweight='bold', pad=15)
    axes[1].grid(True, linestyle='--', alpha=0.3, axis='y')
    axes[1].axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Square')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'box_aspect_ratios.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    _, ax = plt.subplots(figsize=(10, 6))
    
    categories = ['Small\n(<1%)', 'Medium\n(1-5%)', 'Large\n(>5%)']
    train_values = [
        train_stats['label_stats']['small_boxes'],
        train_stats['label_stats']['medium_boxes'],
        train_stats['label_stats']['large_boxes']
    ]
    test_values = [
        test_stats['label_stats']['small_boxes'],
        test_stats['label_stats']['medium_boxes'],
        test_stats['label_stats']['large_boxes']
    ]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax.bar(x - width/2, train_values, width, label='Train', color='#2196F3', alpha=0.8)
    ax.bar(x + width/2, test_values, width, label='Test', color='#FF9800', alpha=0.8)
    ax.set_xlabel('Box Size Category (% of image area)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title('Traffic Light Size Categories', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')
    
    for i, (train_val, test_val) in enumerate(zip(train_values, test_values)):
        ax.text(i - width/2, train_val, str(train_val), ha='center', va='bottom', fontsize=10)
        ax.text(i + width/2, test_val, str(test_val), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'box_size_categories.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"All visualizations saved to '{output_dir}/' directory")


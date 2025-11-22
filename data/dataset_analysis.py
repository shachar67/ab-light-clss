from pathlib import Path
import cv2
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from utils.logger import setup_logger

logger = setup_logger(__name__)

CLASS_NAMES = {0: 'GREEN', 1: 'RED'}


def analyze_image_sizes(image_dir):
    sizes = []
    aspect_ratios = []
    
    image_paths = list(Path(image_dir).glob('*.jpg'))
    for img_path in tqdm(image_paths, desc="Processing images"):
        img = cv2.imread(str(img_path))
        if img is not None:
            height, width = img.shape[:2]
            sizes.append((width, height))
            aspect_ratios.append(width / height)
    
    return {
        'sizes': sizes,
        'aspect_ratios': aspect_ratios,
        'mean_width': np.mean([s[0] for s in sizes]),
        'mean_height': np.mean([s[1] for s in sizes]),
        'std_width': np.std([s[0] for s in sizes]),
        'std_height': np.std([s[1] for s in sizes]),
        'mean_aspect_ratio': np.mean(aspect_ratios),
        'min_size': (min([s[0] for s in sizes]), min([s[1] for s in sizes])),
        'max_size': (max([s[0] for s in sizes]), max([s[1] for s in sizes]))
    }


def analyze_labels(label_dir):
    class_counts = defaultdict(int)
    box_sizes = []
    box_aspect_ratios = []
    box_areas = []
    lights_per_image = []
    box_positions = []
    
    label_paths = list(Path(label_dir).glob('*.txt'))
    
    for label_path in tqdm(label_paths, desc="Processing labels"):
        num_lights = 0
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    class_counts[class_id] += 1
                    box_sizes.append((width, height))
                    if height > 0 and width > 0:
                        box_aspect_ratios.append(width / height)
                        box_areas.append(width * height)
                        box_positions.append((x_center, y_center))
                        num_lights += 1
                    else:
                        logger.warning(f"{label_path.name}: Invalid box dimensions (w={width}, h={height}), skipping")
        
        lights_per_image.append(num_lights)
    
    return {
        'class_distribution': dict(class_counts),
        'box_sizes': box_sizes,
        'box_aspect_ratios': box_aspect_ratios,
        'box_areas': box_areas,
        'box_positions': box_positions,
        'lights_per_image': lights_per_image,
        'mean_lights_per_image': np.mean(lights_per_image),
        'std_lights_per_image': np.std(lights_per_image),
        'max_lights_per_image': max(lights_per_image) if lights_per_image else 0,
        'mean_box_width': np.mean([s[0] for s in box_sizes]),
        'mean_box_height': np.mean([s[1] for s in box_sizes]),
        'mean_box_area': np.mean(box_areas),
        'small_boxes': sum(1 for area in box_areas if area < 0.01),
        'medium_boxes': sum(1 for area in box_areas if 0.01 <= area < 0.05),
        'large_boxes': sum(1 for area in box_areas if area >= 0.05)
    }


def create_statistics_summary(train_stats, test_stats):
    train_total = sum(train_stats['label_stats']['class_distribution'].values())
    test_total = sum(test_stats['label_stats']['class_distribution'].values())
    
    stats = {
        'train': {
            'image_count': len(train_stats['image_stats']['sizes']),
            'total_traffic_lights': train_total,
            'class_distribution': {
                CLASS_NAMES[k]: v for k, v in train_stats['label_stats']['class_distribution'].items()
            },
            'class_percentages': {
                CLASS_NAMES[k]: f"{(v/train_total)*100:.2f}%" 
                for k, v in train_stats['label_stats']['class_distribution'].items()
            },
            'lights_per_image': {
                'mean': float(train_stats['label_stats']['mean_lights_per_image']),
                'std': float(train_stats['label_stats']['std_lights_per_image']),
                'max': int(train_stats['label_stats']['max_lights_per_image'])
            },
            'box_statistics': {
                'mean_width': float(train_stats['label_stats']['mean_box_width']),
                'mean_height': float(train_stats['label_stats']['mean_box_height']),
                'mean_area': float(train_stats['label_stats']['mean_box_area'])
            },
            'box_size_categories': {
                'small': train_stats['label_stats']['small_boxes'],
                'medium': train_stats['label_stats']['medium_boxes'],
                'large': train_stats['label_stats']['large_boxes']
            },
            'image_statistics': {
                'mean_width': float(train_stats['image_stats']['mean_width']),
                'mean_height': float(train_stats['image_stats']['mean_height']),
                'std_width': float(train_stats['image_stats']['std_width']),
                'std_height': float(train_stats['image_stats']['std_height']),
                'min_size': train_stats['image_stats']['min_size'],
                'max_size': train_stats['image_stats']['max_size']
            }
        },
        'test': {
            'image_count': len(test_stats['image_stats']['sizes']),
            'total_traffic_lights': test_total,
            'class_distribution': {
                CLASS_NAMES[k]: v for k, v in test_stats['label_stats']['class_distribution'].items()
            },
            'class_percentages': {
                CLASS_NAMES[k]: f"{(v/test_total)*100:.2f}%" 
                for k, v in test_stats['label_stats']['class_distribution'].items()
            },
            'lights_per_image': {
                'mean': float(test_stats['label_stats']['mean_lights_per_image']),
                'std': float(test_stats['label_stats']['std_lights_per_image']),
                'max': int(test_stats['label_stats']['max_lights_per_image'])
            },
            'box_statistics': {
                'mean_width': float(test_stats['label_stats']['mean_box_width']),
                'mean_height': float(test_stats['label_stats']['mean_box_height']),
                'mean_area': float(test_stats['label_stats']['mean_box_area'])
            },
            'box_size_categories': {
                'small': test_stats['label_stats']['small_boxes'],
                'medium': test_stats['label_stats']['medium_boxes'],
                'large': test_stats['label_stats']['large_boxes']
            },
            'image_statistics': {
                'mean_width': float(test_stats['image_stats']['mean_width']),
                'mean_height': float(test_stats['image_stats']['mean_height']),
                'std_width': float(test_stats['image_stats']['std_width']),
                'std_height': float(test_stats['image_stats']['std_height']),
                'min_size': test_stats['image_stats']['min_size'],
                'max_size': test_stats['image_stats']['max_size']
            }
        }
    }
    
    return stats


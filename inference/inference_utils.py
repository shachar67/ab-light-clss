from pathlib import Path
from utils.logger import setup_logger

logger = setup_logger(__name__)


def save_detections(detections, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        f.write("image_name x1 y1 x2 y2 confidence class\n")
        
        for det in detections:
            line = f"{det['image_name']} {det['x1']:.10f} {det['y1']:.10f} " \
                   f"{det['x2']:.10f} {det['y2']:.10f} {det['confidence']:.10f} {det['class']}\n"
            f.write(line)
    
    logger.info(f"Saved {len(detections)} detections to: {output_file}")


def compute_and_print_statistics(detections):
    if len(detections) == 0:
        logger.warning("No detections found!")
        return
    
    green_count = sum(1 for d in detections if d['class'] == 0)
    red_count = sum(1 for d in detections if d['class'] == 1)
    unique_images = set(d['image_name'] for d in detections)
    avg_conf = sum(d['confidence'] for d in detections) / len(detections)
    
    logger.info("="*80)
    logger.info("Detection Statistics")
    logger.info("="*80)
    logger.info(f"Total detections: {len(detections)}")
    logger.info(f"Unique images: {len(unique_images)}")
    logger.info(f"Detections per image: {len(detections) / len(unique_images):.2f}")
    logger.info(f"Class distribution:")
    logger.info(f"  GREEN (0): {green_count} ({green_count/len(detections)*100:.1f}%)")
    logger.info(f"  RED (1): {red_count} ({red_count/len(detections)*100:.1f}%)")
    logger.info(f"Average confidence: {avg_conf:.4f}")
    logger.info("="*80)


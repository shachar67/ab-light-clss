import argparse
import torch

from utils.checkpoint import load_model_from_checkpoint
from data import create_test_loader
from inference import InferenceEngine, save_detections, compute_and_print_statistics
from utils import setup_logger

logger = setup_logger(__name__)


def main(args):
    logger.info("="*80)
    logger.info("Traffic Light Detection and Classification - Testing")
    logger.info("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    model, checkpoint_config = load_model_from_checkpoint(
        args.load_from,
        device=str(device)
    )
    optimal_threshold = checkpoint_config.get('optimal_threshold', 0.5)
    logger.info(f"Using optimal threshold: {optimal_threshold:.3f}")
    
    test_loader = create_test_loader(
        args.data_dir, args.img_size, args.batch_size, args.num_workers
    )
    
    engine = InferenceEngine(model, device, color_threshold=optimal_threshold)
    
    logger.info(f"Running inference on {len(test_loader.dataset)} images...")
    logger.info(f"Confidence threshold: {args.conf_threshold}")
    
    detections = engine.run(test_loader, conf_threshold=args.conf_threshold)
    
    save_detections(detections, args.detections_file)
    compute_and_print_statistics(detections)
    
    logger.info("="*80)
    logger.info("To evaluate performance, run:")
    logger.info(f"python assignment_files/evaluate_performance.py "
               f"--data_dir={args.data_dir} --detections_file={args.detections_file}")
    logger.info("="*80)


def parse_args():
    parser = argparse.ArgumentParser(description='Test traffic light color classifier')
    
    parser.add_argument('--load_from', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to test data')
    parser.add_argument('--detections_file', type=str, required=True, help='Output file')
    parser.add_argument('--img_size', type=int, default=640, help='Image size')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--conf_threshold', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)

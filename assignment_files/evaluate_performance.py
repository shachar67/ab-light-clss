from tqdm import tqdm
from collections import defaultdict
import argparse
import os
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Handle different ultralytics versions
try:
    from ultralytics.utils.metrics import DetMetrics, box_iou
    from ultralytics.utils.plotting import Annotator
except ImportError:
    try:
        from ultralytics.yolo.utils.metrics import DetMetrics, box_iou
        from ultralytics.yolo.utils.plotting import Annotator
    except ImportError:
        print("Error: Could not import ultralytics metrics. Please ensure ultralytics is installed.")
        print("Try: pip install ultralytics")
        exit(1)

TRAFFIC_LIGHT_ID = 9
NAMES = ["green", "red"]
NAMES_DICT = {0: "green", 1: "red"}

def calc_tp(detections, labels):
    """Calculate true positives at multiple IoU thresholds (0.5 to 0.95)."""
    iouv = torch.linspace(0.5, 0.95, 10)
    iou = box_iou(labels[:, 1:], detections[:, :4])
    correct = np.zeros((detections.shape[0], iouv.shape[0])).astype(bool)
    correct_class = labels[:, 0:1] == detections[:, 5]
    for i in range(len(iouv)):
        x = torch.where((iou >= iouv[i]) & correct_class)  # IoU > threshold and classes match
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]),
                                1).cpu().numpy()  # [label, detect, iou]
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                # matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return torch.tensor(correct, dtype=torch.bool)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./traffic_light_data/validation")
    parser.add_argument("--detections_file", type=str, default="./predictions/detections.txt")
    args = parser.parse_args()

    data_dir = args.data_dir
    detections_file = args.detections_file
    predictions_dir = os.path.join(os.path.dirname(detections_file), "prediction_images")
    results_file = os.path.join(os.path.dirname(detections_file), "results.txt")
    os.makedirs(predictions_dir, exist_ok=True)

    metrics = DetMetrics(names=NAMES_DICT)

    with open(detections_file, "r") as f:
        lines = f.readlines()[1:]

    detections_dict = defaultdict(list)
    for line in lines:
        key = line.split(" ")[0]
        detections_list = line.split(" ")[1:]
        detections_list[-1] = detections_list[-1].replace("\n", "")
        detections_list = [float(x) for x in detections_list]
        detections_dict[key].append(detections_list)

    all_pred_boxes = []
    all_gt_boxes = []
    all_tps = []
    for image_file, detections in tqdm(detections_dict.items(), total=len(detections_dict), desc="evaluating"):

        full_filename = os.path.join(data_dir, "images", image_file)
        labels_file = full_filename.replace("images", "labels").replace(".jpg", ".txt")
        image = Image.open(full_filename)
        width, height = image.size  # PIL returns (width, height)

        # Resize detections to original image size
        pred_boxes = torch.Tensor(detections)
        pred_boxes[:, 0] *= width
        pred_boxes[:, 1] *= height
        pred_boxes[:, 2] *= width
        pred_boxes[:, 3] *= height
        all_pred_boxes.extend(pred_boxes)

        # Load ground truth boxes
        gt_boxes = []
        with open(labels_file, "r") as f:
            for line in f.readlines():
                c, xc, yc, w, h = line.split()
                x, y = float(xc) - float(w) / 2, float(yc) - float(h) / 2
                x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
                c = int(c)
                b = [x, y, x + w, y + h]
                gt_box = [c] + b
                gt_boxes.append(gt_box)
            all_gt_boxes.extend(gt_boxes)

        # Calculate TP for metrics
        tp = calc_tp(pred_boxes, torch.Tensor(gt_boxes))
        all_tps.append(tp)

        # Draw bounding boxes - ONLY PREDICTIONS with T/F labels
        image = np.ascontiguousarray(image)
        annotator = Annotator(image)

        # For each prediction, find if it matches any ground truth
        gt_tensor = torch.Tensor(gt_boxes) if len(gt_boxes) > 0 else torch.zeros((0, 5))
        
        for pred_box in pred_boxes:
            pred_class = int(pred_box[-1].item())
            pred_bbox = pred_box[:4].unsqueeze(0)  # Shape: (1, 4)
            
            # Find best matching ground truth
            is_correct = False
            if len(gt_boxes) > 0:
                # Calculate IoU with all ground truth boxes
                # gt_tensor[:, 1:5] has shape (N, 4), pred_bbox has shape (1, 4)
                gt_bboxes = gt_tensor[:, 1:5]  # Shape: (N, 4)
                iou = box_iou(gt_bboxes, pred_bbox).squeeze()  # Shape: (N,)
                
                # Handle case of single GT box (iou becomes scalar)
                if gt_bboxes.shape[0] == 1:
                    iou = iou.unsqueeze(0)
                
                # Check if any GT has IoU > 0.5 and same class
                for idx, iou_val in enumerate(iou):
                    if iou_val > 0.5:
                        gt_class = int(gt_tensor[idx, 0].item())
                        if gt_class == pred_class:
                            is_correct = True
                            break
            
            # Create label with T/F prefix
            prefix = "T" if is_correct else "F"
            label_text = f"{prefix}_pred_{NAMES[pred_class]}"
            
            # Color: Green for correct, Red for incorrect
            if is_correct:
                box_color = (0, 200, 0)  # Bright green for correct
                txt_color = (255, 255, 255)  # White text
            else:
                box_color = (200, 0, 0)  # Bright red for incorrect
                txt_color = (255, 255, 255)  # White text
            
            # Draw box - use original pred_box[:4] for coordinates
            b = pred_box[:4].cpu().numpy().tolist()
            annotator.box_label(b, label_text, color=box_color, txt_color=txt_color)

        # Save visualization
        frame = annotator.result()  
        plt.figure(figsize=(12, 8))
        plt.imshow(frame)
        plt.axis('off')
        plt.title(f"{image_file}\n(T = Correct, F = Incorrect)", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(predictions_dir, os.path.basename(image_file)), dpi=150, bbox_inches='tight')
        plt.close()


    # collect relevant data from test predictions
    all_gt_boxes_ = torch.Tensor(all_gt_boxes)
    all_pred_boxes_ = torch.vstack(all_pred_boxes)
    all_tps_ = torch.cat(all_tps, dim=0).int().numpy()

    # calculate map
    conf = all_pred_boxes_[:, -2].numpy()
    pred_cls = all_pred_boxes_[:, -1].numpy()
    gt_cls = all_gt_boxes_[:, 0].numpy()
    metrics.process(all_tps_, conf, pred_cls, gt_cls)

    # calculate map
    mean_results = metrics.mean_results()
    precision, recall, mAP50, mAP50_95 = mean_results

    # Calculate per-class metrics
    per_class_results = metrics.class_result(0)  # Results per class
    
    # Calculate metrics for each class manually
    def calculate_per_class_metrics(pred_cls, gt_cls, all_tps_, conf, class_id):
        """Calculate precision and recall for a specific class."""
        # Filter predictions and ground truth for this class
        pred_mask = pred_cls == class_id
        gt_mask = gt_cls == class_id
        
        # True positives for this class (at IoU threshold 0.5, which is index 0 in all_tps_)
        tp = all_tps_[pred_mask, 0].sum() if pred_mask.any() else 0
        
        # False positives: predictions of this class that are not TP
        fp = pred_mask.sum() - tp
        
        # False negatives: ground truth of this class that were not detected
        fn = gt_mask.sum() - tp
        
        # Calculate precision and recall
        precision_class = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_class = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_class = 2 * (precision_class * recall_class) / (precision_class + recall_class) if (precision_class + recall_class) > 0 else 0
        
        return {
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'precision': precision_class,
            'recall': recall_class,
            'f1': f1_class,
            'support': int(gt_mask.sum())
        }
    
    # Get per-class metrics
    green_metrics = calculate_per_class_metrics(pred_cls, gt_cls, all_tps_, conf, 0)
    red_metrics = calculate_per_class_metrics(pred_cls, gt_cls, all_tps_, conf, 1)

    # write and print results
    results_str = f"Precision: {precision:.3f}, Recall: {recall:.3f}, mAP50: {mAP50:.3f}, mAP50_95: {mAP50_95:.3f}\n"
    print(f"Done:\n{results_str}")
    
    # Print per-class metrics
    print("=" * 80)
    print("PER-CLASS METRICS:")
    print("=" * 80)
    print(f"{'Class':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<10}")
    print("-" * 80)
    print(f"{'GREEN':<10} | {green_metrics['precision']:<10.3f} | {green_metrics['recall']:<10.3f} | {green_metrics['f1']:<10.3f} | {green_metrics['support']:<10}")
    print(f"{'RED':<10} | {red_metrics['precision']:<10.3f} | {red_metrics['recall']:<10.3f} | {red_metrics['f1']:<10.3f} | {red_metrics['support']:<10}")
    print("-" * 80)
    print(f"\nDetailed Breakdown:")
    print(f"  GREEN - TP: {green_metrics['tp']}, FP: {green_metrics['fp']}, FN: {green_metrics['fn']}")
    print(f"  RED   - TP: {red_metrics['tp']}, FP: {red_metrics['fp']}, FN: {red_metrics['fn']}")
    print("=" * 80)
    
    # Write to file with per-class metrics
    with open(results_file, "w") as f:
        f.write(results_str)
        f.write("\n" + "=" * 80 + "\n")
        f.write("PER-CLASS METRICS:\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Class':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<10}\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'GREEN':<10} | {green_metrics['precision']:<10.3f} | {green_metrics['recall']:<10.3f} | {green_metrics['f1']:<10.3f} | {green_metrics['support']:<10}\n")
        f.write(f"{'RED':<10} | {red_metrics['precision']:<10.3f} | {red_metrics['recall']:<10.3f} | {red_metrics['f1']:<10.3f} | {red_metrics['support']:<10}\n")
        f.write("-" * 80 + "\n")
        f.write(f"\nDetailed Breakdown:\n")
        f.write(f"  GREEN - TP: {green_metrics['tp']}, FP: {green_metrics['fp']}, FN: {green_metrics['fn']}\n")
        f.write(f"  RED   - TP: {red_metrics['tp']}, FP: {red_metrics['fp']}, FN: {red_metrics['fn']}\n")
        f.write("=" * 80 + "\n")
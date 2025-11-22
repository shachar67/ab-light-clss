# Traffic Light Color Classifier

Two-stage system for detecting traffic lights and classifying colors (RED/GREEN) using YOLOv8 and a lightweight binary classifier.

## Quick Start

**Train:**
```bash
python train.py --data_dir=./assignment_files/traffic_light_data/train
```

**Test:**
```bash
python test.py \
  --load_from=./checkpoints/model.pt \
  --data_dir=./assignment_files/traffic_light_data/test \
  --detections_file=./detections.txt
```

**Evaluate:**
```bash
python assignment_files/evaluate_performance.py \
  --data_dir=./assignment_files/traffic_light_data/test \
  --detections_file=./detections.txt
```

## Architecture

```
models/          # Model components (YOLO, classifier)
utils/           # Utilities (config, validation, logging, checkpoint)
training/        # Training components (trainer, evaluator, metrics)
inference/       # Inference components (engine, utilities)
data/            # Data loading and analysis
visualization/   # Visualization (training curves, dataset plots)
```

### Neural Network Architecture

```mermaid
flowchart LR
    Input[Input Image<br/>3 × 640 × 640] --> YOLODet[YOLOv8 Detection<br/>Frozen Backbone]
    
    YOLODet -->|Bounding Boxes| CoordTrans[Coordinate<br/>Transform]
    YOLODet -->|Forward Pass| YOLOFeat[YOLOv8 Features<br/>Layer 9<br/>Frozen]
    
    YOLOFeat -->|Feature Map| Adapter{Spatial<br/>Adapter?}
    
    Adapter -->|Yes| AdapterLayer[Spatial Adapter<br/>Trainable]
    Adapter -->|No| FeatMap[Feature Map]
    
    AdapterLayer -->|Adapted Features| FeatMap
    
    FeatMap -->|Feature Map| ROIPool[ROI Align<br/>7 × 7]
    CoordTrans -->|Boxes| ROIPool
    
    ROIPool -->|C × 7 × 7| GAP[GAP<br/>1 × 1]
    GAP -->|C × 1 × 1| FC1[FC: C→128<br/>ReLU+Dropout]
    FC1 -->|128| FC2[FC: 128→64<br/>ReLU+Dropout]
    FC2 -->|64| FC3[FC: 64→1<br/>Logits]
    FC3 -->|Sigmoid| Output[Color Output<br/>GREEN/RED]
    
    style Input fill:#E3F2FD,stroke:#1976D2,stroke-width:2px,color:#000000
    style YOLODet fill:#E0E0E0,stroke:#424242,stroke-width:2px,color:#000000
    style YOLOFeat fill:#E0E0E0,stroke:#424242,stroke-width:2px,color:#000000
    style AdapterLayer fill:#FFF9C4,stroke:#F57F17,stroke-width:2px,color:#000000
    style FeatMap fill:#90CAF9,stroke:#1976D2,stroke-width:2px,color:#000000
    style ROIPool fill:#C8E6C9,stroke:#388E3C,stroke-width:2px,color:#000000
    style CoordTrans fill:#C8E6C9,stroke:#388E3C,stroke-width:2px,color:#000000
    style GAP fill:#F8BBD0,stroke:#C2185B,stroke-width:2px,color:#000000
    style FC1 fill:#F8BBD0,stroke:#C2185B,stroke-width:2px,color:#000000
    style FC2 fill:#F8BBD0,stroke:#C2185B,stroke-width:2px,color:#000000
    style FC3 fill:#F8BBD0,stroke:#C2185B,stroke-width:2px,color:#000000
    style Output fill:#CE93D8,stroke:#7B1FA2,stroke-width:2px,color:#000000
```

**Legend:**
- Gray boxes: Frozen YOLOv8 backbone (not trained)
- Yellow box: Optional trainable adapter
- Green boxes: Feature processing (coordinate transform, ROI pooling)
- Pink boxes: Trainable classifier layers
- Purple box: Final output

### Key Features

- **Modular Design**: Each component has a single, focused responsibility
- **Frozen YOLOv8**: Preserves detection capability, faster training
- **Feature-based Classification**: ~50K parameters, shares computation
- **Mixed Precision**: 2x faster training with AMP
- **ROI Align**: Efficient batched feature extraction

**Note:** Submission results (trained model, detections, and results) are located in `submission_results_files/` directory - tagged for either layer 5 or layer 9 as features for the classification head. Results are similar so it's a choice between edge perfomance and scalability/generalizability.

## Project Structure

```
.
├── train.py                      # Training entry point
├── test.py                       # Inference entry point
│
├── models/                       # Model components
│   ├── yolo_detector.py         # YOLO detection
│   ├── feature_extractor.py     # Feature extraction
│   ├── adapter.py               # Spatial adapter
│   ├── traffic_light_classifier.py  # Binary classifier
│   └── yolo_feature_extractor.py    # Combined extractor
│
├── training/                     # Training components
│   ├── trainer.py               # Training loop
│   ├── evaluator.py             # Validation & threshold calibration
│   └── metrics_tracker.py       # Metrics tracking
│
├── inference/                    # Inference components
│   ├── inference_engine.py      # Inference orchestration
│   └── inference_utils.py       # Detection I/O utilities
│
├── data/                         # Data handling
│   ├── traffic_light_dataset.py # PyTorch Dataset
│   ├── data_utils.py            # DataLoader creation
│   └── dataset_analysis.py      # Dataset analysis functions
│
├── utils/                        # Utilities
│   ├── config.py                # Constants
│   ├── validation.py            # Input validation
│   ├── logger.py                # Logging setup
│   ├── checkpoint.py            # Checkpoint save/load
│   ├── coordinate_transformer.py # Coordinate transforms
│   ├── roi_pooler.py            # ROI pooling
│   └── batch_processing.py      # Batch preparation
│
├── visualization/                # Visualization
│   ├── training_visualizations.py  # Training curves
│   └── dataset_visualizations.py   # Dataset plots
│
├── checkpoints/                  # Model checkpoints
└── assignment_files/             # Test data & evaluation
```

## Training Options

```bash
python train.py --data_dir=<path> [OPTIONS]

# Required:
--data_dir=<path>              # Path to training data

# Optional:
--output_dir=./checkpoints     # Output directory (default: ./checkpoints)
--epochs=30                    # Number of epochs (default: 30)
--batch_size=4                 # Batch size (default: 4)
--lr=0.001                     # Learning rate (default: 0.001)
--hidden_dim=128               # Hidden dimension (default: 128)
--dropout=0.3                  # Dropout rate (default: 0.3)
--use_amp                      # Enable mixed precision (default: True)
--use_adapter                  # Use trainable adapter layer
--yolo_model=yolov8n.pt        # YOLO model (default: yolov8n.pt)
--num_workers=4                # DataLoader workers (default: 4)
```

## Output Format

Detections saved in format:
```
image_name x1 y1 x2 y2 confidence class
```
- Coordinates normalized to [0, 1]
- `class`: 0 (GREEN) or 1 (RED)

## Dependencies

```bash
pip install -r requirements.txt
```

Core dependencies:
- torch >= 2.0.0
- torchvision >= 0.15.0
- ultralytics >= 8.0.0
- Pillow, opencv-python, numpy, matplotlib

## Performance

**Training** (GTX 1080):
- ~1 min/epoch with AMP
- ~30 min total (30 epochs)

**Inference:**
- ~20ms per image

**Memory:**
- ~2-4GB GPU (batch_size=4)

## Documentation

- `INSTALLATION.md` - Setup and installation instructions

## Design Principles

Built with modular design for maintainability and testability. Each component follows single responsibility principle.

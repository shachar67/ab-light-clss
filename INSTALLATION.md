# Installation Instructions

This document provides step-by-step instructions to set up the environment and reproduce the results for the Traffic Light Color Classifier project.

## Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended) or CPU
- Git (for cloning the repository if needed)

## Option 1: Using pip (Recommended)

### Step 1: Create a Virtual Environment

```bash
# Create a new virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install required packages
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
# Test PyTorch installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Test Ultralytics installation
python -c "from ultralytics import YOLO; print('Ultralytics YOLOv8 installed successfully')"
```

## Option 2: Using Conda

### Step 1: Create Conda Environment

```bash
# Create environment from yml file
conda env create -f environment.yml

# Activate the environment
conda activate traffic_light_classifier
```

### Step 2: Verify Installation

```bash
# Test PyTorch installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Test Ultralytics installation
python -c "from ultralytics import YOLO; print('Ultralytics YOLOv8 installed successfully')"
```

## Setting Up Assignment Files

The `assignment_files/` directory contains files provided by Autobrains. You need to add these files:

1. **Add all original assignment files** from Autobrains to `assignment_files/`
2. **Keep the modified `evaluate_performance.py`** - This repository contains a modified version with compatibility improvements for different ultralytics versions

The directory should contain:
- `traffic_light_data/` - Training and test datasets
- `docs/` - Documentation
- `README.MD` - Assignment instructions
- `evaluate_performance.py` - Use the modified version from this repository
- Other example files

**Note:** Submission results (trained model, detections, and results) are located in `submission_results_files/` directory.

## Reproducing Results

### Step 1: Verify Data Structure

Ensure the data is organized as follows:

```
assignment_files/
  traffic_light_data/
    train/
      images/
        *.jpg
      labels/
        *.txt
    test/
      images/
        *.jpg
      labels/
        *.txt
```

### Step 1.5: Analyze Dataset (Optional)

The dataset analysis functions are available in `data/dataset_analysis.py` and visualization functions in `visualization/dataset_visualizations.py`. These can be imported and used programmatically for custom analysis scripts.

### Step 2: Train the Model

```bash
python train.py --data_dir=./assignment_files/traffic_light_data/train
```

This will:
- Train the classifier for 30 epochs (default)
- Save the best model to `./checkpoints/model.pt` (or `--output_dir` if specified)
- Save the last epoch to `./checkpoints/last.pt`
- Generate training curves in the checkpoint directory

Training takes approximately 10-20 minutes on a GPU or 30-60 minutes on CPU (depending on hardware).

### Step 3: Run Inference

```bash
python test.py --load_from=./checkpoints/model.pt --data_dir=./assignment_files/traffic_light_data/test --detections_file=./detections.txt
```

This will:
- Load the trained model
- Run detection and classification on test images
- Save detections to `detections.txt`

### Step 4: Evaluate Performance

```bash
python assignment_files/evaluate_performance.py --data_dir=./assignment_files/traffic_light_data/test --detections_file=./detections.txt
```

This will:
- Calculate precision, recall, mAP50, and mAP50-95
- Generate visualization images in `./prediction_images/`
- Save results to `results.txt`

## Expected Output

After running the evaluation, you should see output similar to:

```
Precision: 0.750, Recall: 0.561, mAP50: 0.623, mAP50_95: 0.335
```

## Troubleshooting

### CUDA Out of Memory

If you encounter CUDA out of memory errors:

```bash
# Reduce batch size during training
python train.py --data_dir=./assignment_files/traffic_light_data/train --batch_size=2

# Reduce batch size during testing
python test.py --load_from=./checkpoints/model.pt --data_dir=./assignment_files/traffic_light_data/test --detections_file=./detections.txt --batch_size=1
```

### YOLOv8 Model Download

The first time you run the code, YOLOv8 will automatically download the pretrained model. Ensure you have an internet connection.

### Missing Dependencies

If you encounter import errors:

```bash
# Reinstall specific package
pip install --upgrade ultralytics

# Or reinstall all dependencies
pip install -r requirements.txt --force-reinstall
```

### Windows-specific Issues

On Windows, if you encounter multiprocessing errors, use `--num_workers=0`:

```bash
python train.py --data_dir=./assignment_files/traffic_light_data/train --num_workers=0
python test.py --load_from=./checkpoints/model.pt --data_dir=./assignment_files/traffic_light_data/test --detections_file=./detections.txt --num_workers=0
```

## Hardware Requirements

- **Minimum**: 8GB RAM, CPU (training will be slow)
- **Recommended**: 16GB RAM, NVIDIA GPU with 4GB+ VRAM
- **Storage**: ~500MB for models and data

## Additional Information

For more details on the implementation and architecture, refer to `README.md`.


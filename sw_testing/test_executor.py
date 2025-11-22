import subprocess
import sys
from pathlib import Path
from data.dataset_analysis import analyze_image_sizes, analyze_labels, create_statistics_summary
from visualization.dataset_visualizations import plot_dataset_statistics

class TestExecutor:
    
    def __init__(self, test_results_dir: Path):
        self.test_results_dir = test_results_dir
        self.data_dir = Path('assignment_files/traffic_light_data')
        
    def run_dataset_analysis(self):
        analysis_dir = self.test_results_dir / 'analysis_results'
        analysis_dir.mkdir(parents=True, exist_ok=True)
        
        train_image_stats = analyze_image_sizes(self.data_dir / 'train' / 'images')
        train_label_stats = analyze_labels(self.data_dir / 'train' / 'labels')
        
        test_image_stats = analyze_image_sizes(self.data_dir / 'test' / 'images')
        test_label_stats = analyze_labels(self.data_dir / 'test' / 'labels')
        
        plot_dataset_statistics(
            {'image_stats': train_image_stats, 'label_stats': train_label_stats},
            {'image_stats': test_image_stats, 'label_stats': test_label_stats},
            output_dir=str(analysis_dir)
        )
        
        stats = create_statistics_summary(
            {'image_stats': train_image_stats, 'label_stats': train_label_stats},
            {'image_stats': test_image_stats, 'label_stats': test_label_stats}
        )
        
        import json
        with open(analysis_dir / 'dataset_statistics.json', 'w') as f:
            json.dump(stats, f, indent=4)
    
    def run_training(self):
        checkpoint_dir = self.test_results_dir / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            sys.executable, 'train.py',
            '--data_dir', str(self.data_dir / 'train'),
            '--output_dir', str(checkpoint_dir),
            '--epochs', '1',
            '--batch_size', '2',
            '--val_freq', '1',
            '--num_workers', '0'
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=Path.cwd()
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Training failed:\n{result.stderr}")
    
    def run_inference(self):
        checkpoint_dir = self.test_results_dir / 'checkpoints'
        detections_file = self.test_results_dir / 'detections.txt'
        
        checkpoint_path = checkpoint_dir / 'model.pt'
        if not checkpoint_path.exists():
            checkpoint_path = checkpoint_dir / 'last.pt'
        
        cmd = [
            sys.executable, 'test.py',
            '--load_from', str(checkpoint_path),
            '--data_dir', str(self.data_dir / 'test'),
            '--detections_file', str(detections_file),
            '--batch_size', '2',
            '--num_workers', '0'
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=Path.cwd()
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Inference failed:\n{result.stderr}")
    
    def run_evaluation(self):
        detections_file = self.test_results_dir / 'detections.txt'
        
        cmd = [
            sys.executable, 'assignment_files/evaluate_performance.py',
            '--data_dir', str(self.data_dir / 'test'),
            '--detections_file', str(detections_file)
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=Path.cwd()
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Evaluation failed:\n{result.stderr}")


from pathlib import Path
from typing import Dict

class TestValidator:
    
    def __init__(self, test_results_dir: Path):
        self.test_results_dir = test_results_dir
    
    def validate_all_files(self) -> Dict:
        result = {
            'all_correct': True,
            'missing_files': [],
            'wrong_location_files': []
        }
        
        required_files = [
            (self.test_results_dir / 'analysis_results' / 'class_distribution.png', 'Dataset analysis plot'),
            (self.test_results_dir / 'analysis_results' / 'box_sizes.png', 'Dataset analysis plot'),
            (self.test_results_dir / 'analysis_results' / 'position_heatmap.png', 'Dataset analysis plot'),
            (self.test_results_dir / 'analysis_results' / 'lights_per_image.png', 'Dataset analysis plot'),
            (self.test_results_dir / 'analysis_results' / 'box_aspect_ratios.png', 'Dataset analysis plot'),
            (self.test_results_dir / 'analysis_results' / 'box_size_categories.png', 'Dataset analysis plot'),
            (self.test_results_dir / 'analysis_results' / 'dataset_statistics.json', 'Dataset statistics JSON'),
            (self.test_results_dir / 'checkpoints' / 'last.pt', 'Training checkpoint'),
            (self.test_results_dir / 'checkpoints' / 'training_curves.png', 'Training curves plot'),
            (self.test_results_dir / 'detections.txt', 'Inference detections file'),
            (self.test_results_dir / 'results.txt', 'Evaluation results file'),
        ]
        
        for file_path, description in required_files:
            if not file_path.exists():
                result['all_correct'] = False
                result['missing_files'].append(f"{description}: {file_path}")
            else:
                abs_file_path = file_path.resolve()
                abs_test_dir = self.test_results_dir.resolve()
                if not str(abs_file_path).startswith(str(abs_test_dir)):
                    result['all_correct'] = False
                    rel_path = file_path.relative_to(Path.cwd())
                    expected_path = self.test_results_dir / rel_path.relative_to(self.test_results_dir.parent) if rel_path.is_relative_to(self.test_results_dir.parent) else self.test_results_dir / file_path.name
                    result['wrong_location_files'].append((
                        str(file_path),
                        str(expected_path)
                    ))
        
        checkpoint_dir = self.test_results_dir / 'checkpoints'
        has_model = (checkpoint_dir / 'model.pt').exists()
        has_last = (checkpoint_dir / 'last.pt').exists()
        
        if not has_model and not has_last:
            result['all_correct'] = False
            result['missing_files'].append(f"Training checkpoint: {checkpoint_dir / 'model.pt'} or {checkpoint_dir / 'last.pt'}")
        
        prediction_images_dir = self.test_results_dir / 'prediction_images'
        if not prediction_images_dir.exists():
            result['all_correct'] = False
            result['missing_files'].append(f"Prediction images directory: {prediction_images_dir}")
        else:
            image_extensions = ['.png', '.jpg', '.jpeg']
            image_files = [f for f in prediction_images_dir.iterdir() if f.is_file() and f.suffix.lower() in image_extensions]
            if len(image_files) == 0:
                all_files = [f for f in prediction_images_dir.iterdir() if f.is_file()]
                if len(all_files) == 0:
                    result['all_correct'] = False
                    result['missing_files'].append(f"Prediction images: {prediction_images_dir} (directory exists but is empty)")
                else:
                    extensions_found = set(f.suffix.lower() for f in all_files)
                    result['all_correct'] = False
                    result['missing_files'].append(f"Prediction images: {prediction_images_dir} (directory exists with {len(all_files)} files but no image files - found extensions: {extensions_found})")
        
        return result

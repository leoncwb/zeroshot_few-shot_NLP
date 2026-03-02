# Zero-shot vs Few-shot Learning with CLIP

This project compares zero-shot and few-shot approaches for visual classification of solar panel inspection images.

## Methods

### Zero-shot
Direct CLIP similarity-based classification.

### Few-shot
Image embeddings extracted from CLIP (ViT-B/32) followed by a Logistic Regression linear probe trained on a balanced validation set.

## Results

| Method      | F1 Macro |
|------------|----------|
| Zero-shot  | ~0.20    |
| Few-shot   | ~0.69    |

Few-shot significantly improves performance by adapting pretrained representations to the target domain.

## Requirements

- Python 3.11
- torch
- transformers
- scikit-learn
- pillow
- tqdm

## Run

Zero-shot:

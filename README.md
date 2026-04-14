# Heart Sound Classification

This project classifies heart sounds as **Normal** or **Abnormal**
using the PhysioNet 2016 dataset.

## Pipeline
.wav → Mel Spectrogram → CNN → Classification

## Model
- CNN with 3 convolution layers
- Binary Cross-Entropy loss
- Evaluated using F1-score

## How to Run
1. Install requirements
2. Run `model/train.py`

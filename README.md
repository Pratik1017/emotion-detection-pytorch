# Real-Time Emotion Detection using PyTorch (CNN)

A convolutional neural network (CNN) built in PyTorch that classifies facial expressions into 7 emotions, with real-time prediction from a webcam using OpenCV.

## Dataset
- Source: [Facial Emotion Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/fahadullaha/facial-emotion-recognition-dataset), a preprocessed combination of FER2013 and RAF-DB
- 7 classes: angry, disgust, fear, happy, neutral, sad, surprise
- 6,000 images per class (42,000 total, balanced)

## Results
| Metric | Value |
|---|---|
| Test accuracy | 73% |

Add here: confusion matrix image, per-class accuracy, training/validation curves (save them in `assets/`).

## Model
- Framework: PyTorch
- Architecture: [describe layers, e.g. 4 conv blocks + fully connected head]
- Regularization: data augmentation, dropout, batch normalization
- Optimizer / loss / epochs: [fill in]

## Project Structure
```
emotion-detection-pytorch/
├── notebooks/      # training notebook
├── src/            # scripts (train, evaluate, real-time webcam)
├── models/         # saved weights
├── assets/         # screenshots, confusion matrix, demo GIF
├── data/           # dataset (not tracked in git)
├── requirements.txt
└── README.md
```

## Setup
```bash
git clone https://github.com/Pratik1017/emotion-detection-pytorch.git
cd emotion-detection-pytorch
pip install -r requirements.txt
```
Download the dataset from Kaggle and place it in `data/processed_data/`.

## Usage
```bash
# Train (or open the notebook in notebooks/)
python src/train.py

# Real-time webcam demo
python src/webcam.py
```

## Tech Stack
Python, PyTorch, OpenCV, NumPy, Matplotlib, Scikit-learn

## Author
Pratik Deshmukh | [GitHub](https://github.com/Pratik1017)

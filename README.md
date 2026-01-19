# Genomic Predictor with ML

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **machine learning pipeline** for predicting promoter sequences in DNA using k-mer frequency features and Support Vector Machines (SVM).

## 🧬 Overview

This project demonstrates a complete ML workflow for genomic classification:
1. Generate synthetic DNA sequences with promoter motifs
2. Extract k-mer frequency features
3. Train and tune an SVM classifier
4. Deploy a prediction script for new sequences

## 📁 Project Structure

```
Genomic-Predictor-with-ML/
├── predict.py              # CLI prediction script
├── src/
│   ├── features.py         # Feature extraction module
│   └── generate_dummy_data.py
├── notebooks/
│   └── model_training.ipynb
├── models/
│   ├── promoter_predictor.pkl
│   ├── roc_curve.png
│   └── model_metadata.txt
├── data/
│   ├── promoters.fasta
│   └── non_promoters.fasta
└── tests/
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Genomic-Predictor-with-ML.git
cd Genomic-Predictor-with-ML

# Install dependencies
conda install pandas scikit-learn matplotlib joblib
# OR
pip install pandas scikit-learn matplotlib joblib
```

### Making Predictions

```bash
# Predict a single sequence
python predict.py ATGATGATGCGCGCGCTATAAAAGGCCTT...

# Predict from a FASTA file
python predict.py --file sequences.fasta

# Read from stdin
echo "ATGATGATGCGCGCGC" | python predict.py --stdin
```

### Example Output

```
Loading model...
✅ Model loaded successfully

============================================================
PREDICTION RESULTS
============================================================

📍 Sequence: input
   Length: 200 bp
   GC Content: 50.0%

   🎯 Prediction: PROMOTER
   📊 Probability (Promoter): 0.8532
   📊 Probability (Non-Promoter): 0.1468
   💪 Confidence: 85.3%
```

## 📊 Model Performance

| Metric    | Score |
| --------- | ----- |
| Accuracy  | 80.0% |
| Precision | 92.9% |
| Recall    | 65.0% |
| F1-Score  | 76.5% |
| AUC       | 87.5% |

### ROC Curve

![ROC Curve](models/roc_curve.png)

## 🔧 Training Your Own Model

```bash
# 1. Generate training data
python src/generate_dummy_data.py

# 2. Train the model
python notebooks/model_training.py
# OR open in Jupyter:
jupyter notebook notebooks/model_training.ipynb
```

### Hyperparameter Tuning

The model uses GridSearchCV to optimize:
- **C parameter**: [0.1, 1.0, 10.0, 100.0]
- **Kernel**: ['linear', 'rbf']

Best parameters found: `C=0.1, kernel='linear'`

## 🧪 Features Used

| Feature           | Description                        |
| ----------------- | ---------------------------------- |
| k-mer frequencies | All 4^6 = 4096 hexamer frequencies |
| GC content        | Proportion of G+C nucleotides      |

### Promoter Motifs Detected

The model learns to recognize common promoter elements:
- TATA box (TATAAA)
- CAAT box (CAAT)
- GC box (GGGCGG)
- Pribnow box (TATAAT)

## 📋 API Reference

### `predict.py`

```bash
python predict.py [OPTIONS] SEQUENCE

Options:
  SEQUENCE          DNA sequence to classify
  --file, -f FILE   Path to FASTA file
  --stdin           Read sequence from stdin
  --model, -m PATH  Custom model path
```

### `features.py`

```python
from features import get_kmers, calculate_gc_content, sequences_to_dataframe

# Get k-mer frequencies
kmers = get_kmers("ATGATGATG", k=6)

# Calculate GC content
gc = calculate_gc_content("ATGATGATGCGCG")

# Convert sequences to feature DataFrame
df = sequences_to_dataframe(sequences, labels, k=6)
```

## 📄 License

This project is licensed under the MIT License.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a Pull Request

# Quantum Machine Learning for Crop Disease Classification

Educational proof-of-concept: a 4-qubit Variational Quantum Classifier (Qiskit,
local CPU simulator) for crop disease classification. An optional script compares
it with Logistic Regression. No GPU, cloud, or API key needed.

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Use Python 3.9 to 3.12.

## Data
Put images in `dataset/healthy/` and `dataset/diseased/` (20-50 per class).
For a quick test with fake images: `python make_sample_dataset.py`

## Run
```bash
python main.py
```
Trains and evaluates only the VQC, printing its accuracy and confusion matrix.

To run the optional Logistic Regression comparison and save
`results/accuracy_comparison.png`, run:
```bash
python comparison.py
```

## Files
- features.py: image -> [mean R, mean G, mean B, colour variance]
- classical_model.py: Logistic Regression
- quantum_model.py: RY feature map + RY/CNOT ansatz + VQC
- main.py: train and evaluate the VQC only
- comparison.py: optional Logistic Regression vs. VQC comparison and plot

## Tuning
If VQC accuracy is low, raise `maxiter` (e.g. 100) in `quantum_model.py`
or `REPS` (e.g. 3), or use more images.

"""Train and evaluate the quantum VQC."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from features import load_dataset
from quantum_model import train_quantum

SEED = 42

# 1. Load images and extract 4 features per image
X, y = load_dataset("dataset")
print("=== Dataset ===")
print(f"Images: {len(y)} ({np.sum(y == 0)} healthy, {np.sum(y == 1)} diseased)")
print(f"Features per image: {X.shape[1]}")
print(f"Train/test split: 70% / 30% (seed={SEED})")

# 2. Train/test split (stratified keeps class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)
print(
    f"Training samples: {len(y_train)} "
    f"({np.sum(y_train == 0)} healthy, {np.sum(y_train == 1)} diseased)"
)
print(
    f"Test samples: {len(y_test)} "
    f"({np.sum(y_test == 0)} healthy, {np.sum(y_test == 1)} diseased)"
)

# 3. Normalize features to [0, 1] (fit on training data only)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = np.clip(scaler.transform(X_test), 0, 1)

# 4. Quantum VQC (simulated on CPU)
print("\n=== Training quantum model ===")
print("Model: 4-qubit VQC | Optimizer: COBYLA | Simulator: local CPU")
print("Training from scratch with seed 42...")
vqc = train_quantum(X_train, y_train, seed=SEED)
pred_q = vqc.predict(X_test)

# 5. Report results
acc_q = accuracy_score(y_test, pred_q)

print("\n=== Quantum (VQC, 4 qubits) ===")
print(f"Test accuracy: {acc_q:.2%}")
print("\nPer-class metrics:")
print(
    classification_report(
        y_test,
        pred_q,
        labels=[0, 1],
        target_names=["healthy", "diseased"],
        zero_division=0,
    )
)
print("Confusion matrix (rows = true, cols = predicted; order: healthy, diseased):")
print(confusion_matrix(y_test, pred_q, labels=[0, 1]))

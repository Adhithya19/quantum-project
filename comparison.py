"""Optionally compare Logistic Regression and the quantum VQC."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from classical_model import train_classical
from features import load_dataset
from quantum_model import train_quantum

SEED = 42

X, y = load_dataset("dataset")
print(f"Loaded {len(y)} images ({np.sum(y == 0)} healthy, {np.sum(y == 1)} diseased)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = np.clip(scaler.transform(X_test), 0, 1)

clf = train_classical(X_train, y_train)
pred_c = clf.predict(X_test)

print("Training VQC on local simulator... (may take a minute or two)")
vqc = train_quantum(X_train, y_train, seed=SEED)
pred_q = vqc.predict(X_test)

acc_c = accuracy_score(y_test, pred_c)
acc_q = accuracy_score(y_test, pred_q)

print("\n=== Classical (Logistic Regression) ===")
print(f"Accuracy: {acc_c:.2%}")
print("Confusion matrix (rows = true, cols = predicted; order: healthy, diseased):")
print(confusion_matrix(y_test, pred_c, labels=[0, 1]))

print("\n=== Quantum (VQC, 4 qubits) ===")
print(f"Accuracy: {acc_q:.2%}")
print("Confusion matrix (rows = true, cols = predicted; order: healthy, diseased):")
print(confusion_matrix(y_test, pred_q, labels=[0, 1]))

os.makedirs("results", exist_ok=True)
plt.figure(figsize=(5, 4))
bars = plt.bar(
    ["Logistic Regression", "Quantum VQC"],
    [acc_c, acc_q],
    color=["steelblue", "darkorange"],
)
for bar, accuracy in zip(bars, [acc_c, acc_q]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        accuracy + 0.02,
        f"{accuracy:.2%}",
        ha="center",
    )
plt.ylim(0, 1.1)
plt.ylabel("Test accuracy")
plt.title("Classical vs Quantum Classifier")
plt.tight_layout()
plt.savefig("results/accuracy_comparison.png", dpi=150)
print("\nGraph saved to results/accuracy_comparison.png")

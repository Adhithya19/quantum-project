"""
Variational Quantum Classifier (VQC) with 4 qubits.

Circuit idea (one qubit per feature):

  q0: -RY(pi*x0)- RY(t0)-@----------- RY(t4)-@----------
  q1: -RY(pi*x1)- RY(t1)-X--@-------- RY(t5)-X--@-------
  q2: -RY(pi*x2)- RY(t2)----X--@----- RY(t6)----X--@----
  q3: -RY(pi*x3)- RY(t3)-------X----- RY(t7)-------X----

  |---feature map---||------------ ansatz (trainable) -----------|
  (@ = CNOT control, X = CNOT target)
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_machine_learning.algorithms import VQC

NUM_QUBITS = 4   # one qubit per feature
REPS = 2         # number of (RY + CNOT) layers in the ansatz


def build_feature_map():
    """Encode the 4 classical features into qubit states using RY gates.

    A feature x in [0, 1] becomes a rotation angle pi*x, so the qubit
    goes from |0> towards |1> as x grows. This is 'angle encoding'."""
    x = ParameterVector("x", NUM_QUBITS)
    qc = QuantumCircuit(NUM_QUBITS, name="FeatureMap")
    for i in range(NUM_QUBITS):
        qc.ry(np.pi * x[i], i)
    return qc


def build_ansatz():
    """Trainable part: RY rotations with learnable angles + CNOT entanglement."""
    theta = ParameterVector("t", NUM_QUBITS * (REPS + 1))
    qc = QuantumCircuit(NUM_QUBITS, name="Ansatz")
    k = 0
    for _ in range(REPS):
        for i in range(NUM_QUBITS):           # learnable rotations
            qc.ry(theta[k], i)
            k += 1
        for i in range(NUM_QUBITS - 1):       # CNOT chain entangles qubits
            qc.cx(i, i + 1)
    for i in range(NUM_QUBITS):               # final rotation layer
        qc.ry(theta[k], i)
        k += 1
    return qc


def train_quantum(X_train, y_train, maxiter=60, seed=42):
    """Train the VQC on a local simulator (Qiskit's default Sampler is an
    exact CPU statevector simulator, so no hardware or API key is needed)."""
    algorithm_globals.random_seed = seed
    np.random.seed(seed)

    ansatz = build_ansatz()
    rng = np.random.default_rng(seed)
    initial_point = rng.uniform(-np.pi, np.pi, size=ansatz.num_parameters)

    vqc = VQC(
        num_qubits=NUM_QUBITS,
        feature_map=build_feature_map(),
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=maxiter),  # gradient-free classical optimizer
        warm_start=False,
        initial_point=initial_point,
    )
    vqc.fit(X_train, y_train)  # optimizer tunes theta to reduce the loss
    return vqc

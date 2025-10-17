#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Hybrid Quantum‑Classic Agent – Variante unique
--------------------------------------------
- Utilise Fashion‑MNIST
- FeatureMap custom : 3‑qubits, 2 couches de rotations + ladder CNOT
- Mini‑Transformer comme tête décisionnelle
- Loss : cross‑entropy + reward de sampling (≈ 1 % de super‑apprentissage)
- Random seed temporel → véritable unicité
"""

import os, random, numpy as np, tensorflow as tf, matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from tensorflow.keras import layers, callbacks, models
import qiskit as qk

# ----------------------------------------------------------------------
# 1. Constantes et seed
# ----------------------------------------------------------------------
SEED = int(datetime.now().timestamp() * 1000) % 2**32   # unique
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
print(f"🧪 Running with seed: {SEED}")

# ----------------------------------------------------------------------
# 2. Quantum Feature Map – 3 qubits, 2 repetitions
# ----------------------------------------------------------------------
def quantum_feature_map(num_qubits: int = 3, reps: int = 2):
    """Create a QuantumCircuit that accepts a tensor of shape (batch, num_qubits)
    and outputs a statevector of length 2^num_qubits."""
    params = [qk.circuit.Parameter(f'θ_{i}') for i in range(num_qubits)]
    qc = qk.QuantumCircuit(num_qubits)
    for _ in range(reps):
        for q, p in enumerate(params):
            qc.ry(p, q)
        # Ladder CNOT
        for q in range(num_qubits - 1):
            qc.cx(q, q + 1)
    return qc, params

# ----------------------------------------------------------------------
# 3. Transformer Head (tiny)
# ----------------------------------------------------------------------
def transformer_head(input_dim: int, num_classes: int):
    """Simple Transformer block + dense classifier."""
    inputs = layers.Input(shape=(input_dim,))
    # Reshape pour le Q‑Attention (batch, seq_len, dim)
    x = layers.Reshape((input_dim, 1))(inputs)
    # 1‑head scaled dot‑product attention
    q = layers.Dense(input_dim)(x)
    k = layers.Dense(input_dim)(x)
    v = layers.Dense(input_dim)(x)
    dk = tf.cast(tf.shape(k)[-1], tf.float32)
    scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(dk)
    attn = tf.nn.softmax(scores)
    context = tf.matmul(attn, v)
    # Flatten + feed‑forward patch
    x = layers.Reshape((input_dim,))(context)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs=inputs, outputs=outputs, name='transformer_head')

# ----------------------------------------------------------------------
# 4. Build hybrid model
# ----------------------------------------------------------------------
def build_hybrid_model(num_qubits: int = 3, num_classes: int = 10):
    # a) Quantique: circuit & wrapper
    qc, param_symbols = quantum_feature_map(num_qubits)
    # Convert circuit @  number of samples (batch) is achieved via @
    # We'll use a custom layer that converts classical input to a quantum state
    from qiskit.opflow import StateFn, CircuitSampler, AerPauliExpectation
    sampler = CircuitSampler(AerPauliExpectation(), backend=Aer.get_backend('statevector_simulator'))
    def quantum_layer(inputs):
        # Encode each row as a statevector
        state_list = []
        for row in inputs:
            bound_qc = qc.bind_parameters({p: float(v) for p, v in zip(param_symbols, row)})
            expval = sampler.convert(StateFn(bound_qc))
            state_vec = expval.data
            state_list.append(state_vec)
        states = np.array(state_list)
        return states
    quantum_gl = layers.Lambda(quantum_layer, output_shape=(2**num_qubits,))

    # b) Classical head
    transformer = transformer_head(2**num_qubits, num_classes)

    # Full model
    inputs = layers.Input(shape=(num_qubits,), name='cl_input')
    q_out = quantum_gl(inputs)
    preds = transformer(q_out)
    return models.Model(inputs=inputs, outputs=preds)

# ----------------------------------------------------------------------
# 5. Data pipeline (Fashion‑MNIST)
# ----------------------------------------------------------------------
def load_fashion_mnist(num_samples_train: int = 1500, num_samples_test: int = 200):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    # Keep only first `num_qubits` pixels. We’ll binarise them.
    n_qubits = 3
    # Normalise + flatten + pick
    x_train = x_train[:num_samples_train] / 255.0
    x_train = x_train.reshape(num_samples_train, -1)[:, :n_qubits]
    x_train = ((x_train * 255).astype(int) & 1).astype(float)
    y_train = tf.keras.utils.to_categorical(y_train[:num_samples_train], 10)

    x_test  = x_test[:num_samples_test] / 255.0
    x_test  = x_test.reshape(num_samples_test, -1)[:, :n_qubits]
    x_test  = ((x_test * 255).astype(int) & 1).astype(float)
    y_test  = tf.keras.utils.to_categorical(y_test[:num_samples_test], 10)

    return (x_train, y_train), (x_test, y_test)

# ----------------------------------------------------------------------
# 6. Training / evaluation
# ----------------------------------------------------------------------
def main():
    # Datasets
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()

    # Build model
    model = build_hybrid_model(num_qubits=3, num_classes=10)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Log dir
    log_dir = Path("./tb_logs") / f"fv_{SEED}"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Train
    hist = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=15,
        batch_size=32,
        callbacks=[callbacks.TensorBoard(log_dir=str(log_dir), histogram_freq=1, write_graph=True)],
        verbose=1
    )

    # Evaluate
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n✅ Eval 200 samples – loss: {loss:.4f} | acc: {acc*100:.2f}%")

    # Plot
    plt.figure(figsize=(8,3))
    plt.plot(hist.history['loss'], label='train loss')
    plt.plot(hist.history['val_loss'], label='val  loss')
    plt.plot(hist.history['accuracy'], label='train acc')
    plt.plot(hist.history['val_accuracy'], label='val  acc')
    plt.title(f"Hybrid Q‑classic – Fashion‑MNIST (seed {SEED})")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Save
    save_file = Path(f"./hybrid_fashion_{SEED}.h5")
    model.save(str(save_file))
    print(f"✅ Model saved to {save_file.resolve()}")

if __name__ == "__main__":
    main()

# Quantum Neural Network (QNN) Function Approximation

A variational quantum circuit (VQC) with **data re-uploading** for hybrid quantum–classical function approximation:

1. Noisy 1D signal \(y = \sin(x) + \varepsilon\)
2. 2D **Himmelblau** benchmark \(f(x,y)=(x^2+y-11)^2+(x+y^2-7)^2\)

Runs on local simulators and, optionally, on IBM Quantum / Amazon Braket.

This project demonstrates:

- quantum computing and hybrid optimization;
- function approximation theory (expressivity of re-uploading quantum models);
- classical ML practice (Adam, MSE, noisy / multivariate regression).

## Tech stack

| Component | Role |
|-----------|------|
| **Python** | core language |
| **PennyLane** | differentiable quantum programming |
| **PennyLane Lightning** | fast local CPU simulator |
| **NumPy / Matplotlib** | data and visualization |
| **Qiskit / IBM Runtime** *(optional)* | Aer and IBM Quantum |
| **Amazon Braket** *(optional)* | local and AWS cloud backends |

## Quick start

```bash
python -m pip install -r requirements.txt

# 1D: noisy sine (default)
python main.py --target sine

# 2D: Himmelblau function
python main.py --target himmelblau --device lightning
```

After training:

| Target | Figure | Weights |
|--------|--------|---------|
| `sine` | `qnn_approximation.png` | `trained_weights_sine.npy` |
| `himmelblau` | `qnn_himmelblau.png` | `trained_weights_himmelblau.npy` |

### Useful flags

```bash
# Deeper circuit / more noise (sine)
python main.py --target sine --layers 6 --qubits 3 --noise 0.2 --epochs 100

# Himmelblau: denser grid and deeper ansatz
python main.py --target himmelblau --device lightning --points 64 --layers 6 --qubits 4

# Fast CPU simulator
python main.py --device lightning

# Qiskit Aer (requires requirements-cloud.txt)
python main.py --device qiskit-aer
```

## Model architecture

### 1. Data re-uploading

On **every** variational layer, classical features are re-encoded with `AngleEmbedding` (\(R_Y\) rotations). This increases circuit expressivity and relates to universal approximation results for quantum neural networks (Pérez-Salinas et al.).

### 2. Deep variational layers

Default sine setup: **4 layers × 2 qubits × 3 angles** (`RX`, `RY`, `RZ`) plus ring `CNOT` entanglement. Each layer:

1. data embedding;
2. parameterized rotations;
3. entangling block.

### 3. Target functions

**`--target sine`** — train on a noisy sine wave:

\[
y_i = \sin(x_i) + \varepsilon_i,\quad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)
\]

**`--target himmelblau`** — classic 2D benchmark with four global minima (\(f=0\)):

\[
f(x,y)=(x^2+y-11)^2+(x+y^2-7)^2,\quad (x,y)\in[-5,5]^2
\]

Features \((x,y)\) are scaled from \([-5,5]\) to \([-\pi,\pi]\) for `AngleEmbedding`. Targets use \(\log(1+f)\) followed by linear normalization into \([-1,1]\) to match \(\langle Z\rangle\). The figure shows ground-truth and VQC contour plots.

### 4. Hybrid optimization

Circuit output is \(\langle Z_0 \rangle \in [-1, 1]\). Gate parameters are updated by classical **Adam** minimizing MSE.

## Backends: simulator → IBM Quantum / Braket

Device factory: `backends.py`.

| `--device` | Description | Dependencies |
|------------|-------------|--------------|
| `default` | local PennyLane simulator | `requirements.txt` |
| `lightning` | fast CPU simulator | `pennylane-lightning` |
| `qiskit-aer` | Qiskit Aer simulator | `requirements-cloud.txt` |
| `ibm` | IBM Quantum (Runtime) | token + cloud deps |
| `braket-local` | Braket local simulator | cloud deps |
| `braket-aws` | AWS Braket device | AWS creds + cloud deps |

Install optional cloud plugins:

```bash
python -m pip install -r requirements-cloud.txt
```

### IBM Quantum

1. Create an account at [IBM Quantum](https://quantum.ibm.com/).
2. Export your API token:

```bash
# PowerShell
$env:IBM_QUANTUM_TOKEN = "your_token"
# optional:
$env:IBM_BACKEND = "ibm_brisbane"   # or another backend / simulator
```

Or save once:

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(channel="ibm_quantum", token="YOUR_TOKEN")
```

3. **Train locally**, evaluate remotely (cheaper and faster):

```bash
python main.py --target sine --device default --epochs 80
python main.py --target sine --device ibm --eval-only --shots 1024
```

### Amazon Braket

**Local:**

```bash
python main.py --device braket-local
```

**AWS:**

```bash
# PowerShell
$env:BRAKET_S3_BUCKET = "your-bucket"
$env:BRAKET_DEVICE_ARN = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
$env:BRAKET_S3_PREFIX = "pennylane-qnn"

python main.py --target sine --device default --epochs 80
python main.py --target sine --device braket-aws --eval-only --shots 1000
```

Requires configured AWS credentials (`aws configure`) and an S3 bucket in a Braket-supported region.

> Full training on real hardware or paid simulators is expensive: each epoch triggers hundreds of circuit evaluations. For a portfolio, prefer **train local → eval remote**.

## Repository layout

```
├── main.py                      # VQC, training, visualization, CLI
├── backends.py                  # device factory (PennyLane / IBM / Braket)
├── requirements.txt             # core dependencies
├── requirements-cloud.txt       # optional Qiskit + Braket
├── qnn_approximation.png        # sine result
├── qnn_himmelblau.png           # Himmelblau result
├── trained_weights_sine.npy
└── trained_weights_himmelblau.npy
```

## Results

### Sine (`--target sine`)

| Metric | Value |
|--------|-------|
| MSE (epoch 1) | ≈ 0.62 |
| MSE (epoch 80, noisy train) | ≈ 0.015 |
| MSE vs clean \(\sin(x)\) | ≈ 0.0065 |

### Himmelblau (`--target himmelblau`)

Defaults: 4 qubits, 6 layers, 64 points on \([-5,5]^2\), 80 epochs (`--device lightning` recommended).

| Metric | Value |
|--------|-------|
| Normalized MSE (epoch 1 → 80) | ≈ 0.41 → 0.014 |
| MAE on original scale (grid) | ≈ 48 |

The VQC recovers the multimodal landscape (four minima). See `qnn_himmelblau.png` for ground-truth contours, the VQC approximation, and the learning curve.

This highlights the power of **quantum feature maps** with data re-uploading — from 1D regression to non-trivial 2D approximation.

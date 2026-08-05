"""
Variational Quantum Circuit (VQC) with data re-uploading
for approximating a noisy sine wave and the Himmelblau function.
"""

from __future__ import annotations

import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib.pyplot as plt
import pennylane as qml
from pennylane import numpy as np

from backends import create_device


# ---------------------------------------------------------------------------
# Target functions
# ---------------------------------------------------------------------------
def himmelblau(x, y):
    """f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2"""
    return (x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2


def features_for_qubits(x, n_qubits: int):
    """Tile a scalar / feature vector to length n_qubits for AngleEmbedding."""
    vals = np.atleast_1d(x)
    return [vals[i % len(vals)] for i in range(n_qubits)]


def normalize_targets(y):
    """Linearly map values into [-1, 1] to match the Pauli-Z expectation range."""
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    scale = (y_max - y_min) if (y_max - y_min) > 1e-12 else 1.0
    y_norm = 2.0 * (y - y_min) / scale - 1.0
    return np.array(y_norm, requires_grad=False), y_min, y_max


def denormalize(y_norm, y_min: float, y_max: float, log_target: bool = False):
    y = (np.array(y_norm) + 1.0) * 0.5 * (y_max - y_min) + y_min
    if log_target:
        y = np.expm1(y)
    return y


# ---------------------------------------------------------------------------
# VQC architecture: data re-uploading + deep variational layers
# ---------------------------------------------------------------------------
def make_qnode(dev, n_qubits: int):
    """Build a QNode that re-uploads classical features on every layer."""

    @qml.qnode(dev, interface="autograd")
    def quantum_neural_network(weights, x):
        # weights: (n_layers, n_qubits, 3) — RX, RY, RZ per qubit
        # x: scalar (sine) or feature vector (Himmelblau)
        n_layers = weights.shape[0]

        for layer in range(n_layers):
            qml.AngleEmbedding(
                features_for_qubits(x, n_qubits),
                wires=range(n_qubits),
                rotation="Y",
            )

            for q in range(n_qubits):
                qml.RX(weights[layer, q, 0], wires=q)
                qml.RY(weights[layer, q, 1], wires=q)
                qml.RZ(weights[layer, q, 2], wires=q)

            for q in range(n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            if n_qubits > 1:
                qml.CNOT(wires=[n_qubits - 1, 0])

        return qml.expval(qml.PauliZ(0))

    return quantum_neural_network


def cost_function(weights, X, Y, qnn):
    predictions = qml.math.stack([qnn(weights, x) for x in X])
    return np.mean((predictions - Y) ** 2)


def make_noisy_sine(n_points: int, noise_std: float, seed: int = 42):
    """1D noisy sine on [-pi, pi]."""
    np.random.seed(seed)
    X = np.linspace(-np.pi, np.pi, n_points, requires_grad=False)
    Y_clean = np.sin(X)
    noise = np.random.normal(0.0, noise_std, size=n_points)
    Y_noisy = np.array(Y_clean + noise, requires_grad=False)
    return {
        "name": "sine",
        "X_train": X,
        "Y_train": Y_noisy,
        "Y_clean_train": Y_clean,
        "y_min": -1.0,
        "y_max": 1.0,
        "normalized": False,
    }


def scale_domain_to_angles(coords, domain):
    """Map coordinates from the physical domain into [-pi, pi] for AngleEmbedding."""
    lo, hi = domain
    span = hi - lo if hi != lo else 1.0
    return np.array((coords - lo) / span * (2 * np.pi) - np.pi, requires_grad=False)


def make_himmelblau(n_points: int, noise_std: float, seed: int = 42, domain=(-5.0, 5.0)):
    """
    2D Himmelblau function on a domain x domain square.
    Coordinates are scaled to [-pi, pi] for embedding;
    targets use log1p + linear normalization into [-1, 1] for <Z>.
    """
    np.random.seed(seed)
    lo, hi = domain

    side = int(np.ceil(np.sqrt(n_points)))
    xs = np.linspace(lo, hi, side)
    ys = np.linspace(lo, hi, side)
    xx, yy = np.meshgrid(xs, ys)
    coords = np.stack([xx.ravel(), yy.ravel()], axis=1)
    if len(coords) > n_points:
        idx = np.random.choice(len(coords), size=n_points, replace=False)
        coords = coords[idx]

    X_raw = np.array(coords, requires_grad=False)
    X = scale_domain_to_angles(X_raw, domain)
    Y_clean = himmelblau(X_raw[:, 0], X_raw[:, 1])
    noise = np.random.normal(0.0, noise_std * 20.0, size=len(Y_clean))
    Y_noisy = np.maximum(Y_clean + noise, 0.0)

    # log1p compresses the large dynamic range before mapping to [-1, 1]
    Y_log = np.log1p(Y_noisy)
    Y_norm, y_min, y_max = normalize_targets(Y_log)

    return {
        "name": "himmelblau",
        "X_train": X,
        "X_train_raw": X_raw,
        "Y_train": Y_norm,
        "Y_clean_raw": np.array(Y_clean, requires_grad=False),
        "y_min": y_min,
        "y_max": y_max,
        "normalized": True,
        "log_target": True,
        "domain": domain,
    }


def train(weights, qnn, X_train, Y_train, epochs: int, stepsize: float):
    opt = qml.AdamOptimizer(stepsize=stepsize)
    history = []

    print("Starting VQC training (data re-uploading)...")
    for epoch in range(epochs):
        weights, cost = opt.step_and_cost(
            lambda w: cost_function(w, X_train, Y_train, qnn),
            weights,
        )
        history.append(float(cost))
        if (epoch + 1) % max(1, epochs // 8) == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:>3}/{epochs} | MSE: {cost:.5f}")

    return weights, history


def evaluate(qnn, weights, X):
    return np.array([float(qnn(weights, x)) for x in X])


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_sine_results(
    X_train,
    Y_train,
    X_test,
    Y_clean_test,
    predictions,
    history,
    out_path: str,
    title_suffix: str = "",
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    ax0 = axes[0]
    ax0.plot(X_test, Y_clean_test, label="Clean sin(x)", color="#6b7280", linestyle="--")
    ax0.scatter(X_train, Y_train, color="#dc2626", label="Noisy samples", alpha=0.65, s=28, zorder=3)
    ax0.plot(X_test, predictions, label="VQC approximation", color="#7c3aed", linewidth=2.2)
    ax0.set_title(f"Noisy sine approximation{title_suffix}")
    ax0.set_xlabel("x")
    ax0.set_ylabel("y")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(True, alpha=0.35)

    ax1 = axes[1]
    ax1.plot(range(1, len(history) + 1), history, color="#7c3aed", linewidth=2)
    ax1.set_title("Learning curve (MSE)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE", labelpad=8)
    ax1.grid(True, alpha=0.35)
    ax1.set_yscale("log")

    fig.savefig(out_path, dpi=160)
    print(f"Figure saved: {out_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def plot_himmelblau_results(
    data,
    qnn,
    weights,
    history,
    out_path: str,
    title_suffix: str = "",
    grid_res: int = 40,
):
    lo, hi = data["domain"]
    xs = np.linspace(lo, hi, grid_res)
    ys = np.linspace(lo, hi, grid_res)
    xx, yy = np.meshgrid(xs, ys)

    Z_true = himmelblau(xx, yy)

    coords_raw = np.stack([xx.ravel(), yy.ravel()], axis=1)
    coords = scale_domain_to_angles(coords_raw, data["domain"])
    pred_norm = evaluate(qnn, weights, coords)
    Z_pred = denormalize(
        pred_norm,
        data["y_min"],
        data["y_max"],
        log_target=data.get("log_target", False),
    ).reshape(xx.shape)
    Z_pred = np.maximum(Z_pred, 0.0)

    vmin = float(min(np.min(Z_true), np.min(Z_pred)))
    vmax = float(max(np.max(Z_true), np.max(Z_pred)))
    train_xy = data.get("X_train_raw", data["X_train"])

    # Horizontal shared colorbar under the contour panels — no vertical label collisions
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    ax0, ax1, ax2 = axes

    c0 = ax0.contourf(xx, yy, Z_true, levels=25, cmap="viridis", vmin=vmin, vmax=vmax)
    ax0.scatter(
        train_xy[:, 0],
        train_xy[:, 1],
        c="white",
        s=12,
        alpha=0.7,
        edgecolors="black",
        linewidths=0.3,
        label="Train",
    )
    ax0.set_title("Himmelblau: ground truth")
    ax0.set_xlabel("x")
    ax0.set_ylabel("y")
    ax0.set_aspect("equal")

    c1 = ax1.contourf(xx, yy, Z_pred, levels=25, cmap="viridis", vmin=vmin, vmax=vmax)
    ax1.set_title(f"Himmelblau: VQC{title_suffix}")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_aspect("equal")

    if len(history) > 1:
        ax2.plot(range(1, len(history) + 1), history, color="#7c3aed", linewidth=2)
        ax2.set_title("Learning curve (normalized MSE)")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MSE")
        ax2.set_yscale("log")
        ax2.grid(True, alpha=0.35)
    else:
        residual = np.abs(Z_pred - Z_true)
        c2 = ax2.contourf(xx, yy, residual, levels=25, cmap="magma")
        ax2.set_title(r"|VQC $-$ ground truth|")
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
        ax2.set_aspect("equal")
        cb2 = fig.colorbar(c2, ax=ax2, orientation="horizontal", fraction=0.06, pad=0.18)
        cb2.set_label("Absolute error")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.22, wspace=0.32)
    # Shared color scale for the two contour maps
    cbar_ax = fig.add_axes([0.06, 0.08, 0.55, 0.035])
    cb = fig.colorbar(c1, cax=cbar_ax, orientation="horizontal")
    cb.set_label(r"$f(x, y)$")

    fig.suptitle(
        r"Approximation of $f(x,y)=(x^2+y-11)^2+(x+y^2-7)^2$" + title_suffix,
        fontsize=11,
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"Figure saved: {out_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)

    mse_raw = float(np.mean((Z_pred - Z_true) ** 2))
    mae_raw = float(np.mean(np.abs(Z_pred - Z_true)))
    return mse_raw, mae_raw


def parse_args():
    p = argparse.ArgumentParser(
        description="VQC with data re-uploading for sine or Himmelblau approximation"
    )
    p.add_argument(
        "--target",
        choices=("sine", "himmelblau"),
        default="sine",
        help="Target function: sine (1D) or himmelblau (2D)",
    )
    p.add_argument(
        "--device",
        default="default",
        help="Backend: default | lightning | qiskit-aer | ibm | braket-local | braket-aws",
    )
    p.add_argument("--qubits", type=int, default=None, help="Number of qubits")
    p.add_argument("--layers", type=int, default=None, help="Number of variational layers (re-upload)")
    p.add_argument("--epochs", type=int, default=None, help="Training epochs")
    p.add_argument("--lr", type=float, default=None, help="Adam learning rate")
    p.add_argument("--points", type=int, default=None, help="Number of training points")
    p.add_argument("--noise", type=float, default=None, help="Target noise level")
    p.add_argument("--shots", type=int, default=None, help="Shots for sampling-based devices")
    p.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; evaluate a saved model on the selected backend (useful for IBM/Braket)",
    )
    p.add_argument(
        "--weights",
        default=None,
        help="Path to weights (save / load with --eval-only)",
    )
    p.add_argument("--output", default=None, help="Output PNG path")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def apply_target_defaults(args):
    """Sensible default hyperparameters for each task."""
    if args.target == "sine":
        defaults = dict(
            qubits=2,
            layers=4,
            epochs=80,
            lr=0.08,
            points=40,
            noise=0.15,
            weights="trained_weights_sine.npy",
            output="qnn_approximation.png",
        )
    else:
        defaults = dict(
            qubits=4,
            layers=6,
            epochs=80,
            lr=0.05,
            points=64,  # 8x8 grid
            noise=0.1,
            weights="trained_weights_himmelblau.npy",
            output="qnn_himmelblau.png",
        )

    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main():
    args = apply_target_defaults(parse_args())
    np.random.seed(args.seed)

    print(
        f"Target: {args.target} | device: {args.device} | "
        f"qubits: {args.qubits} | layers: {args.layers}"
    )
    if args.target == "himmelblau" and args.qubits < 2:
        raise SystemExit("Himmelblau requires at least 2 qubits (features x, y).")

    dev = create_device(args.device, wires=args.qubits, shots=args.shots)
    qnn = make_qnode(dev, args.qubits)

    if args.target == "sine":
        data = make_noisy_sine(args.points, args.noise, seed=args.seed)
    else:
        data = make_himmelblau(args.points, args.noise, seed=args.seed)

    X_train, Y_train = data["X_train"], data["Y_train"]
    weight_shape = (args.layers, args.qubits, 3)

    if args.eval_only:
        try:
            loaded = np.load(args.weights)
        except FileNotFoundError as exc:
            raise SystemExit(
                f"Weights file '{args.weights}' not found. Train first without --eval-only."
            ) from exc
        weights = np.array(loaded, requires_grad=False)
        if weights.shape != weight_shape:
            raise SystemExit(
                f"Weight shape {weights.shape} != expected {weight_shape}. "
                "Check --layers / --qubits / --target."
            )
        print(f"Loaded weights from {args.weights}")
        history_path = args.weights.replace(".npy", "_history.npy")
        try:
            history = list(np.load(history_path))
            print(f"Loaded training history from {history_path}")
        except FileNotFoundError:
            history = []
    else:
        weights = np.random.uniform(0, 2 * np.pi, size=weight_shape, requires_grad=True)
        if args.device.lower() in {"ibm", "ibm-quantum", "braket-aws"}:
            print(
                "Warning: full training on cloud hardware is expensive and slow.\n"
                f"Recommended: python main.py --target {args.target} --device default && "
                f"python main.py --target {args.target} --device {args.device} --eval-only --shots 1024"
            )
        weights, history = train(weights, qnn, X_train, Y_train, args.epochs, args.lr)
        np.save(args.weights, np.array(weights))
        history_path = args.weights.replace(".npy", "_history.npy")
        np.save(history_path, np.array(history))
        print(f"Weights saved: {args.weights}")
        print(f"History saved: {history_path}")

    suffix = f" [{args.device}]"

    if args.target == "sine":
        X_test = np.linspace(-np.pi, np.pi, 100, requires_grad=False)
        Y_clean_test = np.sin(X_test)
        predictions = evaluate(qnn, weights, X_test)
        mse_clean = float(np.mean((predictions - Y_clean_test) ** 2))
        print(f"MSE vs clean sin(x): {mse_clean:.5f}")
        plot_sine_results(
            X_train,
            Y_train,
            X_test,
            Y_clean_test,
            predictions,
            history if history else [mse_clean],
            args.output,
            title_suffix=suffix,
        )
    else:
        # Reload training history for nicer plots when using --eval-only after a local run
        mse_raw, mae_raw = plot_himmelblau_results(
            data,
            qnn,
            weights,
            history if history else [0.0],
            args.output,
            title_suffix=suffix,
        )
        pred_train = evaluate(qnn, weights, X_train)
        mse_norm = float(np.mean((pred_train - Y_train) ** 2))
        print(f"MSE (normalized, train): {mse_norm:.5f}")
        print(f"MSE (original scale, grid): {mse_raw:.2f}")
        print(f"MAE (original scale, grid): {mae_raw:.2f}")


if __name__ == "__main__":
    main()

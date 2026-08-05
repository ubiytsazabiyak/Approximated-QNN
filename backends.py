"""PennyLane device factory: local simulators, Qiskit, IBM Quantum, and Braket."""

from __future__ import annotations

import os
from typing import Any


def create_device(name: str, wires: int, shots: int | None = None) -> Any:
    """
    Create a qml.device from a backend name.

    name:
      - default / default.qubit  — local PennyLane simulator
      - lightning                — fast CPU simulator (pennylane-lightning)
      - qiskit-aer              — Qiskit Aer simulator
      - ibm                     — remote IBM Quantum backend (token required)
      - braket-local            — Amazon Braket local simulator
      - braket-aws              — AWS Braket device (AWS credentials required)
    """
    import pennylane as qml

    key = name.lower().replace("_", "-")
    kwargs: dict[str, Any] = {"wires": wires}
    if shots is not None:
        kwargs["shots"] = shots

    if key in {"default", "default.qubit", "simulator"}:
        return qml.device("default.qubit", **kwargs)

    if key in {"lightning", "lightning.qubit"}:
        return qml.device("lightning.qubit", **kwargs)

    if key in {"qiskit-aer", "qiskit.aer", "aer"}:
        return _qiskit_aer(wires, shots)

    if key in {"ibm", "ibm-quantum", "qiskit.remote"}:
        return _ibm_remote(wires, shots)

    if key in {"braket-local", "braket.local.qubit"}:
        return _braket_local(wires, shots)

    if key in {"braket-aws", "braket.aws.qubit"}:
        return _braket_aws(wires, shots)

    raise ValueError(
        f"Unknown backend '{name}'. "
        "Allowed: default, lightning, qiskit-aer, ibm, braket-local, braket-aws"
    )


def _qiskit_aer(wires: int, shots: int | None):
    import pennylane as qml

    try:
        kwargs = {"wires": wires}
        if shots is not None:
            kwargs["shots"] = shots
        return qml.device("qiskit.aer", **kwargs)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "For qiskit-aer install: pip install pennylane-qiskit qiskit-aer"
        ) from exc


def _ibm_remote(wires: int, shots: int | None):
    """IBM Quantum via Qiskit Runtime. Token: IBM_QUANTUM_TOKEN or a saved account."""
    import pennylane as qml

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "For IBM Quantum install:\n"
            "  pip install pennylane-qiskit qiskit-ibm-runtime\n"
            "and set IBM_QUANTUM_TOKEN or run QiskitRuntimeService.save_account(...)"
        ) from exc

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    channel = os.environ.get("IBM_QUANTUM_CHANNEL", "ibm_quantum")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")

    if token:
        service_kwargs = {"channel": channel, "token": token}
        if instance:
            service_kwargs["instance"] = instance
        service = QiskitRuntimeService(**service_kwargs)
    else:
        service = QiskitRuntimeService()

    backend_name = os.environ.get("IBM_BACKEND")
    if backend_name:
        backend = service.backend(backend_name)
    else:
        # Prefer a free IBM simulator unless a hardware backend is requested
        try:
            backend = service.least_busy(
                operational=True,
                simulator=True,
                min_num_qubits=wires,
            )
        except Exception:
            backend = service.least_busy(
                operational=True,
                simulator=False,
                min_num_qubits=wires,
            )

    kwargs = {"wires": wires, "backend": backend}
    if shots is not None:
        kwargs["shots"] = shots
    else:
        kwargs["shots"] = 1024

    print(f"IBM Quantum backend: {backend.name}")
    return qml.device("qiskit.remote", **kwargs)


def _braket_local(wires: int, shots: int | None):
    import pennylane as qml

    try:
        kwargs = {"wires": wires}
        if shots is not None:
            kwargs["shots"] = shots
        return qml.device("braket.local.qubit", **kwargs)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "For Braket Local install:\n"
            "  pip install amazon-braket-pennylane-plugin amazon-braket-sdk"
        ) from exc


def _braket_aws(wires: int, shots: int | None):
    """AWS Braket. Requires AWS credentials and a device ARN."""
    import pennylane as qml

    device_arn = os.environ.get(
        "BRAKET_DEVICE_ARN",
        "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    )
    s3_bucket = os.environ.get("BRAKET_S3_BUCKET")
    s3_prefix = os.environ.get("BRAKET_S3_PREFIX", "pennylane-qnn")

    if not s3_bucket:
        raise RuntimeError(
            "For braket-aws set environment variables:\n"
            "  BRAKET_S3_BUCKET=<your-bucket>\n"
            "  BRAKET_DEVICE_ARN=<arn>  (optional, defaults to SV1)\n"
            "  BRAKET_S3_PREFIX=<prefix> (optional)\n"
            "and configure AWS credentials (aws configure)."
        )

    try:
        kwargs = {
            "wires": wires,
            "device_arn": device_arn,
            "s3_destination_folder": (s3_bucket, s3_prefix),
        }
        if shots is not None:
            kwargs["shots"] = shots
        else:
            kwargs["shots"] = 1000
        print(f"AWS Braket device: {device_arn}")
        return qml.device("braket.aws.qubit", **kwargs)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "For AWS Braket install:\n"
            "  pip install amazon-braket-pennylane-plugin amazon-braket-sdk"
        ) from exc

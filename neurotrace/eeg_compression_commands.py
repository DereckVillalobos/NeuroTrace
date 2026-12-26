"""Private offline CLI for EEG compression, reconstruction and benchmark replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np

from .eeg_codec import (
    MAX_STREAM_BYTES,
    MAX_WINDOWS,
    RATIOS,
    SHAPE,
    CodecError,
    NeuralCodec,
    decode,
    encode,
    inspect_stream,
    reference_parameter,
    validate_windows,
)
from .tusz_cohort import write_private_bytes
from .tusz_experiment import BenchmarkError, environment_versions
from .tusz_pipeline import cnn_reference_pipeline

COMPRESSION_COMMANDS = (
    "benchmark-tusz-compression",
    "compress-eeg",
    "decompress-eeg",
    "audit-tusz-compression",
)
_MANIFEST = "compression.tusz-manifest.json"
_REPORT = "compression.tusz-report.json"
_SCOPE = ("train", "dev")


def add_compression_commands(sub: Any) -> None:
    benchmark = sub.add_parser(
        COMPRESSION_COMMANDS[0], help="Compare real EEG bitstreams locally on train/dev"
    )
    benchmark.add_argument("--data", type=Path, required=True)
    benchmark.add_argument(
        "--cnn-run", type=Path, required=True, help="Verified v0.5 train/dev CNN run"
    )
    benchmark.add_argument(
        "--out", type=Path, required=True, help="New private output directory"
    )
    benchmark.add_argument(
        "--ratios", nargs="+", type=int, choices=RATIOS, default=list(RATIOS)
    )
    benchmark.add_argument("--ae-epochs", type=int, default=8)
    benchmark.add_argument("--teacher-epochs", type=int, default=6)
    benchmark.add_argument("--batch-size", type=int, default=32)
    benchmark.add_argument("--stream-windows", type=int, default=64)
    benchmark.add_argument("--threads", type=int, default=2)
    benchmark.add_argument("--max-window-mib", type=int, default=512)

    compress = sub.add_parser(
        COMPRESSION_COMMANDS[1], help="Compress local float32 [N, 2, 512] NPY EEG"
    )
    compress.add_argument("--input", type=Path, required=True)
    compress.add_argument("--out", type=Path, required=True)
    compress.add_argument(
        "--codec", choices=("zlib", "uniform", "haar", "autoencoder"), required=True
    )
    compress.add_argument("--target", type=int, choices=RATIOS)
    compress.add_argument("--model", type=Path)

    decompress = sub.add_parser(
        COMPRESSION_COMMANDS[2], help="Reconstruct a local stream into an NPY array"
    )
    decompress.add_argument("--input", type=Path, required=True)
    decompress.add_argument("--out", type=Path, required=True)
    decompress.add_argument("--model", type=Path)

    audit = sub.add_parser(
        COMPRESSION_COMMANDS[3],
        help="Verify a stream or the artifacts of a private comparison",
    )
    source = audit.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--run", type=Path)
    audit.add_argument("--model", type=Path)
    audit.add_argument("--data", type=Path)
    audit.add_argument("--cnn-run", type=Path)


def _limited(path: Path, cap: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CodecError("Expected a regular local file")
    with path.open("rb") as stream:
        value = stream.read(cap + 1)
    if len(value) > cap:
        raise CodecError("Input exceeds size limit")
    return value


def read_window_npy(path: Path) -> np.ndarray:
    """Read the shape and dtype before allocating or interpreting array data."""
    if path.is_symlink() or not path.is_file():
        raise CodecError("Expected regular NPY input")
    try:
        with path.open("rb") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                    stream, max_header_size=4096
                )
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(
                    stream, max_header_size=4096
                )
            else:
                raise CodecError("Unsupported NPY version")
            if (
                len(shape) != 3
                or tuple(shape[1:]) != SHAPE
                or not 1 <= shape[0] <= MAX_WINDOWS
                or dtype.kind != "f"
                or dtype.itemsize != 4
            ):
                raise CodecError("Invalid NPY EEG shape or dtype")
            expected = shape[0] * 4096
            payload = stream.read(expected + 1)
            if len(payload) != expected:
                raise CodecError("Invalid NPY EEG payload size")
    except (ValueError, EOFError) as exc:
        raise CodecError("Invalid window NPY input") from exc
    values = np.frombuffer(payload, dtype).reshape(shape, order="F" if fortran else "C")
    validate_windows(values)
    return values


def _model(path: Path | None) -> NeuralCodec | None:
    if path is None:
        return None
    from .tusz_deep_commands import _torch_required

    _torch_required()
    from .eeg_autoencoder import load_model

    return load_model(_limited(path, 1024**2))


def _stream(args: argparse.Namespace) -> dict[str, Any]:
    if args.out.exists() or args.out.is_symlink():
        raise CodecError("Expected a new private artifact")
    model = _model(args.model)
    if args.command == "compress-eeg":
        if args.codec == "autoencoder" and model is not None and args.target is None:
            parameter = model.channels
        else:
            parameter = reference_parameter(args.codec, args.target or 4)
        if model is not None and args.codec != "autoencoder":
            raise CodecError("Model is specific to autoencoder streams")
        payload = encode(read_window_npy(args.input), args.codec, parameter, model)
        info = inspect_stream(payload)
        write_private_bytes(args.out, payload)
    else:
        stream = _limited(args.input, MAX_STREAM_BYTES)
        info = inspect_stream(stream)
        output = BytesIO()
        np.save(output, decode(stream, model), allow_pickle=False)
        write_private_bytes(args.out, output.getvalue())
    return {
        "status": "ok",
        **asdict(info),
        "float32_reference_bytes": info.reference_bytes,
    }


def _verified_reference(root: Path, cnn_run: Path):
    import torch

    from .tusz_commands import _checked_audit, _encoded, _fingerprints
    from .tusz_deep_commands import _verify_artifacts

    old = _verify_artifacts(cnn_run)
    experiment = old["experiment"]
    pipeline = cnn_reference_pipeline(experiment["pipeline"]["seed"])
    versions = {
        **environment_versions(),
        "neurotrace": "0.5.0",
        "torch": str(torch.__version__),
    }
    if (
        old["scope"] != list(_SCOPE)
        or old["environment"] != versions
        or experiment["threshold"] != 0.5
        or json.loads(_encoded(asdict(pipeline))) != experiment["pipeline"]
    ):
        raise BenchmarkError("compression_requires_v05_reference_cnn")
    audit = _checked_audit(root, _SCOPE)
    snapshots = _fingerprints(audit, _SCOPE)
    if old["cohort_snapshots"] != snapshots:
        raise BenchmarkError("compression_frozen_cohort_changed")
    weights = _limited(cnn_run / "cnn.tusz-weights", 1024**2)
    if sha256(weights).hexdigest() != old["files_sha256"]["cnn.tusz-weights"]:
        raise BenchmarkError("compression_frozen_cnn_changed")
    return old, audit, snapshots, weights


def _benchmark(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_deep_commands import _torch_required

    _torch_required()
    from .eeg_compression_experiment import CompressionConfig, run_compression
    from .tusz_cnn import load_checkpoint
    from .tusz_commands import _checked_audit, _encoded, _fingerprints

    if args.out.exists() or args.out.is_symlink():
        raise CodecError("Expected a new private benchmark directory")
    config = CompressionConfig(
        tuple(args.ratios),
        args.ae_epochs,
        args.teacher_epochs,
        args.batch_size,
        args.stream_windows,
        args.threads,
        args.max_window_mib,
    )
    old, audit, snapshots, weights = _verified_reference(args.data, args.cnn_run)
    report, files = run_compression(
        audit.recordings, load_checkpoint(weights), old, config
    )
    if _fingerprints(_checked_audit(args.data, _SCOPE), _SCOPE) != snapshots:
        raise BenchmarkError("compression_cohort_changed_during_run")
    files[_REPORT] = _encoded(report)
    manifest = {
        "schema": "neurotrace-compression-run-v1",
        "scope": list(_SCOPE),
        "environment": {
            **old["environment"],
            "neurotrace": environment_versions()["neurotrace"],
        },
        "frozen_cnn_weights_sha256": sha256(weights).hexdigest(),
        "cohort_snapshots": snapshots,
        "config": asdict(config),
        "files_sha256": {
            name: sha256(payload).hexdigest() for name, payload in sorted(files.items())
        },
    }
    manifest["manifest_sha256"] = sha256(_encoded(manifest)).hexdigest()
    args.out.mkdir(mode=0o700)
    created = []
    try:
        for name, value in (*files.items(), (_MANIFEST, _encoded(manifest))):
            path = args.out / name
            write_private_bytes(path, value)
            created.append(path)
    except BaseException:
        for path in created:
            path.unlink()
        args.out.rmdir()
        raise
    return {
        "status": "ok",
        "scope": list(_SCOPE),
        "points": len(report["dev"]["points"]),
    }


def _audit(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_commands import _encoded

    if args.input:
        if args.data or args.cnn_run:
            raise CodecError("A stream audit does not use a corpus")
        stream = _limited(args.input, MAX_STREAM_BYTES)
        info = inspect_stream(stream)
        decode(stream, _model(args.model))
        return {"status": "ok", **asdict(info)}
    if args.model or bool(args.data) != bool(args.cnn_run):
        raise CodecError("Provide both benchmark source paths or neither")
    manifest = json.loads(_limited(args.run / _MANIFEST, 1024**2))
    digest = manifest.pop("manifest_sha256", None)
    if (
        manifest.get("schema") != "neurotrace-compression-run-v1"
        or manifest.get("scope") != list(_SCOPE)
        or sha256(_encoded(manifest)).hexdigest() != digest
    ):
        raise CodecError("Invalid compression benchmark manifest")
    ratios = manifest["config"]["ratios"]
    if not ratios or any(
        type(ratio) is not int or ratio not in RATIOS for ratio in ratios
    ):
        raise CodecError("Invalid compression benchmark targets")
    allowed = {
        _REPORT,
        "synthetic-reconstruction.tusz-compression.png",
        "rate-curves.tusz-compression.png",
    }
    allowed.update(
        f"{family}-{ratio}.tusz-{suffix}"
        for ratio in ratios
        for family in ("ae_reconstruction", "ae_task_aware")
        for suffix in ("ntae", "ntad")
    )
    hashes = manifest["files_sha256"]
    if set(hashes) != allowed:
        raise CodecError("Unexpected compression artifacts")
    for name in allowed:
        if sha256(_limited(args.run / name, 32 * 1024**2)).hexdigest() != hashes[name]:
            raise CodecError("Compression artifact changed")
    if args.data:
        _, _, snapshots, weights = _verified_reference(args.data, args.cnn_run)
        if (
            snapshots != manifest["cohort_snapshots"]
            or sha256(weights).hexdigest() != manifest["frozen_cnn_weights_sha256"]
        ):
            raise BenchmarkError("compression_reference_changed")
    return {
        "status": "ok",
        "verified_artifacts": len(hashes),
        "cohort_verified": bool(args.data),
    }


def run_compression_command(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == COMPRESSION_COMMANDS[0]:
        return _benchmark(args)
    if args.command == COMPRESSION_COMMANDS[3]:
        return _audit(args)
    return _stream(args)

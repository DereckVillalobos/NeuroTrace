"""Bounded binary codecs for preprocessed 2 × 512 float32 EEG windows."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np

SHAPE = (2, 512)
SAMPLES = 1024
MAX_WINDOWS = 32768
MAX_STREAM_BYTES = MAX_WINDOWS * (SAMPLES * 4 + 32) + 1024
RATIOS = (2, 4, 8, 16, 32)
_CODECS = ("zlib", "uniform", "haar", "autoencoder")
_HEADER = struct.Struct("<4sBBHIII")
_MAGIC = b"NTEG"
_ROOT2 = np.sqrt(2.0)


class CodecError(ValueError):
    """An unsupported or malformed EEG stream."""


class NeuralCodec(Protocol):
    @property
    def channels(self) -> int: ...

    @property
    def decoder_digest(self) -> bytes: ...

    def encode_latents(self, windows: np.ndarray) -> bytes: ...

    def decode_latents(self, payload: bytes, count: int) -> np.ndarray: ...


@dataclass(frozen=True)
class StreamInfo:
    codec: str
    parameter: int
    windows: int
    encoded_bytes: int

    @property
    def reference_bytes(self) -> int:
        return self.windows * SAMPLES * 4


def reference_parameter(codec: str, target: int) -> int:
    """Fixed nominal design ladder, independent of any observed performance."""
    if target not in RATIOS or codec not in _CODECS:
        raise CodecError("Unsupported compression target")
    if codec == "uniform":
        return 32 // target
    if codec == "haar":
        return SAMPLES // target - 1  # four bytes per entry plus one scale
    if codec == "autoencoder":
        return 64 // target
    return 0


def _validate(codec: str, parameter: int) -> None:
    valid = (
        (codec == "zlib" and parameter == 0)
        or (codec == "uniform" and parameter in {1, 2, 4, 8, 16})
        or (codec == "haar" and 1 <= parameter <= SAMPLES)
        or (codec == "autoencoder" and parameter in {2, 4, 8, 16, 32})
    )
    if type(parameter) is not int or not valid:
        raise CodecError("Invalid codec parameter")


def validate_windows(windows: np.ndarray) -> None:
    if (
        windows.ndim != 3
        or tuple(windows.shape[1:]) != SHAPE
        or not 1 <= len(windows) <= MAX_WINDOWS
        or windows.dtype.kind != "f"
        or windows.dtype.itemsize != 4
        or not np.isfinite(windows).all()
    ):
        raise CodecError("Expected a bounded finite float32 [N, 2, 512] array")


def _uniform_encode(windows: np.ndarray, bits: int) -> bytes:
    x = windows.astype(np.float64)
    lo, hi = x.min(axis=-1), x.max(axis=-1)
    span = hi - lo
    fraction = (x - lo[..., None]) / np.where(span > 0, span, 1)[..., None]
    quant = np.rint(fraction * ((1 << bits) - 1)).ravel()
    bounds = np.stack((lo, hi), axis=-1).astype("<f4").tobytes()
    if bits >= 8:
        return bounds + quant.astype("<u2" if bits == 16 else "u1").tobytes()
    shifts = np.arange(0, 8, bits, dtype=np.uint8)
    packed = np.bitwise_or.reduce(
        quant.astype(np.uint8).reshape(-1, len(shifts)) << shifts, axis=1
    )
    return bounds + packed.tobytes()


def _uniform_decode(payload: bytes, count: int, bits: int) -> np.ndarray:
    offset = count * 16
    if len(payload) != offset + count * SAMPLES * bits // 8:
        raise CodecError("Invalid quantization payload size")
    limits = np.frombuffer(payload, "<f4", count=count * 4).reshape(count, 2, 2)
    lo, hi = limits[..., 0].astype(np.float64), limits[..., 1].astype(np.float64)
    if not np.isfinite(limits).all() or np.any(hi < lo):
        raise CodecError("Invalid quantization bounds")
    packed = np.frombuffer(payload, "<u2" if bits == 16 else "u1", offset=offset)
    if bits < 8:
        shifts = np.arange(0, 8, bits, dtype=np.uint8)
        packed = ((packed[:, None] >> shifts) & ((1 << bits) - 1)).ravel()
    quant = packed.reshape(count, *SHAPE).astype(np.float64)
    return (lo[..., None] + quant / ((1 << bits) - 1) * (hi - lo)[..., None]).astype(
        np.float32
    )


def haar_forward(windows: np.ndarray) -> np.ndarray:
    """Full orthonormal Haar transform on the final axis, which has length 512."""
    coeffs = windows.astype(np.float64)
    length = SHAPE[1]
    while length > 1:
        even = coeffs[..., :length:2].copy()
        odd = coeffs[..., 1:length:2].copy()
        middle = length // 2
        coeffs[..., :middle] = (even + odd) / _ROOT2
        coeffs[..., middle:length] = (even - odd) / _ROOT2
        length = middle
    return coeffs


def haar_inverse(coeffs: np.ndarray) -> np.ndarray:
    result = coeffs.copy()
    length = 1
    while length < SHAPE[1]:
        approx = result[..., :length].copy()
        detail = result[..., length : length * 2].copy()
        result[..., : length * 2 : 2] = (approx + detail) / _ROOT2
        result[..., 1 : length * 2 : 2] = (approx - detail) / _ROOT2
        length *= 2
    return result


def _haar_encode(windows: np.ndarray, kept: int) -> bytes:
    coeffs = haar_forward(windows).reshape(len(windows), SAMPLES)
    positions = np.argsort(-np.abs(coeffs), axis=1, kind="stable")[:, :kept]
    values = np.take_along_axis(coeffs, positions, axis=1)
    scales = np.maximum(
        np.abs(values).max(axis=1) / 32767, np.finfo(np.float32).tiny
    ).astype("<f4")
    quant = np.clip(np.rint(values / scales[:, None]), -32767, 32767).astype("<i2")
    return scales.tobytes() + positions.astype("<u2").tobytes() + quant.tobytes()


def _haar_decode(payload: bytes, count: int, kept: int) -> np.ndarray:
    if len(payload) != count * (4 + 4 * kept):
        raise CodecError("Invalid wavelet payload size")
    scales = np.frombuffer(payload, "<f4", count=count)
    positions = np.frombuffer(
        payload, "<u2", count=count * kept, offset=4 * count
    ).reshape(count, kept)
    quant = np.frombuffer(payload, "<i2", offset=count * (4 + 2 * kept)).reshape(
        count, kept
    )
    if (
        not np.isfinite(scales).all()
        or np.any(scales <= 0)
        or np.any(positions >= SAMPLES)
        or np.any(np.diff(np.sort(positions, axis=1), axis=1) == 0)
        or np.any(quant == -32768)
    ):
        raise CodecError("Invalid wavelet coefficients")
    coeffs = np.zeros((count, SAMPLES), dtype=np.float64)
    np.put_along_axis(
        coeffs, positions, quant.astype(np.float64) * scales[:, None], axis=1
    )
    with np.errstate(over="ignore"):
        return haar_inverse(coeffs.reshape(count, *SHAPE)).astype(np.float32)


def inspect_stream(stream: bytes) -> StreamInfo:
    if not _HEADER.size <= len(stream) <= MAX_STREAM_BYTES:
        raise CodecError("Invalid stream size")
    magic, version, number, parameter, count, size, checksum = _HEADER.unpack_from(
        stream
    )
    if (
        magic != _MAGIC
        or version != 1
        or number >= len(_CODECS)
        or not 1 <= count <= MAX_WINDOWS
        or size != len(stream) - _HEADER.size
    ):
        raise CodecError("Invalid EEG stream header")
    if (
        zlib.crc32(
            memoryview(stream)[_HEADER.size :], zlib.crc32(stream[: _HEADER.size - 4])
        )
        != checksum
    ):
        raise CodecError("EEG stream checksum mismatch")
    codec = _CODECS[number]
    _validate(codec, parameter)
    return StreamInfo(codec, parameter, count, len(stream))


def encode(
    windows: np.ndarray,
    codec: str,
    parameter: int = 0,
    model: NeuralCodec | None = None,
) -> bytes:
    validate_windows(windows)
    _validate(codec, parameter)
    if codec == "zlib":
        payload = zlib.compress(windows.astype("<f4", copy=False).tobytes(), level=6)
    elif codec == "uniform":
        payload = _uniform_encode(windows, parameter)
    elif codec == "haar":
        payload = _haar_encode(windows, parameter)
    else:
        if model is None or model.channels != parameter:
            raise CodecError("Matching autoencoder required to encode")
        payload = model.decoder_digest + model.encode_latents(windows)
    header = _HEADER.pack(
        _MAGIC, 1, _CODECS.index(codec), parameter, len(windows), len(payload), 0
    )
    prefix = header[:-4]
    return prefix + struct.pack("<I", zlib.crc32(payload, zlib.crc32(prefix))) + payload


def decode(stream: bytes, model: NeuralCodec | None = None) -> np.ndarray:
    info = inspect_stream(stream)
    payload = stream[_HEADER.size :]
    if info.codec == "zlib":
        try:
            context = zlib.decompressobj()
            raw = context.decompress(payload, info.reference_bytes + 1)
        except zlib.error:
            raise CodecError("Invalid zlib payload") from None
        if (
            not context.eof
            or context.unused_data
            or context.unconsumed_tail
            or len(raw) != info.reference_bytes
        ):
            raise CodecError("Unexpected zlib output length")
        values = np.frombuffer(raw, "<f4").reshape(info.windows, *SHAPE).copy()
    elif info.codec == "uniform":
        values = _uniform_decode(payload, info.windows, info.parameter)
    elif info.codec == "haar":
        values = _haar_decode(payload, info.windows, info.parameter)
    else:
        if (
            model is None
            or model.channels != info.parameter
            or len(payload) != 32 + info.windows * info.parameter * 64
            or payload[:32] != model.decoder_digest
        ):
            raise CodecError("Autoencoder payload or decoder does not match")
        values = model.decode_latents(payload[32:], info.windows)
    validate_windows(values)
    if len(values) != info.windows:
        raise CodecError("Decoded window count mismatch")
    return values

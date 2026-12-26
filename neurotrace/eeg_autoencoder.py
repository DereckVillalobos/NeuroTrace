"""Quantization-aware 1D autoencoder with portable numeric decoder artifacts."""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .eeg_codec import SHAPE, CodecError
from .tusz_cnn import CompactEEGCNN, checkpoint_bytes

_CHANNELS = {2, 4, 8, 16, 32}
_HEADER = struct.Struct("<4sBB2fI")
_MAGIC = b"NTA1"
_MAX_MODEL_BYTES = 1024**2
_CODEC_BATCH = 64


class EEGAutoencoder(nn.Module):
    """Encode normalized EEG to a 64-step int8 latent via a straight-through estimator."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels not in _CHANNELS:
            raise CodecError("Unsupported autoencoder width")
        self.channels = channels
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 16, 8, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(16, 24, 8, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(24, channels, 8, stride=2, padding=3),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(channels, 24, 8, stride=2, padding=3),
            nn.GELU(),
            nn.ConvTranspose1d(24, 16, 8, stride=2, padding=3),
            nn.GELU(),
            nn.ConvTranspose1d(16, 2, 8, stride=2, padding=3),
        )

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(samples)
        rounded = torch.round(latent * 127.0) / 127.0
        return self.decoder(latent + (rounded - latent).detach())


@dataclass(frozen=True, repr=False)
class AutoencoderCodec:
    network: EEGAutoencoder
    scales_uv: tuple[float, float]
    has_encoder: bool = True

    @property
    def channels(self) -> int:
        return self.network.channels

    @property
    def decoder_digest(self) -> bytes:
        return sha256(self.to_bytes(decoder_only=True)).digest()

    def _scale(self) -> torch.Tensor:
        return torch.tensor(self.scales_uv, dtype=torch.float32).reshape(1, 2, 1)

    def encode_latents(self, windows: np.ndarray) -> bytes:
        if not self.has_encoder:
            raise CodecError("Decoder-only artifact cannot encode")
        self.network.eval()
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32).copy())
        scale = self._scale()
        encoded = bytearray()
        with torch.inference_mode():
            for batch in x.split(_CODEC_BATCH):
                values = self.network.encoder(batch / scale)
                if not torch.isfinite(values).all():
                    raise CodecError("Nonfinite autoencoder latents")
                encoded.extend(
                    torch.round(values * 127).to(torch.int8).numpy().tobytes()
                )
        return bytes(encoded)

    def decode_latents(self, payload: bytes, count: int) -> np.ndarray:
        self.network.eval()
        latent = np.frombuffer(payload, np.int8)
        if latent.size != count * self.channels * 64 or np.any(latent == -128):
            raise CodecError("Malformed int8 EEG latents")
        x = torch.from_numpy(latent.copy().reshape(count, self.channels, 64))
        output = np.empty((count, *SHAPE), dtype=np.float32)
        scale = self._scale()
        with torch.inference_mode():
            for start in range(0, count, _CODEC_BATCH):
                batch = x[start : start + _CODEC_BATCH].float() / 127.0
                output[start : start + len(batch)] = (
                    self.network.decoder(batch) * scale
                ).numpy()
        return output

    def to_bytes(self, *, decoder_only: bool = False) -> bytes:
        full = self.has_encoder and not decoder_only
        payload = checkpoint_bytes(self.network.decoder)
        if full:
            payload += checkpoint_bytes(self.network.encoder)
        prefix = _HEADER.pack(_MAGIC, self.channels, int(full), *self.scales_uv, 0)[:-4]
        return (
            prefix
            + struct.pack("<I", zlib.crc32(payload, zlib.crc32(prefix)))
            + payload
        )


def load_model(payload: bytes) -> AutoencoderCodec:
    """Restore only known finite tensor shapes, with no pickle or arbitrary graph."""
    if not _HEADER.size <= len(payload) <= _MAX_MODEL_BYTES:
        raise CodecError("Invalid autoencoder model size")
    magic, channels, flag, a, b, checksum = _HEADER.unpack_from(payload)
    data = payload[_HEADER.size :]
    if (
        magic != _MAGIC
        or channels not in _CHANNELS
        or flag not in {0, 1}
        or not all(math.isfinite(v) and v > 0 for v in (a, b))
        or zlib.crc32(data, zlib.crc32(payload[: _HEADER.size - 4])) != checksum
        or len(data) % 4
    ):
        raise CodecError("Invalid autoencoder model header or integrity")
    with torch.random.fork_rng(devices=[]):
        network = EEGAutoencoder(channels).float().eval()
    modules = (network.decoder, network.encoder) if flag else (network.decoder,)
    tensors = [value for module in modules for value in module.state_dict().values()]
    values = np.frombuffer(data, dtype="<f4")
    if (
        len(values) != sum(item.numel() for item in tensors)
        or not np.isfinite(values).all()
    ):
        raise CodecError("Invalid autoencoder model weights")
    offset = 0
    with torch.no_grad():
        for item in tensors:
            end = offset + item.numel()
            item.copy_(
                torch.from_numpy(values[offset:end].astype(np.float32)).reshape_as(item)
            )
            offset = end
    return AutoencoderCodec(network, (a, b), bool(flag))


def _training_scale(
    samples: torch.Tensor, fit: np.ndarray, batch_size: int
) -> torch.Tensor:
    power = torch.zeros(2, dtype=torch.float64)
    for start in range(0, len(fit), batch_size):
        data = samples[fit[start : start + batch_size]].double()
        power += data.square().sum(dim=(0, 2))
    scale = (power / (len(fit) * SHAPE[1])).sqrt().clamp_min(1e-3)
    return scale.float().reshape(1, 2, 1)


def train_autoencoder(
    samples: torch.Tensor,
    fit: np.ndarray,
    *,
    channels: int,
    epochs: int,
    batch_size: int,
    seed: int,
    teacher: CompactEEGCNN | None = None,
) -> tuple[AutoencoderCodec, dict[str, object]]:
    """Learn scales and weights using only the supplied patient-fit indices."""
    if not len(fit) or not 1 <= epochs <= 100 or not 1 <= batch_size <= 256:
        raise CodecError("Invalid autoencoder fit configuration")
    began = perf_counter()
    torch.random.default_generator.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    scale = _training_scale(samples, fit, batch_size)
    network = EEGAutoencoder(channels)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.001)
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    curve = []
    for epoch in range(1, epochs + 1):
        distortion_sum = task_sum = 0.0
        order = fit[torch.randperm(len(fit), generator=rng).numpy()]
        for start in range(0, len(fit), batch_size):
            original = samples[order[start : start + batch_size]]
            normalized = original / scale
            optimizer.zero_grad(set_to_none=True)
            reconstruction = network(normalized)
            distortion = F.mse_loss(reconstruction, normalized)
            if teacher is None:
                task = torch.zeros(())
            else:
                with torch.no_grad():
                    soft_labels = torch.sigmoid(teacher(original))
                task = F.binary_cross_entropy_with_logits(
                    teacher(reconstruction * scale), soft_labels
                )
            loss = distortion + 0.15 * task
            if not torch.isfinite(loss):
                raise CodecError("Nonfinite autoencoder loss")
            loss.backward()
            optimizer.step()
            distortion_sum += distortion.detach().item() * len(original)
            task_sum += task.detach().item() * len(original)
        curve.append(
            {
                "epoch": epoch,
                "normalized_mse": distortion_sum / len(fit),
                "teacher_soft_bce": task_sum / len(fit)
                if teacher is not None
                else None,
            }
        )
    scales = (float(scale[0, 0, 0]), float(scale[0, 1, 0]))
    return AutoencoderCodec(network.eval(), scales), {
        "fit_seconds": perf_counter() - began,
        "learning_curve": curve,
    }

"""Regenerate Studio fixtures from synthetic data only. Run from the repository root."""

from hashlib import sha256
import json

import numpy as np
import torch

from neurotrace import __version__ as engine_version
from neurotrace.data import synthetic_recordings
from neurotrace.eeg_autoencoder import load_model, train_autoencoder

from .phase_b import (
    FIXTURES,
    LATENT_WIDTH,
    CompressionRequest,
    compare,
    verified_autoencoder,
)


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    windows = np.stack(
        [
            recording.eeg_uv[:2, start : start + 512]
            for recording in synthetic_recordings(seed=43, subjects=3)
            for start in range(0, recording.eeg_uv.shape[1], 512)
        ]
    )
    model, _ = train_autoencoder(
        torch.from_numpy(windows),
        np.arange(len(windows)),
        channels=LATENT_WIDTH,
        epochs=2,
        batch_size=16,
        seed=43,
    )
    payload = model.to_bytes()
    loaded = load_model(payload)
    decoder = model.to_bytes(decoder_only=True)
    assert (
        loaded.to_bytes() == payload and loaded.to_bytes(decoder_only=True) == decoder
    )
    FIXTURES.mkdir(exist_ok=True)
    (FIXTURES / "autoencoder.nta").write_bytes(payload)
    manifest = {
        "engine": engine_version,
        "training_seed": 43,
        "training_windows": len(windows),
        "epochs": 2,
        "torch": str(torch.__version__),
        "latent_width": LATENT_WIDTH,
        "sha256": sha256(payload).hexdigest(),
        "decoder_sha256": sha256(decoder).hexdigest(),
    }
    (FIXTURES / "autoencoder.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verified_autoencoder.cache_clear()
    result = compare(
        CompressionRequest(start_s=20, target=8, codecs=["uniform", "haar", "zlib"])
    )
    result.source = "precomputed"
    (FIXTURES / "comparison.json").write_text(result.model_dump_json() + "\n")


if __name__ == "__main__":
    main()

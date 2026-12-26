"""Re-encode frozen synthetic inputs to audit the release report without fitting."""

from math import floor, isclose

import numpy as np

from neurotrace.eeg_codec import decode, encode
from neurotrace.tusz_cnn import cpu_reproducible

from studio.api.generate_intelligence import cohort
from studio.api.intelligence import authorized_report
from studio.api.phase_b import verified_autoencoder


def main() -> None:
    _, report, _ = authorized_report()
    artifact = verified_autoencoder()
    if artifact is None:
        raise RuntimeError(
            "The pinned CPU runtime and verified synthetic artifact are required"
        )
    verified, digest, decoder_bytes, full_bytes = artifact
    assert report["autoencoder_audit"]["artifact_sha256"] == digest
    points = 0
    with cpu_reproducible(1):
        for split, data in report["compression"].items():
            samples = cohort(split).samples
            baseline = data["baseline"]
            assert len(samples) == baseline["test_window_count"]
            for entry in data["points"].values():
                codec, parameter = entry["codec"], entry["parameter"]
                model = verified if codec == "autoencoder" else None
                all_streams = [
                    encode(window[None], codec, parameter, model) for window in samples
                ]
                restored = np.concatenate([decode(blob, model) for blob in all_streams])
                expected = entry["compression"]
                encoded = sum(map(len, all_streams))
                raw = samples.nbytes
                decoder = decoder_bytes if model is not None else 0
                full = full_bytes if model is not None else 0
                assert expected["encoded_bytes"] == encoded, f"{split}/{codec}/{parameter}: expected={expected['encoded_bytes']}, actual={encoded}"
                assert expected["float32_reference_bytes"] == raw
                assert expected["decoder_artifact_bytes"] == decoder
                assert expected["full_autoencoder_artifact_bytes"] == full
                assert isclose(
                    expected["ratio_with_decoder"], raw / (encoded + decoder)
                )
                assert isclose(
                    expected["bits_per_sample_with_decoder"],
                    8 * (encoded + decoder) / samples.size,
                )
                savings = (raw - encoded) / len(samples)
                assert expected["estimated_decoder_break_even_windows"] == (
                    floor(decoder / savings) + 1 if savings > 0 else None
                )
                rmse = float(
                    np.sqrt(np.mean(np.square(samples.astype(np.float64) - restored)))
                )
                # Allow bounded CPU floating-point variation only for the neural codec.
                abs_tol = 1e-6 if codec == "autoencoder" else 1e-12
                assert isclose(expected["rmse_uv"], rmse, rel_tol=1e-12, abs_tol=abs_tol), f"{split}/{codec}/{parameter}: expected RMSE={expected['rmse_uv']:.15g}, actual RMSE={rmse:.15g}, delta={abs(expected['rmse_uv']-rmse):.15g}"
                detection = entry["detection"]
                ap = detection["window_average_precision"]
                assert detection["test_window_count"] == len(samples) and (
                    ap is None or 0 <= ap <= 1
                )
                if codec == "zlib":
                    assert np.array_equal(samples, restored) and detection == baseline
                points += 1
    print(
        f"Re-encoded {points} frozen synthetic codec points. Verified bytes, decoder costs and RMSE; no models fitted."
    )


if __name__ == "__main__":
    main()

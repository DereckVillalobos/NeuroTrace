# NeuroTrace 0.9.0-rc.1 · Release verification

**Local RC verified.** The seven Graphite modules and v0.8 scientific results are preserved. The local index was prepared from the [publication allowlist](PUBLICATION_ALLOWLIST.txt). The project owner approved the MIT License.

## Verification evidence

| Gate | Result |
| --- | --- |
| Recovery | Created the v0.8 source snapshot and verified SHA-256 for the archive and all 194 extracted files. Independently matched the active engine sources and shipped scientific fixtures against the snapshot. |
| Clean Fedora installation | Fresh Python 3.12.16 virtual environment and clean `npm ci` under Node 22.23.4. `pip check` passed both before and after installing PyTorch 2.16.0+cpu. The optional artifact passed verification. |
| Launcher | Started from a staged source copy using the clean Python and npm installs. Verified the API proxy and exported JSON digest. A deliberately occupied port remained reachable after the launcher refused it. SIGTERM shut down both launcher-owned services. |
| Build and types | Production TypeScript and Vite build passed. Ruff lint and format and mypy for the API passed. |
| API and unit | 12 API tests passed with 96% line coverage in the five measured service modules. Six Vitest tests passed. |
| Browser | 15 Playwright tests passed against real FastAPI and Vite. Tests cover missing routes behind the proxy, schema mismatch, retry, synthetic processing and the report download digest. |
| Accessibility and layout | axe reported no A/AA violations in the tested module views. Reviewed 1440×900 desktop and 390×844 mobile captures and the 320 px Overview check. The browser observed same-origin traffic in the covered flows. |
| Chart timing | Six local observations to first rendered trace across Overview, Explorer and Compression ranged from 48 to 511 ms. These include warm navigations and loaded test workers and are not a performance budget. Vite still warns about the lazy Plotly chunk, about 375 kB gzip. |
| Science | Re-encoded all 24 frozen codec points. Measured stream sizes, reference sizes, decoder bytes, amortization and RMSE matched. Verified the report and negative autoencoder results against v0.8. No retraining took place. |
| Git and privacy | The four workspace path flags were the ignored v0.6, v0.7, v0.7.1 and v0.8 recovery archives. The first-commit index includes only the allowlist. The audited local history contains only the empty initialization commit. |
| CI | Added the synthetic RC workflow. Its planned steps were exercised locally as individual checks. Both CI jobs passed in the original private development repository on 2026-12-26. Independent verification of the publication checkout passed on 2026-12-26. See [GitHub Actions run 52005395281](https://github.com/DereckVillalobos/NeuroTrace/actions/runs/52005395281). The original development history is preserved privately; this publication starts from an audited source snapshot. |

The local source scan is a narrow heuristic. Review the allowlist and approve the project license before authorizing publication. Recovery archives and their checksum inventories stay local. Clinical validity, manual screen-reader acceptance and long-session profiling are outside this verification evidence.

## Fedora commands and recovery

[Clean installation and CPU PyTorch](../../README.md#install-on-fedora) · [Launcher usage](../../README.md#start-and-stop) · [Architecture and methodology](RC_ARCHITECTURE.md)

Verify and extract the local archive from the checkout root. Extraction is into a new directory.

```bash
sha256sum -c docs/research-studio/v0.8-archive.sha256
recovery=$(mktemp -d)
tar -xzf docs/research-studio/neurotrace-v0.8-source.tar.gz -C "$recovery"
(cd "$recovery" && sha256sum --quiet -c "$OLDPWD/docs/research-studio/v0.8-source.sha256")
```

The recovery commands apply to the original workspace that holds the ignored v0.8 archive and checksum files.

## Synthetic browser captures

| Module | Desktop | Mobile |
| --- | --- | --- |
| Research Overview | [Capture](screenshots-v0.9/overview-desktop.png) | [Capture](screenshots-v0.9/overview-mobile.png) |
| EEG Explorer | [Capture](screenshots-v0.9/explorer-desktop.png) | [Capture](screenshots-v0.9/explorer-mobile.png) |
| Compression Studio | [Capture](screenshots-v0.9/compression-desktop.png) | [Capture](screenshots-v0.9/compression-mobile.png) |
| Model Intelligence | [Capture](screenshots-v0.9/models-desktop.png) | [Capture](screenshots-v0.9/models-mobile.png) |
| Experiment Analytics | [Capture](screenshots-v0.9/analytics-desktop.png) | [Capture](screenshots-v0.9/analytics-mobile.png) |
| Research Reports | [Capture](screenshots-v0.9/reports-desktop.png) | [Capture](screenshots-v0.9/reports-mobile.png) |
| Settings & Privacy | [Capture](screenshots-v0.9/privacy-desktop.png) | [Capture](screenshots-v0.9/privacy-mobile.png) |

## CI numerical reproducibility

Ubuntu verifies sample-exact lossless zlib reconstruction.
Fedora 45 with zlib-ng verifies the frozen encoded byte counts.

The float32 autoencoder showed RMSE differences of approximately
8.98e-11 and 1.98e-8 microvolts in separate CI executions.
The absolute RMSE tolerance was adjusted after observing these
differences to 1e-6 microvolts for the autoencoder only.
Other codecs retain 1e-12 absolute tolerance.
Relative tolerance remains 1e-12.

All 24 frozen synthetic codec points passed the revised verifier.
No frozen results were changed and no models were retrained.
These checks do not establish clinical validity.

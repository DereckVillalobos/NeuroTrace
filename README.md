# NeuroTrace 0.9 Release Candidate

**Author:** Dereck Alberto Villalobos Quesada

NeuroTrace is a local research workspace for exploring synthetic EEG, comparing codecs and inspecting reproducible classifier results. The Graphite interface uses React, TypeScript, Vite and Plotly. FastAPI serves the fixed artificial recording and the verified aggregate research report. The scientific engine remains at v0.6.0.

**Experimental research software. Not for clinical diagnosis.**

[Release verification and recovery](docs/research-studio/RELEASE_CANDIDATE.md) · [Architecture and methodology](docs/research-studio/RC_ARCHITECTURE.md) · [Synthetic screenshots](docs/research-studio/RELEASE_CANDIDATE.md#synthetic-browser-captures)

## What is included

| Workspace | Available locally |
| --- | --- |
| Research Overview | Six-channel artificial recording with an interactive time ruler and annotation index |
| EEG Explorer | Aligned original and band-pass signals, channel selection and time controls |
| Compression Studio | Paired reconstruction, residual and spectrum with effective bytes, error and separate decoder cost |
| Model Intelligence | Six classifiers, confusion matrices, precision–recall and ROC curves from a fixed synthetic experiment |
| Experiment Analytics | Rate–distortion, design Pareto fronts, detector comparison and decoder amortization |
| Research Reports | Reproduction protocol, autoencoder audit and verified aggregate JSON download |
| Settings & Privacy | Installed versions, verified artifacts and local session restrictions |

## Install on Fedora

Validated on Fedora 45 x86-64 with Python **3.12.16** and Node.js **22.23.4**. The launcher accepts Python 3.12 in a virtual environment and Node 22.12+ within major version 22. The files `studio/.python-version` and `studio/web/.node-version` record the exact reference versions. Install the specified Node release with your version manager if Fedora's package has a different major version.

From the checkout root:

```bash
sudo dnf install python3.12
python3.12 -m venv .venv-studio
.venv-studio/bin/python -m pip install setuptools==78.1.0 -r studio/requirements-runtime.lock
.venv-studio/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv-studio/bin/python -m pip check
npm --prefix studio/web ci --no-audit --no-fund
```

The Python lock specifies exact runtime versions and their required dependencies for the reference platform. npm checks the integrity entries in `package-lock.json`. Install test tools separately with `studio/requirements-qa.lock`. MNE is an optional engine dependency for EDF workflows outside Studio. Studio's generated and precomputed synthetic views run without MNE or PyTorch.

### Optional CPU PyTorch

Install this extra to enable live autoencoder comparisons and the frozen codec verifier. Use the virtual environment that runs FastAPI, then restart Studio.

```bash
.venv-studio/bin/python -m pip install -r studio/requirements-torch-cpu.lock
.venv-studio/bin/python -m pip install --no-deps 'torch==2.16.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv-studio/bin/python -m pip check
.venv-studio/bin/python -c 'import torch; print(torch.__version__)'
```

## Start and stop

```bash
./studio/launch-fedora --check
./studio/launch-fedora
```

Open **http://127.0.0.1:5173** after the launcher prints `Studio ready`. The API listens on `127.0.0.1:8765`. The launcher builds the frontend, verifies release and schema compatibility through Vite, probes required routes and runs one lossless synthetic smoke check. **Ctrl+C** stops this session. An occupied port is reported so an existing process can keep running.

```bash
./studio/launch-fedora --api-port 18765 --web-port 15173
./studio/launch-fedora --check --require-torch
```

Use `NEUROTRACE_PYTHON=/absolute/path/to/venv/bin/python` before the launcher to select another Python 3.12 environment. Vite preview is the local distribution entry point. For development with hot reload, start `.venv-studio/bin/python -m studio.api` and `npm --prefix studio/web run dev` in separate terminals.

## Verify the release candidate

```bash
.venv-studio/bin/python -m pip install -r studio/requirements-qa.lock
.venv-studio/bin/python -m unittest discover -s studio/tests -v
.venv-studio/bin/python -m studio.tests.launcher_smoke
# Optional, with CPU PyTorch installed
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-studio/bin/python -m studio.tests.verify_release_science
npm --prefix studio/web run typecheck
npm --prefix studio/web test
(
  export STUDIO_PYTHON="$PWD/.venv-studio/bin/python"
  export STUDIO_SCREENSHOTS="$PWD/docs/research-studio/screenshots-v0.9"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  cd studio/web
  npx playwright install chromium --only-shell
  npm run test:e2e
)
python3 scripts/audit-release.py
```

The browser suite uses its own local ports. The history audit requires a complete Git checkout and reports a blocked state when metadata is unavailable.

## Scientific and privacy boundaries

The independent synthetic fit, design and development protocol, report, codec fixture and model artifact are preserved from v0.8. The autoencoder's poor reconstruction and downstream detection are visible in the report. These experiments describe this generator and do not measure clinical performance. Studio binds to loopback, does not send telemetry, and exports only its allowlisted aggregate synthetic report. The reserved evaluation partition and private corpus data are outside the Studio workflow.

[Contribution guide](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

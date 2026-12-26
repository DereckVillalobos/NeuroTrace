# NeuroTrace 0.9 RC architecture and methodology

## Local topology

```text
Chromium / browser
        │ http://127.0.0.1:5173
        ▼
Vite preview: hashed assets and same-origin /api proxy
        │ http://127.0.0.1:8765
        ▼
FastAPI: release contract, window processing and verified synthetic export
        │
        ├─ In-memory synthetic recording and bounded codec round trips
        ├─ Fixed aggregate report and checksums
        └─ Verified optional numeric autoencoder artifact
```

The launcher targets Fedora/Linux. It checks the Python and Node versions, essential installed Python packages against the lock and the Vite and TypeScript entry points. It checks both ports before building and opens only loopback listeners. A port check can race another process. Actual binds are strict and the API and Vite must each present the current launcher's instance marker before the launcher announces readiness. The readiness probe uses a loopback-only client with proxying and redirects disabled. The marker correlates processes within a launch and is not a credential.

The launcher starts each command in its own process group, forwards termination to its live child groups and waits for their exit. Uvicorn has a bounded graceful shutdown. It never stops a service by process name or by port. If a managed service exits, the launcher stops the remaining service. Closing Studio terminates pending or running local jobs in that session.

## Release contracts and UX

The shared `studio-contract.json` names the Studio release, API and report schemas, the engine version and each required method. The API validates the route registry and availability of verified report and compression fixtures. A `HEAD` capability probe is distinct from invoking the associated route. The launcher verifies the proxy and executes a bounded lossless smoke check. A separate compatibility check in the browser probes the complete contract and each exposed path before reporting **API connected**. The browser checks again after 15 seconds and offers immediate retry when there is a failure.

Synthetic API and download responses are marked `no-store`. The preview uses a same-origin content policy and all application fonts and JavaScript are served locally. Authorized report export uses a single fixed route and filename. The API accepts no paths or uploaded weights. The optional autoencoder uses a shipped numeric artifact, verifies its checksum and checks the separate decoder. The browser and Graphite plots use their existing layout. Plotly remains a shared lazy-loaded chunk.

## Frozen scientific methodology

The RC ships the v0.8 synthetic report unchanged. The model fit, codec-design comparison and held-out synthetic development groups use independent generator streams and disjoint record groups. The 4-second windows from the two input channels share a sample grid. The original and compressed detector scores are paired over the same windows under the frozen detector protocol. The Pareto front uses only design groups. No models are fitted by the RC verifier.

The verifier reads the authorized synthetic aggregate and regenerates the prescribed synthetic windows. Across 24 frozen points it independently obtains encoded stream lengths, reconstructs windows, checks decoder/full artifact bytes, the costs and break-even arithmetic and recalculates RMSE. Zlib must be sample-exact and its stored detection result equals the uncompressed reference. Other stored AP values are checked for valid support and remain the frozen report's outputs. The RC does not rerun fitting or inference for those classifier scores. Timing data remains the original local observation.

The autoencoder negative result remains visible. In synthetic design, raw reconstruction RMSE was 21.89 µV versus 21.84 µV for a zero-output signal. Held-out synthetic development AP fell from 1.000 on the original to 0.115 after reconstruction. No evaluation partition was opened. See the [v0.8 protocol and limitations](INTELLIGENCE.md) for the full diagnostic and reproducibility details.

## Source and distribution

Python and Node versions, Python package pins and the npm lock are tested against a clean Fedora installation. The supplied GitHub Actions workflow has read-only repository permissions and local synthetic test jobs. It contains no release or deployment job. The original project source is distributed under the [MIT License](../../LICENSE). [Third-party notices](../../THIRD_PARTY_NOTICES.md) distinguish dependencies bundled into the browser from the separately installed runtimes.

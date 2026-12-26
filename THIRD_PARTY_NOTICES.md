# Third-party notices

The RC review used the pinned installed distributions' license metadata and the license files supplied with frontend packages. The browser distribution includes copies of the package notices in [its public licenses directory](studio/web/public/licenses). Python and PyTorch are installed separately as distributions and retain their wheel notices.

| Component | License reported by the installed distribution |
| --- | --- |
| React, React DOM, Scheduler, Plotly.js Basic, Tailwind CSS | MIT |
| Lucide | ISC, with additional notices in the supplied file |
| Space Grotesk and IBM Plex Mono | SIL Open Font License 1.1 |
| Vite, Vitest and Vite React plugin | MIT |
| Playwright and TypeScript | Apache-2.0 |
| axe-core Playwright integration | MPL-2.0 |
| FastAPI and Pydantic | MIT |
| Starlette, Uvicorn and scikit-learn | BSD-3-Clause |
| NumPy | BSD-3-Clause with 0BSD, MIT, Zlib and CC0 components |
| SciPy | BSD-style license and bundled component notices in the wheel |
| Matplotlib | Matplotlib license and wheel notices |
| PyTorch CPU (optional) | BSD and multiple bundled licenses, including Apache-2.0, LLVM exception, BSL-1.0, ISC, MIT and Zlib |
| HTTPX and coverage.py (QA) | BSD-3-Clause and Apache-2.0 respectively |

Preserve vendored notices, including comments retained inside Plotly's minified distribution. The wheel metadata and separate notice files are authoritative for bundled components. A release that redistributes Python wheels or browser binaries needs a fresh review of that distribution. The RC does not bundle those runtimes. Project licensing is tracked separately in the [MIT License](LICENSE).

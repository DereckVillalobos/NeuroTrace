# Contributing to NeuroTrace

Use Python 3.12 and Node 22 as documented in the [Fedora setup](README.md#install-on-fedora). Verify the change locally before submitting it. Keep scientific-engine changes distinct from Studio UI or release engineering.

## Test expectations

- Preserving a scientific baseline means preserving its data hashes, group assignments, operating points and negative results. Explain any intentional methodology change and create a new experiment version before generating results.
- Use artificial input for fixtures, logs, screenshots and Playwright traces. Keep browser traffic on localhost. Verify downloads against the reported digest.
- Run API, frontend and launcher checks for changed surfaces. Use an actual browser for layout and accessibility and state any limits.

Keep clinical recordings, private annotations, identifiers, checkpoints, manifests, credentials and local environments outside the repository. Use a complete checkout for the redacted release audit. Treat any reported candidate as a review item before staging. A pattern scan is not a substitute for inspecting an authorized release inventory.

For dependency changes, review upstream license terms and distribution notices before replacing a lockfile. See [Third-party notices](THIRD_PARTY_NOTICES.md). Report suspected disclosure privately to the repository owner rather than opening a public issue containing the affected data.

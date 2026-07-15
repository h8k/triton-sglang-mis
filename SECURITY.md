# Security policy

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Use GitHub's private
vulnerability reporting flow from the repository Security tab. Include:

- affected commit, image, and dependency versions;
- deployment topology and whether the internal RPC port was exposed;
- reproduction steps or a minimal proof of concept;
- expected and observed impact; and
- any known mitigation.

If private vulnerability reporting is unavailable, contact the repository
owner privately and share only the minimum information needed to establish a
secure channel.

## Supported versions

Security fixes are developed against the latest commit on `main`. Historical
benchmark snapshots and older image combinations are not maintained release
branches unless explicitly marked otherwise.

## Deployment assumptions

- Port 19000 is private to a Pod or container network.
- Model repositories and mounted Python files are trusted executable code.
- Container images are pinned by digest and obtained from their documented
  registries.
- Triton authentication and authorization belong at the gateway or Service
  boundary; this repository does not implement them.
- The test-only fake SGLang fault-control endpoint must never run in
  production.

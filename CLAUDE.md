# Working agreement: Qwen4-35B-A3B on two RTX 5090s

Read this agreement before changing the repository. `AGENTS.md` is a symlink to this file.

## Scope

This repository holds the serving recipe for Qwen4-35B-A3B (the `primitive-ai/Qwen4-35B-A3B-NVFP4A16` checkpoint) with RadixArk's DFlash2 drafter on one box with two RTX 5090s at tensor parallel 2: the image build and its overlays (`docker/`), the launcher, downloaders, checkpoint build and serve-kit profile (`scripts/`), the expert quantizers (`tools/`), the probes (`bench/`) and the raw measurements behind every published number (`bench/results/`). The README describes the served release r17: vLLM main `168833ef85` with the measured overlays and sampled DFlash2 drafts (`docker/Dockerfile` target `r17`), NVFP4 KV on vLLM's Python frontend, on release r15's checkpoint whose routed experts are quantized from BF16, FP8 on layers 15-24 (`scripts/build-fp8-experts.sh`) and NVFP4 on the other 30 (`scripts/build-experts.sh`, release r14's), published as `AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24` and downloaded by `scripts/fetch.sh`.

## Visibility

This repository is public: treat every file and every commit as published. Commit identity: `Adrien Brault <adrien.brault@gmail.com>`. Do not push until the owner asks.

- Run `scripts/check-public-hygiene.sh` before every commit (it checks the staged diff) and `scripts/check-public-hygiene.sh --tree` before publication. It reads the owner's private pattern list from `~/.config/public-hygiene/patterns` (or `$PUBLIC_HYGIENE_PATTERNS`) and fails without it; a contributor without that list runs it with `PUBLIC_HYGIENE_PATTERNS=none`, which applies the built-in patterns only. Never copy that list, or any string from it, into this repository.
- Stage explicit paths only; never `git add .` or `git add -A`.
- Keep host paths, private hostnames and addresses, credentials, machine identifiers (GPU UUIDs included), session links and assistant attribution out of files and commit messages. Three places keep the measurement host's alias and paths as recorded: the raw results under `bench/results/`, the overlay files under `docker/overlay/` (their comments and log markers are part of the measured image) and the generators under `docker/generators/` (they write those markers). Everywhere else, refer to the host as "the measurement host".
- `scripts/host.env` is local and ignored by git; `scripts/host.env.example` documents its keys.
- Keep `LICENSE` (MIT for original work) and `THIRD_PARTY.md`. Credit every patch, kernel and idea with its origin, commit and licence in the change that introduces it.
- Every file under `docker/` carries an `SPDX-License-Identifier` header in its first 10 lines, or is listed by path with its SPDX expression in `SOURCE-INVENTORY.json` or a `THIRD_PARTY.md` row, with its upstream and full commit hash when taken from elsewhere (an inventory entry with neither is one original file that cannot carry a comment); `sonde-llm recipe lint` checks it.

## Overlays

`docker/overlay/` holds the files the measured images were built from, byte for byte. The Dockerfile checks each stage's `SHA256SUMS` at build time and `scripts/check-overlay.py` repeats those checks without Docker. Never edit an overlay file in place: a change is a new stage with its own directory, `SHA256SUMS` and generator, measured before it is served. Keep the previous served stage as the rollback target.

## README

- The section order is fixed: recipe card, one line on the repository, **Goal**, key bullets, `## Numbers`, `## Quick start`, `## How the configuration fits`, `## Progression across served configurations` (newest first), `## Served configuration`, `## Hardware`, `## Method, caveats and repository map`.
- Every section except the progression describes only the current release.
- The `sonde-llm:card` and `sonde-llm:progression` blocks are generated. Update them with `sonde-llm render --receipt <receipt.json> --readme README.md --card <card.png> --history-dir bench/results`, never by hand. `## Numbers` is written from the same receipt by hand, because the generated numbers block copies the receipt's hardware note, which names the measurement host.
- Report the per-stream decode rate and a measured decode aggregate (the sum of concurrent streams' rates); never multiply a per-stream figure by the concurrency. Report time to first token separately.
- Date every number and link the `bench/results/` directory it comes from. A number without a committed raw result does not go in; neither does a projection.

## Prose

- `sonde-llm recipe lint` (serve-kit's successor) passes before every commit: plain declarative prose (no evaluative or promotional words, exclamation marks or questions in running text), recipe card images named by their sha256, no card image the README no longer shows, well-formed managed blocks, and no scaffold text left to write.
- A line that must keep a flagged word (a quoted error string, a proper name) carries `prose-ok: <reason>`.
- Every performance number carries its UTC date, workload, concurrency and configuration.
- A paragraph occupies one source line.

## Image

`docker/Dockerfile` follows serve-kit's recipe image layout: the base pinned by digest, one stage per release with the served release last, every overlay checked against its `SHA256SUMS`, parsed and grepped for its marker, and the engine imported at build time.

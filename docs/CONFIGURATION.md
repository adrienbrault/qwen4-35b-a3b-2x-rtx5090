<!-- SPDX-License-Identifier: MIT -->

# Configuration: switches and rollback images

The served configuration is image r7 started by [`scripts/serve.sh`](../scripts/serve.sh). This page lists the run-time switches the overlay files read and how to go back to an earlier image. Every measurement it cites is from 2026-12-06 and lies under [`bench/results/`](../bench/results); [bench/README.md](../bench/README.md) describes the screens.

## Run-time switches

The overlays read these environment variables when vLLM starts. The image's `ENV` sets the served values; to change one, add `-e NAME=value` to the `DOCKER` array in `scripts/serve.sh`. The `FLAN_` prefix is part of the measured image and is kept as built.

| Variable | Image | Served value | Other values | Measured |
| --- | --- | --- | --- | --- |
| `FLAN_HC_SM120_TABLE` | r5 and later | unset (`1`): the hyper-connection down-projection + SiLU uses the SM120 split-K table | `0`: the image's SM100 table | arm `hc` against the r4 recipe: [`verdict-hc-vs-p74`](../bench/results/20261206T085640Z-qwen4-screens/verdict-hc-vs-p74.md) |
| `FLAN_LLGEMM_MIDM` | r5 and later | unset (`1`): the 32-, 40- and 80-row verify GEMMs on the CuTe split-K kernel | `0`: cuBLAS, as upstream; also turns off the Triton routes below | arm `hg` against `hc`: [`verdict-hg-vs-hc`](../bench/results/20261206T085640Z-qwen4-screens/verdict-hg-vs-hc.md) |
| `FLAN_LLGEMM_MIDM_TRITON` | r6 and later | unset (`1`): Triton split-K for the verify GEMMs the CuTe kernel does not win | `0`: those GEMMs stay on cuBLAS | arm `t` against r5: [`verdict-t-vs-r5`](../bench/results/20261206T085640Z-qwen4-screens/verdict-t-vs-r5.md) |
| `FLAN_DFLASH_WINDOW_SPLITS` | r5 and later | `1-2:16,3-8:8`: 16 KV splits for the drafter's window attention at 1 to 2 running requests, 8 at 3 to 8, upstream attention above | `0` or empty: upstream attention at every batch size | arm `hgw` against `hg`: [`verdict-hgw-vs-hg`](../bench/results/20261206T085640Z-qwen4-screens/verdict-hgw-vs-hg.md); microbenchmark [`window-bench`](../bench/results/20261206T1055Z-qwen4-window-bench) |
| `FLAN_CAND_SAMPLE` | r7 | `1`: candidate-exchange sampling on eligible batch-sharded steps | `0`: r6's batch-sharded sampler on every step; `verify`: both samplers on every eligible step, the batch-sharded sampler's tokens served, mismatch counters logged every 1,000 steps | arm `cand` against r6: [`verdict-cand-vs-r6img`](../bench/results/20261206T085640Z-qwen4-screens/verdict-cand-vs-r6img.md); verify boots [`qwen4-cand-sample`](../bench/results/20261206T1613Z-qwen4-cand-sample) and [`qwen4-r7`](../bench/results/20261206T171703Z-qwen4-r7) |
| `FLAN_CAND_SAMPLE_TOPP` | r7 | unset (`1`): top-p rows take the candidate path | `0`: steps with top-p rows take the batch-sharded sampler, which applies the image's filter unchanged (see the sampling caveat in the [README](../README.md#method-caveats-and-repository-map)) | not screened separately |
| `FLAN_DFLASH_QROWS` | r7 | `1`: the drafter computes K + 1 query rows when it drafts K < 7 tokens (5 rows at 5 to 16 running requests) | empty: 8 rows at every batch size, as r6; `lo-hi[,lo-hi]`: K + 1 rows only at those running-request counts | arm `qr` against r6: [`verdict-qr-vs-r6img`](../bench/results/20261206T085640Z-qwen4-screens/verdict-qr-vs-r6img.md); check boot [`qwen4-qrows-check`](../bench/results/20261206T1621Z-qwen4-qrows-check) |
| `FLAN_DFLASH_QROWS_CHECK` | r7 | unset | the check mode of the check boot: it imports a diagnostic module that this repository does not include, so the server fails to start when it is set | — |

`FLAN_CAND_SAMPLE` needs batch-sharded sampling (`--enable-batch-sharded-sampling`, which the launcher passes for images labelled r6 or later) and tensor parallel 2; on any other step it leaves the batch-sharded sampler in charge. Steps with logprobs, structured output, penalties, logit bias or top-k above 256 always take the batch-sharded sampler.

Each switch's "other values" give back the code path of the image before the change, but the r7 image with one switch off was not measured as a whole: the measured configuration without the r7 changes is the r6 image below.

## Rollback images

Each stage of [`docker/Dockerfile`](../docker/Dockerfile) is the complete image of one release. Build an earlier one with its target and serve it by image ID:

```bash
docker build --target r6 -t qwen4-35b-a3b-dflash2:r6 docker/
QWEN4_IMAGE=$(docker image inspect -f '{{.Id}}' qwen4-35b-a3b-dflash2:r6) scripts/serve.sh
```

The launcher reads the image's `org.opencontainers.image.version` label: for r6 and later it passes `--enable-batch-sharded-sampling` and the drafter's `"draft_lm_head_quantization":"nvfp4"`; for r5 and r4 it leaves both out, as those images were served.

| Image | Measured image ID | Built (UTC) | Served flags beyond r4's | Qualify |
| --- | --- | --- | --- | --- |
| r7 | `sha256:32686201a92f7f71bcb0e4d51c634d12fd6840194711f4ebeb0995010ef9e7ad` | 2026-12-06 17:17 | as r6 | [`qwen4-r7`](../bench/results/20261206T171703Z-qwen4-r7) |
| r6 | `sha256:3cb6cd0d6a445453ab14c0999c12b46f71ca7e8a732940382be5674dbeb6a0e4` | 2026-12-06 13:16 | `--enable-batch-sharded-sampling`, `draft_lm_head_quantization: nvfp4` | [`qwen4-r6`](../bench/results/20261206T131659Z-qwen4-r6) |
| r5 | `sha256:94a0fbec8d1e9bfd1b352d71cd093d20c5eccf2fdc1355ba14f234086eefeb02` | 2026-12-06 11:37 | none | [`qwen4-r5`](../bench/results/20261206T113746Z-qwen4-r5) |
| r4 | `sha256:f61542722ca981abed7a79a705e5ef81bbc45507c1afd52addbe8d813e5f0348` | 2026-12-06 01:46 | none | [`qwen4-r4`](../bench/results/20261206T014641Z-qwen4-r4) |

The IDs are those of the measured images ([bake records](../bench/results/20261206T171703Z-qwen4-r7/bake.json)); a rebuild from `docker/` gives the same files at the same paths under a different ID. A rebuild's first boot compiles its kernels into a new cache directory, since the launcher keys the cache by image ID.

Each image was qualified on its own boot with a launcher of its round, which the gate reports name. The r7 one has this launcher's flags and environment. This launcher is the one the served recipe runs, and it starts the r4 to r6 images the way the served launcher does on a rollback, choosing the two r6 options by the image's label.

<!-- SPDX-License-Identifier: MIT -->

# Configuration: switches and rollback images

The served configuration is release r11: image r11 started by [`scripts/serve.sh`](../scripts/serve.sh) with NVFP4 KV. This page lists the run-time switches the overlay files read, the launcher settings r9 introduced and r10 and r11 keep, and how to go back to an earlier release. Every measurement it cites is from 2026-12-06 or 2026-12-07 (UTC) and lies under [`bench/results/`](../bench/results); [bench/README.md](../bench/README.md) describes the screens.

## Run-time switches

The overlays read these environment variables when vLLM starts. The image's `ENV` sets the served values; to change one, add `-e NAME=value` to the `DOCKER` array in `scripts/serve.sh`. The `FLAN_` prefix is part of the measured image and is kept as built.

| Variable | Image | Served value | Other values | Measured |
| --- | --- | --- | --- | --- |
| `FLAN_HC_SM120_TABLE` | r5 and later | unset (`1`): the hyper-connection down-projection + SiLU uses the SM120 split-K table | `0`: the image's SM100 table | arm `hc` against the r4 recipe: [`verdict-hc-vs-p74`](../bench/results/20261206T085640Z-qwen4-screens/verdict-hc-vs-p74.md) |
| `FLAN_LLGEMM_MIDM` | r5 and later | unset (`1`): the 32-, 40- and 80-row verify GEMMs on the CuTe split-K kernel | `0`: cuBLAS, as upstream; also turns off the Triton routes and the r10 width tables below | arm `hg` against `hc`: [`verdict-hg-vs-hc`](../bench/results/20261206T085640Z-qwen4-screens/verdict-hg-vs-hc.md) |
| `FLAN_LLGEMM_MIDM_TRITON` | r6 and later | unset (`1`): Triton split-K for the verify GEMMs the CuTe kernel does not win | `0`: those GEMMs stay on cuBLAS | arm `t` against r5: [`verdict-t-vs-r5`](../bench/results/20261206T085640Z-qwen4-screens/verdict-t-vs-r5.md) |
| `FLAN_DFLASH_WINDOW_SPLITS` | r5 and later | `1-2:16,3-8:8`: 16 KV splits for the drafter's window attention at 1 to 2 running requests, 8 at 3 to 8, upstream attention above | `0` or empty: upstream attention at every batch size | arm `hgw` against `hg`: [`verdict-hgw-vs-hg`](../bench/results/20261206T085640Z-qwen4-screens/verdict-hgw-vs-hg.md); microbenchmark [`window-bench`](../bench/results/20261206T1055Z-qwen4-window-bench) |
| `FLAN_CAND_SAMPLE` | r7 | `1`: candidate-exchange sampling on eligible batch-sharded steps | `0`: r6's batch-sharded sampler on every step; `verify`: both samplers on every eligible step, the batch-sharded sampler's tokens served, mismatch counters logged every 1,000 steps | arm `cand` against r6: [`verdict-cand-vs-r6img`](../bench/results/20261206T085640Z-qwen4-screens/verdict-cand-vs-r6img.md); verify boots [`qwen4-cand-sample`](../bench/results/20261206T1613Z-qwen4-cand-sample) and [`qwen4-r7`](../bench/results/20261206T171703Z-qwen4-r7) |
| `FLAN_CAND_SAMPLE_TOPP` | r7 | unset (`1`): top-p rows take the candidate path | `0`: steps with top-p rows take the batch-sharded sampler, which applies the image's filter unchanged (see the sampling caveat in the [README](../README.md#method-caveats-and-repository-map)) | not screened separately |
| `FLAN_DFLASH_QROWS` | r7 | `1`: the drafter computes K + 1 query rows when it drafts K < 7 tokens (5 rows at 5 to 16 running requests) | empty: 8 rows at every batch size, as r6; `lo-hi[,lo-hi]`: K + 1 rows only at those running-request counts | arm `qr` against r6: [`verdict-qr-vs-r6img`](../bench/results/20261206T085640Z-qwen4-screens/verdict-qr-vs-r6img.md); check boot [`qwen4-qrows-check`](../bench/results/20261206T1621Z-qwen4-qrows-check) |
| `FLAN_DFLASH_QROWS_CHECK` | r7 | unset | the check mode of the check boot: it imports a diagnostic module that this repository does not include, so the server fails to start when it is set | — |
| `FLAN_GDN_REPLAY` | r8 and later | `5-16`: speculative-decode steps of 5 to 16 running requests store one Gated DeltaNet state per request and replay the accepted tokens at the next step; with `FLAN_GDN_SLOTS=1` (r11) every speculative-decode row takes the slots path whatever this range | empty: vLLM's path at every batch size, as r7 (only with `FLAN_GDN_SLOTS=0`); `lo-hi`: another range of running requests | arm `gr` against r7: [`verdict-gr-vs-r7img`](../bench/results/20261206T085640Z-qwen4-screens/verdict-gr-vs-r7img.md); the r8 image against r7: [`verdict-r8img-vs-r7img`](../bench/results/20261206T085640Z-qwen4-screens/verdict-r8img-vs-r7img.md); microbenchmarks [`gdn-replay-v2`](../bench/results/20261206T1747Z-qwen4-gdn-replay-v2), [`-v2b`](../bench/results/20261206T1916Z-qwen4-gdn-replay-v2b) |
| `FLAN_GDN_REPLAY_TILES` | r8 | `2=8/1/1,3=8/1/1,4=8/1/1,5=8/1/1,6=8/1/1,8=8/1/1,10=8/1/1,12=8/1/1,16=8/1/3`: the replay kernel's tile (value rows / warps / stages) from N running requests up | unset: the tile rule of vLLM's Triton port | microbenchmark [`gdn-replay-v2`](../bench/results/20261206T1747Z-qwen4-gdn-replay-v2) (`TILE` rows) |
| `FLAN_LLGEMM_MIDM_WIDTHS` | r10 | unset (`1`): split-K entries at every verify width the served schedule runs between 24 and 80 rows (24, 25, 30, 35 and 45 to 75 in steps of 5), CuTe or Triton per shape | `0`: only the 32-, 40- and 80-row entries, the r8 image's dispatch | arm `midw` against r9: [`verdict-midw-vs-r9w`](../bench/results/20261206T085640Z-qwen4-screens/verdict-midw-vs-r9w.md); microbenchmark [`gemm-widths`](../bench/results/20261207T0109Z-qwen4-gemm-widths) |
| `FLAN_SKINNY_DRAFTER` | r10 | `1`: SM120 skinny-GEMM plans for the DFlash2 drafter's `qkv_proj`, `o_proj`, `down_proj` and `fc` at 8 and 16 rows, and the boot warmup walks the drafter | `0` or unset: the r8 image's plan table and warmup; any other value fails the import, so the server does not start | arm `sdr` against r9: [`verdict-sdr-vs-r9s`](../bench/results/20261206T085640Z-qwen4-screens/verdict-sdr-vs-r9s.md); microbenchmark [`skinny-drafter`](../bench/results/20261207T033957Z-qwen4-skinny-drafter) |
| `FLAN_PCIE_AR_TUNE` | r10 | `/usr/local/share/flan-qwen4/pcie-ar-r9.json`: TP rank 0 copies this tactic table over the configuration's own tuning file before the all-reduce workspace loads it, so every boot runs the same kernel variants | empty: vLLM tunes the all-reduce at boot into a file keyed by a hash of the engine configuration, as before r10; another path: another table | not screened alone; the r10 qualify boot logs the pinned table on both ranks ([`boot-grep.txt`](../bench/results/20261207T041141Z-qwen4-r10/boot-grep.txt)) |
| `FLAN_GDN_SLOTS` | r11 | `1`: each running request reserves one speculative Gated DeltaNet state block per layer group instead of seven; every speculative-decode row, at every running-request count, runs the replay kernel on that block (the running state and a log of the drafted tokens' update terms) and rebuilds the accepted state from the log; the KV pool reported at boot grows from 2,620,023 to 3,253,048 tokens | `0` or unset: r10's allocation and paths; any other value fails the import, so the server does not start | arm `gs` against r10: [`verdict-gs-vs-r10g`](../bench/results/20261206T085640Z-qwen4-screens/verdict-gs-vs-r10g.md); protocol test [`gdn-slots-suite`](../bench/results/20261207T0438Z-qwen4-gdn-slots-suite); padded two-turn boots [`decode-state`](../bench/results/20261207T0949Z-qwen4-decode-state) |
| `FLAN_CONV1D_BLOCK_N` | r11 | `1-2:32,4-4:64,16-16:128`: the Gated DeltaNet conv update's channel tile (channels per program) by the number of sequences in the call, 256 outside the listed ranges; output bit-identical | empty or unset: 256 at every batch size, the image's launch; `lo-hi:B[,...]` with B in 16, 32, 64, 128, 256: another table; a malformed value fails the import | arm `cvb` against r10: [`verdict-cvb-vs-r10v`](../bench/results/20261206T085640Z-qwen4-screens/verdict-cvb-vs-r10v.md); microbenchmark [`conv1d`](../bench/results/20261207T0740Z-qwen4-conv1d) |
| `FLAN_GDN_REPLAY_CANARY` | r8 | unset (`0`) | `1`: replay also fills the state cells it leaves stale with NaN, so a read of one would surface as NaN; for correctness boots | canary boots in [`gdn-replay-v2`](../bench/results/20261206T1747Z-qwen4-gdn-replay-v2) and [`qwen4-r8`](../bench/results/20261206T191555Z-qwen4-r8) (`*-r8c*`) |

`FLAN_CAND_SAMPLE` needs batch-sharded sampling (`--enable-batch-sharded-sampling`, which the launcher passes for images labelled r6 or later) and tensor parallel 2; on any other step it leaves the batch-sharded sampler in charge. Steps with logprobs, structured output, penalties, logit bias or top-k above 256 always take the batch-sharded sampler.

Each switch's "other values" give back the code path of the image before the change, but an image with one switch off was not measured as a whole: the measured configuration without r11's changes is release r10 (the r10 image with this launcher), without r10's changes release r9 (the r8 image with this launcher), without r8's replay the r7 image below, and without the r7 changes the r6 image.

## Launcher settings since r9

Release r9 changed no image file, and r10 and r11 changed only the image. [`scripts/serve.sh`](../scripts/serve.sh) passes two settings that r8 did not:

| Setting | r9 to r11 | r8 | Measured |
| --- | --- | --- | --- |
| `--kv-cache-dtype` | `nvfp4`: the 10 sparse-attention (QSA) layers keep their KV in NVFP4; the indexer cache stays `fp8` (`--attention-config.indexer_kv_dtype fp8`) and the DFlash2 drafter's KV its own dtype (`"kv_cache_dtype":"auto"`). Pool 2,611,521 tokens on the r9 qualify boot, 2,620,023 on the r10 one and 3,253,048 on the r11 one (r11's state slots). Not lossless: 0.004 nats of mean KL over the fp8 boot-to-boot floor (measured on r9) | `fp8`: pool 1,730,150 tokens | r9 qualify boot [`qwen4-kvn4`](../bench/results/20261206T223157Z-qwen4-kvn4) (KL, decode agreement, KV use); screen [`verdict-kvn4-vs-r8f`](../bench/results/20261206T085640Z-qwen4-screens/verdict-kvn4-vs-r8f.md) |
| `-e HUMMING_CACHE_DIR=/root/.cache/humming` | Humming writes its compiled MoE kernels into the per-image cache mount, which persists between boots of the same image | unset: Humming writes to `~/.humming/cache`, outside the mount, so every boot compiles them again | served boots [`qwen4-r9`](../bench/results/20261207T004752Z-qwen4-r9): engine initialization 77.74 s, then 72.84 s |

To serve r8 as it was measured, set `--kv-cache-dtype fp8` in `scripts/serve.sh`; `HUMMING_CACHE_DIR` can stay. Every release before r9 was measured with `fp8` KV, so a rollback to an earlier image below needs the same change.

## Rollback images

Each stage of [`docker/Dockerfile`](../docker/Dockerfile) is the complete image of one release. Build an earlier one with its target and serve it by image ID. Started this way, the r10 image is release r10, the rollback for r11, and the r8 image is release r9:

```bash
docker build --target r10 -t qwen4-35b-a3b-dflash2:r10 docker/
QWEN4_IMAGE=$(docker image inspect -f '{{.Id}}' qwen4-35b-a3b-dflash2:r10) scripts/serve.sh
```

To run r10's code path on the r11 image without rebuilding, add `-e FLAN_GDN_SLOTS=0 -e FLAN_CONV1D_BLOCK_N=` to the `DOCKER` array of `scripts/serve.sh`. To run r9's code path on the r10 image without rebuilding, add `-e FLAN_LLGEMM_MIDM_WIDTHS=0 -e FLAN_SKINNY_DRAFTER=0 -e FLAN_PCIE_AR_TUNE=` to the `DOCKER` array of `scripts/serve.sh`. To run r7's code path on the r8 image, add `-e FLAN_GDN_REPLAY=`: the image then leaves every Gated DeltaNet step to vLLM.

The launcher reads the image's `org.opencontainers.image.version` label: for r6 and later it passes `--enable-batch-sharded-sampling` and the drafter's `"draft_lm_head_quantization":"nvfp4"`; for r5 and r4 it leaves both out, as those images were served.

| Image | Measured image ID | Built (UTC) | Served flags beyond r4's | Qualify |
| --- | --- | --- | --- | --- |
| r11 | `sha256:2418721148e2b9f8cd579eb289b8f31af5a84722f768f097c5e81a483792b5e9` | 2026-12-07 10:11 | as r6 | [`qwen4-r11`](../bench/results/20261207T101115Z-qwen4-r11) |
| r10 | `sha256:cc0dc692820bf1b593519d3900c3a9cab652e2b1262fc9cd762ae6573636da9a` | 2026-12-07 04:11 | as r6 | [`qwen4-r10`](../bench/results/20261207T041141Z-qwen4-r10) |
| r8 | `sha256:e5e167b5b8abb82dd9976d17e8eec3f3d14c5774cd0b97fb0943e821d2400e0e` | 2026-12-06 19:15 | as r6 | [`qwen4-r8`](../bench/results/20261206T191555Z-qwen4-r8) |
| r7 | `sha256:32686201a92f7f71bcb0e4d51c634d12fd6840194711f4ebeb0995010ef9e7ad` | 2026-12-06 17:17 | as r6 | [`qwen4-r7`](../bench/results/20261206T171703Z-qwen4-r7) |
| r6 | `sha256:3cb6cd0d6a445453ab14c0999c12b46f71ca7e8a732940382be5674dbeb6a0e4` | 2026-12-06 13:16 | `--enable-batch-sharded-sampling`, `draft_lm_head_quantization: nvfp4` | [`qwen4-r6`](../bench/results/20261206T131659Z-qwen4-r6) |
| r5 | `sha256:94a0fbec8d1e9bfd1b352d71cd093d20c5eccf2fdc1355ba14f234086eefeb02` | 2026-12-06 11:37 | none | [`qwen4-r5`](../bench/results/20261206T113746Z-qwen4-r5) |
| r4 | `sha256:f61542722ca981abed7a79a705e5ef81bbc45507c1afd52addbe8d813e5f0348` | 2026-12-06 01:46 | none | [`qwen4-r4`](../bench/results/20261206T014641Z-qwen4-r4) |

The IDs are those of the measured images ([bake records](../bench/results/20261207T101115Z-qwen4-r11/bake.json)); a rebuild from `docker/` gives the same files at the same paths under a different ID. A rebuild's first boot compiles its kernels into a new cache directory, since the launcher keys the cache by image ID.

Each image was qualified on its own boot with a launcher of its round, which the gate reports name. The r8 one has this launcher's flags and environment with `--kv-cache-dtype fp8` and without `HUMMING_CACHE_DIR`; the r9 qualify boot ran this launcher without `HUMMING_CACHE_DIR`, and the r10 and r11 qualify boots ran it as it is. This launcher is the one the served recipe runs, and it starts the r4 to r7 images the way the served launcher does on a rollback, choosing the two r6 options by the image's label.

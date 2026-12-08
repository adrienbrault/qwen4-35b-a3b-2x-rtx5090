<!-- SPDX-License-Identifier: MIT -->
# Rebuilding or switching checkpoints

`scripts/fetch.sh` downloads the pre-built checkpoint ([AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24](https://huggingface.co/AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24)) by default.

## Rebuild from BF16

```sh
scripts/fetch.sh base          # downloads the pinned base checkpoint
scripts/build-experts.sh       # 4/6 NVFP4 experts from BF16 (~40 min, writes 17 GiB)
scripts/build-fp8-experts.sh   # FP8 experts on layers 15-24 (~10 s/layer, writes 7.5 GiB)
```

For a standalone byte-reproducible build directly from `Qwen/Qwen4-35B-A3B` BF16 (including the FP8 n-gram table), use the MIT `recipe/` bundled in the Hugging Face checkpoint repo.

## Alternate checkpoints

- **All-NVFP4 (`r14`, 3.25M KV pool):** run `scripts/fetch.sh r14` and set `MODEL_DIR=$R14_MODEL_DIR`.
- **Min-max RTN baseline (`r13`):** run `scripts/fetch.sh base` and set `MODEL_DIR=$BASE_MODEL_DIR`.

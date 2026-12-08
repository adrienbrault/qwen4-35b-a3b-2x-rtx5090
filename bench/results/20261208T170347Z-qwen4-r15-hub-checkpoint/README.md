# Release r15's checkpoint on the Hugging Face Hub (2026-12-08)

`scripts/fetch.sh` downloads release r15's checkpoint from [`AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24`](https://huggingface.co/AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24) at revision `608c9c7f98da44cd2bca229adc175f92705977ce`. These files compare a copy of that checkpoint with the build every r15 number was measured on (`scripts/build-experts.sh`, then `scripts/build-fp8-experts.sh`), both served by the r15 launcher on image `r13` (`sha256:a2a0276c…`), boot of 2026-12-08 17:03 UTC.

| File | Content |
| --- | --- |
| `SHA256SUMS` | The checkpoint's 73-file checksum list, as downloaded from the Hub at that revision. |
| `sha256-check.txt` | The served copy matched every entry of its `SHA256SUMS`. |
| `files-measured.txt` | The served copy's files and sizes; the 73 listed files match the Hub revision's names and sizes. The Hub repository adds its model card and an `eval/` folder, which `scripts/fetch.sh` leaves out. |
| `eq-frozen-vs-p10.*`, `eq-sampled-vs-p10.*` | Top-20 logprobs of the copy (label `r14rel46p10`) against the measured build (label `r14p10`) on the frozen (1,718 positions) and BF16-sampled (23,482 positions) KL corpora: mean KL below `1e-12` nats, top-1 and top-5 agreement 100 %, mean absolute logprob difference 0. |
| `kl-r14rel46p10-vs-bf16.*`, `kl-sampled-r14rel46p10-vs-bf16.*` | The copy against the BF16 reference: mean KL 0.0178 nats frozen and 0.0376 BF16-sampled, the r15 figures. |
| `pool-r14rel46p10.txt` | KV pool at boot: 2,823,765 tokens, as on the r15 qualify boot. |

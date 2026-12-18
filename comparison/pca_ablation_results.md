# PCA-components ablation

Backbone fixed: proto32 / embed64 / depth12 / nH16 / mr75 / vanilla-gated.
Metric: R2_mean (↑) and HYPERVIEW score (↓, mean of 6 elements).
16/32/64/128 = nested whitened PCA; 430 = raw all bands.

| components | run | R2_mean | HYPERVIEW (↓) |
|---|---|---|---|
| 16 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16_C16` | 0.5233 | 0.4755 |
| 32 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5608 ★ | 0.4384 |
| 64 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16_C64` | 0.5428 | 0.4565 |
| 128 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16_C128` | 0.5430 | 0.4555 |
| 430 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16_C430` | 0.4688 | 0.5301 |

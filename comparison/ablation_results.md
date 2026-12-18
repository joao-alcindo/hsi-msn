# Ablation results (greedy coordinate descent)

Metric: R2_mean averaged across elements (B, Cu, Zn, Fe, S, Mn).
Winner of each stage (★) is frozen for subsequent stages.


## num_prototipos

| value | run | R2_mean | HYPERVIEW (↓) |
|---|---|---|---|
| 10.0 | `proto10_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5463 | 0.4530 |
| 15.0 | `proto15_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5403 | 0.4583 |
| 20.0 | `proto20_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5442 | 0.4549 |
| 32.0 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5608 ★ | 0.4384 |

## embed_dim

| value | run | R2_mean | HYPERVIEW (↓) |
|---|---|---|---|
| 32.0 | `proto32_embed32_encoder_vanilla_mr_75_depth12_nH16` | 0.5315 | 0.4673 |
| 64.0 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5608 ★ | 0.4384 |
| 128.0 | `proto32_embed128_encoder_vanilla_mr_75_depth12_nH16` | 0.5471 | 0.4519 |
| 256.0 | `proto32_embed256_encoder_vanilla_mr_75_depth12_nH16` | 0.4370 | 0.5619 |

## depth

| value | run | R2_mean | HYPERVIEW (↓) |
|---|---|---|---|
| 8.0 | `proto32_embed64_encoder_vanilla_mr_75_depth8_nH16` | 0.5411 | 0.4574 |
| 12.0 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5608 ★ | 0.4384 |

## num_heads

| value | run | R2_mean | HYPERVIEW (↓) |
|---|---|---|---|
| 4.0 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH4` | 0.5447 | 0.4545 |
| 8.0 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH8` | 0.5477 | 0.4518 |
| 16.0 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5608 ★ | 0.4384 |

## mask_ratio

| value | run | R2_mean | HYPERVIEW (↓) |
|---|---|---|---|
| 0.25 | `proto32_embed64_encoder_vanilla_mr_25_depth12_nH16` | 0.5451 | 0.4544 |
| 0.5 | `proto32_embed64_encoder_vanilla_mr_50_depth12_nH16` | 0.5441 | 0.4557 |
| 0.75 | `proto32_embed64_encoder_vanilla_mr_75_depth12_nH16` | 0.5608 ★ | 0.4384 |

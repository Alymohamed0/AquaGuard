# Historical AquaGuard AI V2 reference (recorded December 7–9, 2026)

These numbers are conversation records, not new training or evaluation results. The exact V2 source and model checkpoints were not recovered. The two recovered archived ST-GCN weights are from the earlier local codebase, and cannot be identified as the V2 weights.

| Evaluation | Historical reported result |
|---|---|
| V2 L-TOWN 2019, 7-day event matching | Precision 55.6%, recall 26.3%, F1 35.7%, 5/19, 4 false alarms |
| V2 L-TOWN localization | median 523.7 m |
| V2 synthetic test | AUC 90.91%, median localization 267.4 m |
| AquaGuard Unified, same historical window | Precision 48%, recall 63.2%, F1 54.5%, 12/19, 13 false alarms; localization median 396.8 m |
| Mass Balance + CatBoost | historical R2 0.9034; MAE 7.681 m3/h (separate earlier flow-estimation record) |
| Original 16-scenario GIS benchmark | independently reproduced 12/12, precision/recall/F1 100%; fixed-offset reconstruction +0.18 L/min, 36 false alarm zone-cases -> 0 |

Historical V2 features were described as causal diff6h, diff24h, diff72h, diff7d, spatial_grad; Focal-BCE for detection, SmoothL1(xy) + 0.5 KL for localization. The historical threshold calibration was described as 2018 H2; 2019 BattLeDIM was the real-data evaluation. These architecture and selection details are unverified without the original V2 code and checkpoints.

Historical summary also described Kentucky ky4 and ky10 unseen-network evaluation, Menofia SCADA, ablation, dropout stress tests, causal GBDT and fusion. Their exact metrics and artifacts were not recovered. The archive contains earlier ky4 and Menofia scripts, plus earlier ST-GCN training, not those precise V2 modules.

# AquaGuard AI V2 — full recovered local source and data

**Not the exact lost V2 release.** This package preserves the actual archived project (December 5) byte for byte, with the raw BattLeDIM files required by its scripts, the original 293-scenario augmentation data, real Menofia data, both archived ST-GCN checkpoints, and a separately verified original EWMA maquette. It includes the later hardware reference segregated from the historical version. No new training results have been fabricated.

## What is present
- All original archived files: app.py, src/, GIS, project README, requirements, augmentation configs, code and 293 scenario outputs, outputs, Menofia data and saved ST-GCN weights.
- BattLeDIM-master/ restored from the local original project: 2018/2019 SCADA, leak labels, L-TOWN INP and benchmark configuration.
- maquette_verified/ contains unchanged original EWMA detector and GIS; reproducible independently scored 16-scenario simulation, including +0.18 L/min constant offset reconstruction. It is not hardware validation.
- recovery/dataset_audit.json verifies 206/43/44 splits, 476 leak events, 416 pipes, no split pipe overlap or overlap with the 23 reserved pipes. Note that this original generator summary reports zero recorded sensor dropout events; this does not verify the historical 10% dropout stress experiment.
- recovery/HISTORICAL_V2_REFERENCE.md clearly labels previously reported results that could not be independently validated.

## What is NOT recovered (exact V2 scripts/weights)
train_v2_stgcn.py, eval_v2_fusion.py, train_causal_gbdt.py, train_generalizable_stgcn.py, test_unseen_network_ky10.py, rigorous_ablation_suite.py, sensor_dropout_stress_test.py, and the exact original shadow_mode_demo.py. The last one's verified maquette behavior is independently reproduced in maquette_verified/verify_original.py. The available earlier modules are not renamed to impersonate the missing V2 versions. Exact V2 architecture/weights and results cannot be recreated from a summary alone.

## Run the independently verified maquette
From the extracted root:
    cd maquette_verified
    python -m pip install -r requirements.txt
    python -B verify_original.py

## Archived research code (not newly validated end-to-end)
The archived root README lists commands for training and evaluation. Original source files and configuration were intentionally preserved. Some historical paths are hard-coded (e.g. D:/New folder (2)); adjust these to the extracted location before executing those modules. The archived requirements do not list every training dependency (notably torch and pyarrow), so use a compatible Python 3.11 environment and install missing dependencies before training. Do not confuse the old weights, results, or source with the missing V2 checkpoint.

The later_hardware_reference directory is supplementary documentation from the locally saved upgraded version, not original V2 evidence. All claimed field performance requires physical maquette testing.

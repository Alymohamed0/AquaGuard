# AquaGuard AI — Smart Water Leak Detection & Localization

Graduation Project combining **EPANET/WNTR Digital Twin** hydraulics, **Physics-Based Data Augmentation**, and **Spatio-Temporal Graph Neural Networks (ST-GCN)** for leak detection and localization.

## Project Structure
- `src/train_onset_detector.py`: Onset ST-GCN model trained on `augmentation/outputs/realistic_v2` (best 7d/24h detection F1 on 2019 blind test).
- `src/train_multiscale_localizer.py`: Multi-scale (6h + 72h) ST-GCN + Physics sensitivity re-ranking (best 6h localization median error).
- `src/final_pipeline.py`: Zero-oracle hydraulic residual pipeline & evaluation utilities.
- `src/baseline_dual_channel.py`: Dual-channel Z-score & PyTorch MLP Autoencoder baselines.
- `src/stats_and_stress_tests.py`: Wilson 95% CIs, permutation p-value, and stress tests.
- `src/build_digital_twin.py`: EPANET/WNTR nominal baseline and sensitivity matrix builder.
- `src/kentucky_benchmark.py`: External generalization test on Kentucky `ky4.inp`.
- `src/menofia_case_study.py`: Case study on Sirs El-Layan (Menofia) pumping station SCADA.
- `src/prepare_dashboard_data.py` & `app.py`: Dashboard data prep and Streamlit app.
- `augmentation/`: Physics-based L-TOWN scenario generator (`configs/realistic_v2.yaml`, `outputs/realistic_v2/`).
- `gis_maquette/`: QGIS prototype files (`Smart_Water_Maket_v2_3.gpkg`, `Smart_Water_Maquette.qgs`, `DdqxBp_styles.db`).
- `BattLeDIM-master/` & `raw_data_menofia/`: Source datasets.
- `outputs/`: Saved model weights (`onset_detector_model.pt`, `multiscale_localizer_model.pt`) and evaluation artifacts.

## Quick Start
```bash
pip install -r requirements.txt
python src/train_onset_detector.py
python src/train_multiscale_localizer.py
```

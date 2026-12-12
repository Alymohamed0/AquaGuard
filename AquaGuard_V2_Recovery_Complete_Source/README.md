# AquaGuard V2 Recovery | نتائج الماكيت

نسخة مرجعية تضم كود المشروع المسترجع ونتائج كاشف EWMA الأصلي. لم تُسترجع كل سكربتات V2 وأوزانها أو نسخة Shadow Mode الأصلية. راجع [حالة الاسترجاع](RECOVERY_STATUS.md) قبل تشغيل الكود البحثي.

| إعادة تقييم 16 سيناريو محاكاة ثابتًا | النتيجة |
|---|---:|
| حالات تسريب اكتشفها الكاشف | 12 / 12 |
| حالات سليمة صنّفها بشكل صحيح | 36 / 36 |
| Precision / Recall / F1 | 100% / 100% / 100% |

تخص النتيجة 48 حالة على مستوى المناطق بعد تصحيح قراءة تسميات السيناريو S08 متعدد المناطق. التنبؤات الأصلية لم تتغير. في تجربة انحياز ثابت بمقدار ‎+0.18 لتر/دقيقة، سجّل الكاشف غير المعاير 36 حالة إيجابية كاذبة مقابل صفر للكاشف التكيفي.

هذه محاكاة مبسّطة تختلف عن اختبارات الانجراف والانقطاع في Final. لا تصح مقارنة النسب مباشرة أو اعتبارها قياسًا لأداء الماكيت الفعلي.

[النتائج التفصيلية](maquette_verified/verification_results.json) · [توقعات السيناريوهات](maquette_verified/scenario_predictions.csv) · [إعادة الاختبار](maquette_verified/README.md) · [تدقيق البيانات](recovery/dataset_audit.json) · [النتائج التاريخية](recovery/HISTORICAL_V2_REFERENCE.md)

## الجديد · Neighborhood24

شبكة EPANET تجريبية بـ24 بيت في 3 مناطق، مع Shadow Mode لمسار Recovery ونتائج اختبار على مواسير مستبعدة من التدريب والضبط.

[نتائج الشبكة الجديدة](neighborhood24/RESULTS.md) · [GIS بنتائج الاختبار](neighborhood24/recovery_shadow/Neighborhood24_Shadow.gpkg)

[تجربة L‑TOWN المؤرشفة](L-TOWN-EXPERIMENT.md)

---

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


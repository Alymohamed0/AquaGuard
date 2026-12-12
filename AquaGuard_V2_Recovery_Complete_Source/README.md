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

## نتائج Shadow Mode على L‑TOWN

أعدنا تشغيل سجلات BattLeDIM 2019 زمنيًا. سجّل كل مسار إنذارات مرشحة في وضع المراقبة الصامتة، وطابقنا كل إنذار مع حدث واحد بحد أقصى، من بداية التسريب وحتى 24 ساعة أو نهاية الحدث، أيهما أسبق. عدد الأحداث المسجّلة 19. دي إعادة تشغيل لسجلات شبكة سبق استخدامها في المشروع.

| مسار المراقبة الصامتة | أحداث مكتشفة خلال 24 ساعة | بدايات إنذار غير مطابقة | Precision | Recall | F1 للأحداث | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| Final · كاشف المراقبة الأساسي | 8 / 19 | 149 | 5.1% | 42.1% | 9.1% | 12 ساعة و25 دقيقة |
| Final · كاشف بداية التسريب | 5 / 19 | 35 | 12.5% | 26.3% | **16.9%** | ساعتان و5 دقائق |
| V2 Recovery · النموذجان المؤرشفان | 5 / 19 | 44 | 10.2% | 26.3% | 14.7% | 3 ساعات |

كاشف بداية التسريب في Final أعطى أعلى F1 وأقل عدد إنذارات غير مطابقة في الإعادة دي. الكاشف الأساسي التقط 3 أحداث إضافية مقابل 114 بداية إنذار غير مطابقة زيادة.

**النماذج** · شغّلنا وزني ST‑GCN الأقدم الموجودين في الأرشيف. أصلحنا استخدام القراءات اللاحقة في خصائص بداية السجل وثبّتنا العتبات باستخدام النصف الثاني من 2018 قبل تقييم 2019. أوزان V2 الأصلية غير متاحة. ضبط الإعادة الحالية ونتائجها مستقلان عن سجل V2 التاريخي بنافذة 7 أيام.

**GIS** · وسيط خطأ تحديد المكان للإنذارات الخمسة المطابقة **142.8 بوحدة إحداثيات EPANET**. ملف GeoPackage يضم المواسير وحساسات الضغط والأحداث المسجّلة ومواقع الإنذارات المرشحة. افتحه في QGIS بإحداثيات الشبكة المحلية دون تعيين مرجع جغرافي مفترض.

[GIS بصيغة GeoPackage](outputs/ltown_shadow_comparison/ltown_shadow.gpkg) · [التقييم](outputs/ltown_shadow_comparison/evaluation.json) · [الإنذارات المطابَقة وغير المطابَقة](outputs/ltown_shadow_comparison/candidate_alarms.csv) · [سجل المراقبة المضغوط](outputs/ltown_shadow_comparison/recovered_replay.csv.gz) · [سياسة الإنذار المثبّتة](outputs/ltown_shadow_comparison/policy.json)

لتكرار تشغيل Recovery، استخدم بيئة Python فيها PyTorch وباقي الاعتماديات المذكورة في [حالة الاسترجاع](RECOVERY_STATUS.md). احفظ النتائج في مسار جديد.

```powershell
python src/ltown_shadow_replay.py --output outputs/ltown_shadow_rerun
```

## تقييمات L‑TOWN السابقة

الجدول يعرض نتائج كشف بداية التسريب بنفس ترتيب مجموعات الاختبار في Final. رقم BattLeDIM 2019 مأخوذ من السجل التاريخي لـV2 بنافذة مطابقة **7 أيام**.

| مجموعة الاختبار | التسريبات المكتشفة | بدايات إنذار غير مطابقة | F1 للأحداث | وسيط التأخير |
|---|---:|---:|---:|---:|
| محاكاة المشروع | غير موثّق | غير موثّق | غير موثّق | غير موثّق |
| محاكاة خارجية | غير موثّق | غير موثّق | غير موثّق | غير موثّق |
| إعادة تشغيل BattLeDIM 2019 | 5 / 19 | 4 | 35.7% | غير موثّق |

في تقييم BattLeDIM 2019 التاريخي، بلغت الدقة (Precision) **55.6%**، والاستدعاء **26.3%**، ووسيط خطأ تحديد الموقع **523.7 متر**. الأربع بدايات إنذار غير المطابقة واردة في السجل باسم الإنذارات الكاذبة.

سكربتات التقييم وأوزان V2 الأصلية لم تُسترجع. نافذة المطابقة في V2 **7 أيام** وفي Final **24 ساعة**، فالأرقام لا تقيس الأداء تحت نفس البروتوكول. [السجل التاريخي](recovery/HISTORICAL_V2_REFERENCE.md) · [حالة الاسترجاع](RECOVERY_STATUS.md)

### تقارير تحديد الموقع المحفوظة

من عمود خطأ الإحداثيات في ملفات CSV المتاحة، بلغ وسيط الخطأ **586.7 متر** في تقرير النسخة المؤرشفة و**396.8 متر** في تقرير Unified، على 19 صفًا لكل تقرير. [تقرير النسخة المؤرشفة](outputs/2019_v2_results.csv) · [تقرير Unified](outputs/unified_2019_report.csv)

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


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

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| V2 Recovery · النموذجان المؤرشفان | 5 / 19 | 44 | 10.2% | 26.3% | 14.7% | 3 ساعات |

**النماذج** · شغّلنا وزني ST‑GCN الأقدم الموجودين في الأرشيف. أصلحنا استخدام القراءات اللاحقة في خصائص بداية السجل وثبّتنا العتبات باستخدام النصف الثاني من 2018 قبل تقييم 2019. أوزان V2 الأصلية غير متاحة. ضبط الإعادة الحالية ونتائجها مستقلان عن سجل V2 التاريخي بنافذة 7 أيام.

**GIS** · وسيط خطأ تحديد المكان للإنذارات الخمسة المطابقة **142.8 بوحدة إحداثيات EPANET**. ملف GeoPackage يضم المواسير وحساسات الضغط والأحداث المسجّلة ومواقع الإنذارات المرشحة. افتحه في QGIS بإحداثيات الشبكة المحلية دون تعيين مرجع جغرافي مفترض.

[GIS بصيغة GeoPackage](outputs/ltown_shadow_comparison/ltown_shadow.gpkg) · [التقييم](outputs/ltown_shadow_comparison/evaluation.json) · [الإنذارات المطابَقة وغير المطابَقة](outputs/ltown_shadow_comparison/candidate_alarms.csv) · [سجل المراقبة المضغوط](outputs/ltown_shadow_comparison/recovered_replay.csv.gz) · [سياسة الإنذار المثبّتة](outputs/ltown_shadow_comparison/policy.json)

لتكرار تشغيل Recovery، استخدم بيئة Python فيها PyTorch وباقي الاعتماديات المذكورة في [حالة الاسترجاع](RECOVERY_STATUS.md). احفظ النتائج في مسار جديد.

```powershell
python src/ltown_shadow_replay.py --output outputs/ltown_shadow_rerun
```

## تأكيد قواعد الإنذار على مجموعة جديدة

استخدمنا أول مجموعتين، 24 سيناريو لكل مجموعة، لضبط قواعد الإنذار فقط. اختبرنا شبكة صغيرة من العتبات وعدد القراءات المتتالية وزمن الانتظار بين الإنذارات. ثبّتنا اختيار كل نسخة قبل تشغيل مجموعة التأكيد الثالثة. تتكوّن مجموعة التأكيد من **30 سيناريو × 14 يومًا**، وفيها **35 تسريبًا** على مواسير لم تظهر في مجموعتي الضبط أو سجلات التدريب المتاحة. ما أعدناش تدريب النماذج.

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| V2 Recovery · الإعداد الأصلي | 13 / 35 | 9 | 59.1% | 37.1% | 45.6% | 9 س و5 د |
| **V2 Recovery · التعديل المختار من التطوير** | **13 / 35** | **8** | **61.9%** | **37.1%** | **46.4%** | 9 س و25 د |

**V2 Recovery:** التعديل قلّل الإنذارات غير المطابقة بواحد مع نفس عدد التسريبات المكتشفة، وزوّد وسيط التأخير 20 دقيقة. هو أعلى F1 بين الإعدادات المختبرة في الدفعة دي، والتحسّن صغير وعلى شبكة محاكاة واحدة. التعديل متاح كسياسة Shadow قابلة لإعادة التجربة.

تقييم الدفعة الثالثة استخدم نفس نافذة المطابقة وحدّ التدفق. الدفعة لا تشمل تسريبات Area C بعد استبعاد المواسير اللي ظهرت في السجلات السابقة. في GIS، حقول `final_onset_selected` و`recovery_selected` بتوضح التسريبات المطابقة بعد تطبيق التعديلات. طبقة `recovery_selected_candidates` تعرض مواقع الإنذارات المرشحة لسياسة Recovery المختارة.

[تفاصيل تقييم قواعد الإنذار](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_confirmation/policy_confirmation.json) · [سجل المرشحات](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_confirmation/policy_candidates.csv) · [ملف GIS](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_confirmation/ltown_epanet_shadow.gpkg) · [تدقيق الداتا](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_confirmation/AUDIT_REPORT.json) · [بيانات EPANET ZIP](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/augmentation/outputs/ltown_epanet_shadow_confirmation.zip) · [السياسات المثبّتة](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow/frozen_policy_candidates.json)

## محاكاة EPANET ثم Shadow Mode

شغّلنا شبكة L‑TOWN من ملف `BattLeDIM-master/L-TOWN.inp` في **EPANET 2.2**. ولّدنا مجموعتين مستقلتين، كل مجموعة فيها **24 سيناريو × 14 يومًا**، بتسجيل كل **5 دقائق** من 33 حساس ضغط و3 حساسات تدفق وحساس منسوب. تشمل السيناريوهات تغيّر الطلب ومنسوب الخزان، وتسريبات مفاجئة وتدريجية وإصلاح بعضها، مع ضوضاء وانقطاعات في القراءات.

اتسجّلت نتائج Recovery بالإعدادات الأصلية في المجموعة دي، قبل استخدامها لاحقًا ضمن مجموعتي الضبط. المجموعة فيها **26 ماسورة تسريب** مستبعدة من التطوير الأول وسجلات التسريب السابقة المتاحة.

### نتيجة الاختبار الأول قبل ضبط قواعد الإنذار

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| V2 Recovery · النموذجان المؤرشفان | 12 / 27 | 11 | 52.2% | 44.4% | 48.0% | 10 س و40 د |

الـ27 تسريب تشمل 13 مفاجئًا و14 تدريجيًا. نافذة 24 ساعة تبدأ بعد بلوغ التدفق **1.5 م³/ساعة** لثلاث عينات متتالية، وتنتهي عند الإصلاح لو جه الأول. كل إنذار يطابق حدثًا واحدًا بحد أقصى. دي نتائج محاكاة على شبكة واحدة.

**تدقيق الداتا:** كل فحوصات المجموعة الثانية عدّت، و3 سيناريوهات أُعيدت محاكاتها وطلّعت نفس القراءات. متوسط الضغط في التشغيل العادي كان قريب من مرجع BattLeDIM، ومتوسط التدفق كان أعلى. راجع تقارير التدقيق وملف المقارنة لكل حساس لمعرفة حجم الفرق.

**GIS:** طبقات المواسير وحساسات الضغط والتسريبات المحاكاة جاهزة للعرض في QGIS. طبقة `recovery_selected_candidates` في ملف التأكيد بتعرض مواقع الإنذارات المرشحة بالإعداد المعدّل.

[نتائج الاختبار](https://github.com/Alymohamed0/AquaGuard/tree/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_holdout/evaluation.json) · [كل الأحداث](https://github.com/Alymohamed0/AquaGuard/tree/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_holdout/event_results.csv) · [سجل الإنذارات](https://github.com/Alymohamed0/AquaGuard/tree/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_holdout/candidate_alarms.csv) · [GIS](https://github.com/Alymohamed0/AquaGuard/tree/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_holdout/ltown_epanet_shadow.gpkg) · [مقارنة الحساسات](https://github.com/Alymohamed0/AquaGuard/tree/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_holdout/scada_quantiles.csv) · [اختيار الكاشف المثبّت](https://github.com/Alymohamed0/AquaGuard/tree/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow/frozen_selection.json)

[داتا التطوير ZIP](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/augmentation/outputs/ltown_epanet_shadow_20261212.zip) · [داتا الاختبار ZIP](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/augmentation/outputs/ltown_epanet_shadow_holdout.zip) · [تدقيق الاختبار](https://github.com/Alymohamed0/AquaGuard/tree/main/AquaGuard-Project-Final/outputs/ltown_epanet_shadow_holdout/AUDIT_REPORT.json)

## تقييمات L‑TOWN السابقة

نتيجة BattLeDIM 2019 موثّقة في السجل التاريخي لـV2 بنافذة مطابقة **7 أيام**.

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| إعادة تشغيل BattLeDIM 2019 | 5 / 19 | 4 | 55.6% | 26.3% | 35.7% | غير موثّق |

في تقييم BattLeDIM 2019 التاريخي، بلغت الدقة (Precision) **55.6%**، والاستدعاء **26.3%**، ووسيط خطأ تحديد الموقع **523.7 متر**. الأربع بدايات إنذار غير المطابقة واردة في السجل باسم الإنذارات الكاذبة.

سكربتات التقييم وأوزان V2 الأصلية لم تُسترجع. [السجل التاريخي](recovery/HISTORICAL_V2_REFERENCE.md) · [حالة الاسترجاع](RECOVERY_STATUS.md)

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


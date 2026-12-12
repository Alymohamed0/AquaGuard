# تجربة L‑TOWN المؤرشفة

## نتائج Shadow Mode على L‑TOWN

أعدنا تشغيل سجلات BattLeDIM 2019 زمنيًا. سجّل كل مسار إنذارات مرشحة في وضع المراقبة الصامتة، وطابقنا كل إنذار مع حدث واحد بحد أقصى، من بداية التسريب وحتى 24 ساعة أو نهاية الحدث، أيهما أسبق. عدد الأحداث المسجّلة 19. دي إعادة تشغيل لسجلات شبكة سبق استخدامها في المشروع.

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| Final · كاشف المراقبة الأساسي | 8 / 19 | 149 | 5.1% | 42.1% | 9.1% | 12 ساعة و25 دقيقة |
| Final · كاشف بداية التسريب | 5 / 19 | 35 | 12.5% | 26.3% | **16.9%** | ساعتان و5 دقائق |

**GIS** · حدّد الكاشف الأساسي الربع الصحيح في **4 من 8** أحداث مطابقة. افتح ملف GeoPackage في QGIS لعرض المواسير وحساسات الضغط والأحداث المسجّلة، واستخدم حقل `final_quadrant_candidates` لعرض عدد الإنذارات المرشحة في كل ربع. الملف بإحداثيات EPANET المحلية ومرجع مكاني غير معرّف.

[GIS بصيغة GeoPackage](outputs/ltown_shadow_comparison/ltown_shadow.gpkg) · [تقييم الكاشف الأساسي](outputs/ltown_shadow_comparison/evaluation.json) · [سجل المراقبة](outputs/ltown_shadow_comparison/final_replay.csv) · [الإنذارات المطابَقة وغير المطابَقة](outputs/ltown_shadow_comparison/candidate_alarms.csv) · [تقييم كاشف البداية](outputs/ltown_shadow_comparison/final_onset_evaluation.json) · [سجل إنذارات كاشف البداية](outputs/ltown_shadow_comparison/final_onset_candidates.csv)

لتكرار التشغيل، استخدم Python بالاعتماديات المذكورة في المشروع. نفّذ الأوامر من مجلد Final واحفظ النتائج في مسار جديد.

```powershell
python src/shadow_replay.py --network ltown --benchmark-2019 --output outputs/ltown_shadow_rerun/final_replay.csv
python src/ltown_inference.py --benchmark-2019 --output outputs/ltown_shadow_rerun/final_onset_raw.csv
python src/compare_ltown_shadow.py --final-root . --recovery-root ../AquaGuard_V2_Recovery_Complete_Source --output-dir outputs/ltown_shadow_rerun
```

المقيّم يقرأ سجل Recovery الناتج من أمر التشغيل الموثّق في نسخته. المسارات في المثال تفترض مجلدين متجاورين زي GitHub.

## تأكيد قواعد الإنذار على مجموعة جديدة

استخدمنا أول مجموعتين، 24 سيناريو لكل مجموعة، لضبط قواعد الإنذار فقط. اختبرنا شبكة صغيرة من العتبات وعدد القراءات المتتالية وزمن الانتظار بين الإنذارات. ثبّتنا اختيار كل نسخة قبل تشغيل مجموعة التأكيد الثالثة. تتكوّن مجموعة التأكيد من **30 سيناريو × 14 يومًا**، وفيها **35 تسريبًا** على مواسير لم تظهر في مجموعتي الضبط أو سجلات التدريب المتاحة. ما أعدناش تدريب النماذج.

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| **Final · الإعداد الأصلي** | **9 / 35** | **2** | **81.8%** | **25.7%** | **39.1%** | 5 س و30 د |
| Final · التعديل المختار من التطوير | 9 / 35 | 3 | 75.0% | 25.7% | 38.3% | 6 س و30 د |

**Final:** إعداد بداية التسريب الأصلي هو الاختيار الموصى به. التعديل ما زوّدش الكشف وأضاف إنذارًا غير مطابق في مجموعة التأكيد.

تقييم الدفعة الثالثة استخدم نفس نافذة المطابقة وحدّ التدفق. الدفعة لا تشمل تسريبات Area C بعد استبعاد المواسير اللي ظهرت في السجلات السابقة. في GIS، حقول `final_onset_selected` و`recovery_selected` بتوضح التسريبات المطابقة بعد تطبيق التعديلات. طبقة `recovery_selected_candidates` تعرض مواقع الإنذارات المرشحة لسياسة Recovery المختارة.

[تفاصيل تقييم قواعد الإنذار](outputs/ltown_epanet_shadow_confirmation/policy_confirmation.json) · [سجل المرشحات](outputs/ltown_epanet_shadow_confirmation/policy_candidates.csv) · [ملف GIS](outputs/ltown_epanet_shadow_confirmation/ltown_epanet_shadow.gpkg) · [تدقيق الداتا](outputs/ltown_epanet_shadow_confirmation/AUDIT_REPORT.json) · [بيانات EPANET ZIP](augmentation/outputs/ltown_epanet_shadow_confirmation.zip) · [السياسات المثبّتة](outputs/ltown_epanet_shadow/frozen_policy_candidates.json)

لإعادة تطبيق السياسات المثبّتة على سجل تأكيد جديد جاهز من `evaluate_epanet_shadow.py`:

```powershell
python src/tune_ltown_shadow_policies.py confirm --replay outputs/ltown_epanet_shadow_confirmation_rerun --selection outputs/ltown_epanet_shadow/frozen_policy_candidates.json
```

## محاكاة EPANET ثم Shadow Mode

شغّلنا شبكة L‑TOWN من ملف `BattLeDIM-master/L-TOWN.inp` في **EPANET 2.2**. ولّدنا مجموعتين مستقلتين، كل مجموعة فيها **24 سيناريو × 14 يومًا**، بتسجيل كل **5 دقائق** من 33 حساس ضغط و3 حساسات تدفق وحساس منسوب. تشمل السيناريوهات تغيّر الطلب ومنسوب الخزان، وتسريبات مفاجئة وتدريجية وإصلاح بعضها، مع ضوضاء وانقطاعات في القراءات.

**اختيار الكاشف:** اخترنا كاشف بداية التسريب في Final بأعلى F1 على مجموعة التطوير (**53.1%**)، وثبّتنا الاختيار وبصمات ملفات النماذج قبل اختبار المجموعة الثانية. نتائج المجموعة دي اتسجلت بالإعدادات الأصلية قبل استخدامها لاحقًا ضمن مجموعتي الضبط لمرحلة التأكيد. الاختبار فيه **26 ماسورة تسريب** بدون تداخل مع مواسير التطوير أو سجلات التسريب السابقة المتاحة.

### نتيجة الاختبار الأول قبل ضبط قواعد الإنذار

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| Final · الكاشف الأساسي | 11 / 27 | 122 | 8.3% | 40.7% | 13.8% | 5 س و25 د |
| **Final · كاشف بداية التسريب المثبّت** | **12 / 27** | **4** | **75.0%** | **44.4%** | **55.8%** | 10 س و32 د |

الـ27 تسريب تشمل 13 مفاجئًا و14 تدريجيًا. نافذة 24 ساعة تبدأ بعد بلوغ التدفق **1.5 م³/ساعة** لثلاث عينات متتالية، وتنتهي عند الإصلاح لو جه الأول. كل إنذار يطابق حدثًا واحدًا بحد أقصى. الكاشف المختار فوّت 15 من 27 حدثًا، وسجّل صفر إنذارات في 6 سيناريوهات التشغيل بدون تسريب. دي نتائج محاكاة على شبكة واحدة.

**تدقيق الداتا:** كل فحوصات المجموعة الثانية عدّت، و3 سيناريوهات أُعيدت محاكاتها وطلّعت نفس القراءات. متوسط الضغط في التشغيل العادي كان قريب من مرجع BattLeDIM، ومتوسط التدفق كان أعلى. راجع تقارير التدقيق وملف المقارنة لكل حساس لمعرفة حجم الفرق.

**GIS:** افتح GeoPackage في QGIS بإحداثيات EPANET المحلية. الطبقات تعرض المواسير وحساسات الضغط والتسريبات المحاكاة ومواقع إنذارات Recovery وأرباع إنذارات الكاشف الأساسي في Final. نقاط أرباع Final بتمثل مراكز الأرباع التقريبية.

[نتائج الاختبار](outputs/ltown_epanet_shadow_holdout/evaluation.json) · [كل الأحداث](outputs/ltown_epanet_shadow_holdout/event_results.csv) · [سجل الإنذارات](outputs/ltown_epanet_shadow_holdout/candidate_alarms.csv) · [GIS](outputs/ltown_epanet_shadow_holdout/ltown_epanet_shadow.gpkg) · [مقارنة الحساسات](outputs/ltown_epanet_shadow_holdout/scada_quantiles.csv) · [اختيار الكاشف المثبّت](outputs/ltown_epanet_shadow/frozen_selection.json)

[داتا التطوير ZIP](augmentation/outputs/ltown_epanet_shadow_20261212.zip) · [داتا الاختبار ZIP](augmentation/outputs/ltown_epanet_shadow_holdout.zip) · [تدقيق الاختبار](outputs/ltown_epanet_shadow_holdout/AUDIT_REPORT.json)

### إعادة التشغيل

من مجلد Final بعد فك الداتا في `augmentation/outputs`، استخدم بيئة المشروع مع PyTorch لنسخة Recovery. الأمر يفترض إن مجلدَي النسختين متجاورين بنفس ترتيب GitHub.

```powershell
python src/evaluate_epanet_shadow.py --dataset augmentation/outputs/ltown_epanet_shadow_holdout --recovery-root ../AquaGuard_V2_Recovery_Complete_Source --output outputs/ltown_epanet_shadow_holdout_rerun --selection outputs/ltown_epanet_shadow/frozen_selection.json
```

ملفات إعدادات إعادة المحاكاة موجودة في [augmentation/configs](augmentation/configs).

## تقييمات L‑TOWN السابقة

الجدول يعرض كشف بداية التسريب على مستوى الحدث بنافذة مطابقة **24 ساعة**. عمود الإنذارات يحسب بدايات الإنذار غير المطابقة لأحداث مسجلة.

| مجموعة الاختبار أو الكاشف | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| محاكاة المشروع | 28 / 70 | 19 | 59.6% | 40.0% | 47.9% | 6 س و40 د |
| محاكاة خارجية | 21 / 80 | 58 | 26.6% | 26.3% | 26.4% | 5 س و20 د |
| إعادة تشغيل BattLeDIM 2019 | 5 / 19 | 35 | 12.5% | 26.3% | 16.9% | 2 س و5 د |

على إعادة تشغيل 2019، كشف النموذج السابق 8 من 19 حدثًا مع 149 بداية إنذار غير مطابقة. بيانات 2019 سبق استخدامها في المشروع، فتُعرض نتيجتها كإعادة تشغيل تاريخية. [ملف تقييم كشف بداية التسريب](outputs/model_comparison/ltown_onset/evaluation.json)

في تقييم منفصل لتقدير الفاقد، سجّل نموذج المراقبة الصامتة السابق **MAE = 25.67 م³/ساعة** على إعادة تشغيل 2019. [تقرير المراقبة الصامتة وتقدير الفاقد](outputs/model_comparison/ltown_report.json)

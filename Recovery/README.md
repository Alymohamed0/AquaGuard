# AquaGuard · Recovery / Neighborhood24

كشف التسريب هنا يستخدم نموذج HistGradientBoosting مدرّب على بيانات Neighborhood24. المدخلات تشمل فرق التدفق واتجاهه وإشارات الضغط وجودة قراءات العدادات. الموديل والسياسة المثبّتة موجودين في مجلد النتائج.

## الملفات

| المطلوب | المكان |
|---|---|
| خريطة QGIS الأساسية | [Neighborhood24.gpkg](simulation/Neighborhood24.gpkg) |
| نموذج EPANET | [Neighborhood24.inp](simulation/Neighborhood24.inp) |
| داتا الحساسات | [telemetry.parquet](simulation/telemetry.parquet) |
| السيناريوهات وأحداث التسريب | [scenarios.jsonl](simulation/scenarios.jsonl) · [leaks.csv](simulation/leaks.csv) |
| تدقيق الهيدروليكا | [simulation_audit.json](simulation/simulation_audit.json) · [hydraulic_audit.csv](simulation/hydraulic_audit.csv) |
| قواعد الإنذار المثبّتة | [frozen_policy.json](results/frozen_policy.json) |
| الموديل المدرّب | [detector.joblib](results/detector.joblib) |
| نتائج Shadow Mode واختبار تعطل العدادات | [تقرير النتائج](results/README.md) · [GIS بنتائج الاختبار](results/Neighborhood24_Shadow.gpkg) |

## تشغيل النسخة

من داخل مجلد `Recovery`، استخدم Python 3.11 وبيئة افتراضية. على Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/replay.py --output runs/heldout
.\.venv\Scripts\python.exe src/replay.py --stress --output runs/meter-stress
```

إعادة التشغيل تستخدم بيانات الاختبار والسياسة المحفوظة. لإعادة توليد بيانات EPANET بنفس إعدادات السيناريوهات:

```powershell
.\.venv\Scripts\python.exe src/simulate.py --output runs/reproduced-simulation
```

## تصميم الاختبار

الشبكة فيها 52 وصلة و7 نقاط قياس ضغط. كل منطقة فيها عداد دخول و8 عدادات بيوت. الداتا فيها 96 سيناريو تدريب، و48 سيناريو تحقق لاختيار الإنذار، و48 سيناريو اختبار. مواسير التسريب مفصولة بين المجموعات. السيناريو الواحد مدته 48 ساعة، وأول 12 ساعة معايرة بدون تسريب. تشمل الحالات تسريبات مفاجئة وتدريجية ومتقطعة ومتعددة، وتشغيلًا عاديًا وغسيل شبكة.

الإنذار يطابق حدثًا واحدًا في نفس المنطقة خلال 24 ساعة من وصول التدفق إلى **0.10 م³/ساعة** أو لحد الإصلاح، أيهما أسبق. الاختبار يقيس تحديد **المنطقة**. إحداثيات GIS المحلية مرتبطة بتصميم EPANET، وطبقة أحداث التسريب تعرض نقاط المحاكاة. Shadow Mode يسجّل الإنذارات للمراجعة.


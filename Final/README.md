# AquaGuard · Final — Neighborhood24

يعتمد كشف التسريب على الفرق بين عداد دخول المنطقة ومجموع عدادات البيوت، بعد طرح انحياز المعايرة. تستلزم السياسة فرقًا مستمرًا قبل فتح إنذار، وعودة الإشارة إلى مستواها المعتاد قبل فتح إنذار جديد.

## نتائج Shadow Mode

| الاختبار | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| الاختبار المستقل | 36 / 36 | 2 | 94.7% | 100% | **97.3%** | 115 دقيقة |
| اختبار تعطل وتأخير العدادات | 36 / 36 | 3 | 92.3% | 100% | **96.0%** | 115 دقيقة |

الأرقام من محاكاة EPANET على شبكة 24 بيت. التقييم شمل 36 تسريبًا وصلت إلى 0.10 م³/ساعة على الأقل. الاختبار فيه 40 تسريبًا إجمالًا، والـ4 الأصغر موثّقة في سجل الأحداث خارج حساب F1.

اختبار التعطل أعاد تشغيل نفس الدفعة بعد تعطيل عداد 3 ساعات وتأخير عدادين بكل منطقة 5 دقائق. التقييم يقيس كشف التسريب على مستوى **المنطقة**. تفاصيل الحالات متاحة في [تقرير النتائج](results/README.md).

## خريطة المشروع

| المجلد | المحتوى |
|---|---|
| `network/` | [GIS لشبكة 24 بيت](network/Neighborhood24.gpkg) · [نموذج EPANET](network/Neighborhood24.inp) |
| `data/` | [قراءات الحساسات](data/telemetry.parquet) · [تعريف السيناريوهات](data/scenarios.jsonl) · [أحداث التسريب](data/leaks.csv) · [شرح الداتا والتقسيم](data/README.md) |
| `models/` | [سياسة الإنذار المثبّتة](models/frozen_policy.json) |
| `src/` | [توليد EPANET](src/simulate.py) · [إعادة تشغيل Shadow Mode](src/replay.py) · [التدريب والضبط](src/shadow.py) · [التحقق](src/verify.py) · [تصدير GIS](src/map_results.py) |
| `results/` | [سجل الإنذارات](results/alarm_candidates.csv) · [سجل الأحداث](results/event_results.csv) · [مقاييس الاختبار](results/evaluation.json) · [خريطة النتائج](results/Neighborhood24_Shadow.gpkg) |

## تشغيل النسخة على Windows

من داخل مجلد `Final`، استخدم Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/replay.py --output runs/heldout
.\.venv\Scripts\python.exe src/replay.py --stress --output runs/meter-stress
```

الأمرين بيستخدموا الداتا والموديل أو القاعدة المحفوظة، ويكتبوا السجلات وGIS في `runs/`. لتوليد نفس شبكة EPANET والسيناريوهات من البداية:

```powershell
.\.venv\Scripts\python.exe src/simulate.py --output runs/reproduced-simulation
```

المحاكاة تعيد إنشاء `network/` و`data/` جوه مجلد التشغيل. لتجربة التدريب والضبط في مجلدات جديدة، مرّر مجلد الداتا ومساري الخرج إلى `src/shadow.py`.

## حدود الاختبار

الشبكة فيها عداد دخول لكل منطقة وعداد خدمة لكل بيت. النتيجة تعتمد على تزامن القراءات وجودة المعايرة. التحقق الميداني والتسريب بعد عداد البيت محتاجين اختبارات مخصصة.

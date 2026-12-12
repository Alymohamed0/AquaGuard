# AquaGuard · Neighborhood100

تجربة مستقلة على شبكة مياه محاكاة بتخدم **100 بيت في 4 مناطق**. كل بيت له عقدة وخط خدمة وعداد في الـGIS. الشبكة فيها **233 ماسورة**، و4 عدادات دخول و9 نقاط قياس ضغط. طُبّقت المراقبة الصامتة على دفعة EPANET اتولّدت بعد تثبيت الموديل.

[نتائج Shadow Mode](RESULTS.md) · [خريطة QGIS](gis/Neighborhood100.gpkg) · [نموذج EPANET](gis/Neighborhood100.inp)

## مرحلتَي التجربة

| المرحلة | الداتا | استخدامها |
|---|---|---|
| التدريب والضبط | [96 سيناريو EPANET](data/development/telemetry.parquet) | 72 للتدريب و24 لاختيار سياسة الإنذار |
| Shadow Mode | [36 سيناريو EPANET جديدة](data/shadow_test/telemetry.parquet) | اختبار بالموديل المثبّت، على بذور ومواسير تسريب خارج مجموعة التطوير |

كل سيناريو يغطي 48 ساعة بتسجيل كل 5 دقايق. الحالات تشمل تشغيل طبيعي، غسيل شبكة، وتسريبات مفاجئة وتدريجية ومتقطعة ومتزامنة. أول 12 ساعة من كل سيناريو لتحديد خط أساس العدادات واستهلاك البيوت بدون تسريب. بعد كده الكاشف يقرأ الإشارات ويسجّل الإنذارات من غير تنفيذ إجراءات على الشبكة.

## مكونات التجربة

- **`gis/`** — الشبكة، البيوت، المواسير والعدادات. إحداثيات محلية بالمتر.
- **`data/development/`** و **`data/shadow_test/`** — قراءات الحساسات، وصف السيناريوهات، أحداث التسريب، وتقارير فحص الضغط واتزان التدفق.
- **`model/`** — [الموديل المدرّب](model/detector.joblib) و[سياسة الإنذار المثبّتة](model/frozen_policy.json).
- **`src/`** — [محاكاة EPANET](src/simulate.py)، [التدريب وShadow Mode](src/detector.py)، و[التحقق](src/verify.py).
- **`results/`** — بيانات التقييم وسجل Shadow وملف GIS بنتائج مطابقة الأحداث.

الكاشف يستخدم HistGradientBoosting على فرق التدفق والضغط وتوافر الحساسات. التدريب تم على مجموعة التدريب. اختيار العتبة وعدد العينات المتتالية تم على مجموعة التحقق. بصمة الموديل والسياسة محفوظة قبل توليد دفعة الاختبار. التقييم هنا على **سيناريوهات جديدة داخل نفس شبكة الـ100 بيت**.

## إعادة التشغيل على Windows

نفّذ من مجلد `Neighborhood100` باستخدام Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/verify.py --root .
```

لإعادة توليد التجربة من البداية في مجلد جديد:

```powershell
$run = 'runs/reproduction'
.\.venv\Scripts\python.exe src/simulate.py --root $run --stage development
.\.venv\Scripts\python.exe src/detector.py --root $run --stage fit
.\.venv\Scripts\python.exe src/simulate.py --root $run --stage shadow_test
.\.venv\Scripts\python.exe src/detector.py --root $run --stage shadow
.\.venv\Scripts\python.exe src/verify.py --root $run
```

# Neighborhood24 | تجربة شبكة 24 بيت

## الجديد

ده تصميم تجريبي مستقل. فيه **3 مناطق A وB وC**، كل منطقة حلقة توزيع بتخدم **8 بيوت**. الشبكة فيها **52 وصلة**، و3 عدادات دخول للمناطق، و24 عداد خدمة للبيوت، و7 نقاط قياس ضغط. مصدر المياه في EPANET بيمثل ضغط التغذية عند المدخل. القياسات بإحداثيات محلية بالمتر في QGIS.

- [خريطة QGIS](simulation/Neighborhood24.gpkg) فيها طبقات المواسير والبيوت وحساسات الضغط.
- [ملف EPANET](simulation/Neighborhood24.inp) هو التصميم الأساسي. برنامج المحاكاة يولّد لكل سيناريو أنماط طلب ويضيف نقطة التسريب في منتصف الماسورة المحددة.
- [بيانات الحساسات](simulation/telemetry.parquet)، [تعريف السيناريوهات](simulation/scenarios.jsonl)، [أحداث التسريب](simulation/leaks.csv)، [تدقيق EPANET](simulation/simulation_audit.json).

## طريقة الاختبار

حاكينا **192 سيناريو × 48 ساعة** بفاصل **5 دقائق**. الأنواع تشمل تشغيل عادي، تسريب مفاجئ، تدريجي، متقطع، تسريبين في نفس السيناريو، وغسيل شبكة بدون تسريب. الطلب يتغيّر بين البيوت وخلال اليوم، مع ضوضاء في العدادات وانقطاع قراءات وتغيّر ضغط التغذية.

| المجموعة | السيناريوهات | مواسير التوزيع المخصصة للتسريب |
|---|---:|---:|
| تدريب | 96 | 12 |
| تحقق وضبط الإنذار | 48 | 6 |
| اختبار مستقل | 48 | 6 |

مواسير التسريب مفصولة بين المجموعات. أول 12 ساعة من كل سيناريو مخصصة لضبط خط أساس العدادات بدون تسريب. السيناريوهات تحتوي **40 تسريبًا** في الاختبار، منها **36** وصل تدفقها إلى **0.10 م³/ساعة**، أي حوالي **1.67 لتر/دقيقة**. الـ4 الأصغر موثّقة في سجل الأحداث خارج حساب F1. المطابقة ضمن نفس المنطقة، من بلوغ الحد لحد الإصلاح أو 24 ساعة، أيهما أسبق. كل بداية إنذار تطابق حدثًا واحدًا على الأكثر.

## إعادة التشغيل

الأوامر من مجلد `AquaGuard-Project-Final` وبتكتب في مجلدات جديدة. حدّد مجلد نسخة Recovery عندك في متغير `$recovery`.

```powershell
python neighborhood24/simulate.py --output neighborhood24/simulation_rerun
python neighborhood24/shadow.py --data neighborhood24/simulation_rerun --final-output neighborhood24/final_rerun --recovery-output "$recovery/neighborhood24/recovery_rerun"
python neighborhood24/verify.py --data neighborhood24/simulation_rerun --final-output neighborhood24/final_rerun --recovery-output "$recovery/neighborhood24/recovery_rerun"
python neighborhood24/map_results.py --data neighborhood24/simulation_rerun --results neighborhood24/final_rerun
python neighborhood24/map_results.py --data neighborhood24/simulation_rerun --results "$recovery/neighborhood24/recovery_rerun"
```

استخدم بيئة Python المشروع فيها WNTR وscikit-learn وpyarrow وjoblib. تدقيق إعادة التشغيل أعاد إنتاج سيناريو اختبار بنفس القراءات، وفحص إن تغيير قراءات المستقبل ما يغيرش خصائص الفترات السابقة، وتحقق من مطابقات الإنذار وملفات GIS.

## حدود النتيجة

الأرقام تخص شبكة EPANET مصممة حديثًا، بفرضية إن البيت له عداد خدمة والمنطقة لها عداد دخول. المفروض نخلي العدادات متزامنة ونعاير فرقها على تشغيل موثوق. السيناريوهات بتحاكي تسريبات في مواسير التوزيع قبل عدادات البيوت. نتائج التشغيل الميداني، والتسريب بعد عداد البيت، والتعميم على شبكة مختلفة محتاجين اختبارات منفصلة. Shadow Mode يسجّل إنذارات مرشحة.

# Final | Shadow Mode لشبكة 24 بيت

الكاشف الجديد في مسار Final يعتمد على موازنة التدفق. يقيس فرق عداد دخول المنطقة ومجموع عدادات البيوت ويخصم انحياز المعايرة. قاعدة الاستمرار وتأكيد عودة الإشارة للمستوى العادي تقلّل تكرار الإنذار لنفس الحالة.

## النتائج

| الاختبار | التسريبات المكتشفة | إنذارات غير مطابقة | Precision | Recall | F1 | وسيط التأخير |
|---|---:|---:|---:|---:|---:|---:|
| الاختبار المستقل | 36 / 36 | 2 | 94.7% | 100% | **97.3%** | 115 دقيقة |
| اختبار تعطل وتأخير العدادات | 36 / 36 | 3 | 92.3% | 100% | **96.0%** | 115 دقيقة |

الـ36 تسريب تشمل **14 مفاجئًا، و15 تدريجيًا، و7 متقطعة**. الاختبار الكامل فيه **40 تسريبًا**، منها 4 أقل من حد التقييم **0.10 م³/ساعة**. صفر إنذارات في 8 سيناريوهات تشغيل بدون تسريب و8 سيناريوهات غسيل شبكة. اختبار التعطل أعاد تشغيل نفس الدفعة، مع فصل عداد 3 ساعات في كل سيناريو وتأخير عدادين في كل منطقة 5 دقائق. الأرقام من محاكاة EPANET. مستوى الدقة يخص تحديد **المنطقة** وتوقيت الإنذار. GeoPackage بيوضح مواقع التسريبات الحقيقية من المحاكاة، وحالة مطابقة إنذار كل حدث.

[ملف GIS الخاص بالنتائج](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/final_shadow/Neighborhood24_Shadow.gpkg) · [الأرقام](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/final_shadow/evaluation.json) · [كل الأحداث](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/final_shadow/event_results.csv) · [الإنذارات](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/final_shadow/alarm_candidates.csv) · [سجل Shadow](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/final_shadow/shadow_log.parquet) · [السياسة المثبّتة](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/final_shadow/frozen_policy.json) · [اختبار التعطل](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/final_shadow/stress_evaluation.json)

[تصميم الشبكة وطريقة إعادة التشغيل](https://github.com/Alymohamed0/AquaGuard/blob/main/AquaGuard-Project-Final/neighborhood24/DESIGN.md)

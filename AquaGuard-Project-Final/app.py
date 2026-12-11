"""Streamlit front end for the AquaGuard physical prototype."""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from maquette_monitor import capture_to_flow
from maquette_twin import MaquetteTwin, OUTPUT
from prototype_inference import analyze_recording, load_model

st.set_page_config(page_title="AquaGuard | Water Network", layout="wide")


@st.cache_resource
def load_twin():
    return MaquetteTwin()


@st.cache_resource
def load_prototype_model():
    return load_model()


@st.cache_data
def read_run(run_id):
    records = []
    for key in ("flow", "calibration", "truth"):
        frame = pd.read_csv(OUTPUT / f"{key}.csv")
        records.append(frame.loc[frame.run_id.eq(run_id)].drop(columns="run_id"))
    return records


def schematic(twin, status):
    nodes = twin.nodes.set_index("node_id")
    fig = go.Figure()
    shades = {"alarm": "#e25857", "watch": "#efac40", "normal": "#268a9e",
              "invalid": "#979ca6", "header": "#627289"}
    for zone, pipes in twin.pipes.groupby("zone"):
        xs, ys, labels = [], [], []
        for pipe in pipes.itertuples():
            start, end = nodes.loc[pipe.from_id], nodes.loc[pipe.to_id]
            xs.extend((start.x_m, end.x_m, None))
            ys.extend((start.y_m, end.y_m, None))
            label = f"{pipe.pipe_id} · ID {pipe.inner_diameter_mm:g} mm · {pipe.sensor_coverage}"
            labels.extend((label, label, None))
        fig.add_trace(go.Scatter(
            x=xs, y=ys, text=labels, hovertemplate="%{text}<extra></extra>",
            mode="lines", name=zone, line={"width": 4, "color": shades[status.get(zone, "header")]},
        ))
    sensor_nodes = nodes[nodes.has_flow_sensor.astype(bool)]
    fig.add_trace(go.Scatter(
        x=sensor_nodes.x_m, y=sensor_nodes.y_m, text=sensor_nodes.device_id,
        name="حساس تدفق", mode="markers", marker={"size": 9, "symbol": "square", "color": "#54c5e5"},
        hovertemplate="%{text}<extra></extra>",
    ))
    fig.update_layout(height=390, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


twin = load_twin()
st.title("AquaGuard")
st.subheader("مراقبة ماكيت شبكة المياه")
st.caption(f"{len(twin.zones)} مناطق · {len(twin.sensors)} حساسات تدفق · {len(twin.pipes)} وصلة GIS")

if not (OUTPUT / "evaluation.json").is_file():
    st.info("شغّل أولاً python src/evaluate_maquette.py لتوليد المحاكاة والتقييم.")
    st.stop()

report = json.loads((OUTPUT / "evaluation.json").read_text(encoding="utf-8"))
live_tab, results_tab, history_tab = st.tabs(["مراقبة الشبكة", "نتائج النسخة النهائية", "مقارنات التجارب"])

with live_tab:
    source = st.radio("مصدر القراءات", ["محاكاة EPANET", "رفع قراءات الماكيت"], horizontal=True)
    flow, baseline, truth = None, None, None
    if source == "محاكاة EPANET":
        manifest = pd.read_csv(OUTPUT / "run_manifest.csv")
        ids = manifest.query("split == 'test'").run_id.tolist()
        labels = twin.scenarios.set_index("scenario_id").name.to_dict()
        run = st.selectbox("سيناريو الاختبار", ids, format_func=lambda key: f"{key} · {labels[key.split('-')[0]]}")
        flow, baseline, truth = read_run(run)
    else:
        units = st.radio("صيغة CSV", ["L/min", "نبضات ESP32"], horizontal=True)
        st.caption("الأعمدة المطلوبة هي time_s و " + " و ".join(twin.sensors))
        one, two = st.columns(2)
        capture = one.file_uploader("قراءات التشغيل", type="csv")
        clean = two.file_uploader("جلسة معايرة مستقلة بدون تسريب", type="csv")
        factors = st.file_uploader("معاملات النبضات لكل لتر", type="json") if units == "نبضات ESP32" else None
        st.caption("فاصل القياس المعتمد 5 ثوانٍ.")
        if capture is not None and clean is not None and (units == "L/min" or factors is not None):
            try:
                recorded, clean_recording = pd.read_csv(capture), pd.read_csv(clean)
                if factors is not None:
                    factors_by_channel = json.load(factors)
                    recorded = capture_to_flow(recorded, twin, factors_by_channel)
                    clean_recording = capture_to_flow(clean_recording, twin, factors_by_channel)
                flow, baseline = recorded, clean_recording
            except (ValueError, KeyError, TypeError) as error:
                st.error(f"تعذّرت قراءة الملف — {error}")
    if flow is not None:
        try:
            results = analyze_recording(flow, baseline, twin, *load_prototype_model())
        except (ValueError, KeyError) as error:
            st.error(str(error))
        else:
            times = results.time_s.unique().tolist()
            alarms = results.loc[results.alarm, "time_s"]
            initial = times.index(alarms.min()) if not alarms.empty else len(times) - 1
            t = st.select_slider("زمن العرض (ثانية)", options=times, value=times[initial])
            snapshot = results.loc[results.time_s == t]
            status = {}
            text = {"alarm": "إنذار تسريب", "watch": "مراقبة مبكرة", "normal": "طبيعي", "invalid": "قراءة غير صالحة"}
            for col, reading in zip(st.columns(len(twin.zones)), snapshot.itertuples()):
                key = "invalid" if not reading.valid else "alarm" if reading.alarm else "watch" if reading.watch else "normal"
                status[reading.zone] = key
                rate = f"{reading.estimated_lpm:.2f} L/min" if reading.valid else "—"
                col.metric(f"المنطقة {reading.zone}", rate)
                loss = f" · {reading.loss_pct_of_inlet:.1f}% من التدفق الداخل" if reading.valid else ""
                outside = " · خارج مدى المعايرة" if reading.outside_commissioning_range else ""
                col.caption(text[key] + loss + outside)
            left, right = st.columns(2)
            left.plotly_chart(schematic(twin, status), width="stretch")
            selected_zone = right.selectbox("منطقة الرسم", twin.zones.zone)
            zone = results[results.zone == selected_zone].set_index("time_s")
            series = zone[["estimated_lpm"]].rename(columns={"estimated_lpm": "الفاقد المقدّر"})
            if truth is not None:
                series["الفاقد المحاكى بين الحساسين"] = truth.set_index("time_s")[f"observable_{selected_zone.lower()}_lpm"]
            right.line_chart(series, y_label="L/min")
            st.download_button("تنزيل نتائج المراقبة", results.to_csv(index=False), "zone_readings.csv", "text/csv")
    else:
        st.plotly_chart(schematic(twin, {}), width="stretch")

with results_tab:
    model_outputs = OUTPUT.parent / "model_comparison"
    final_path = model_outputs / "final_prototype" / "evaluation.json"
    rate_path = model_outputs / "final_rate" / "evaluation.json"
    finished = json.loads(final_path.read_text(encoding="utf-8"))
    chosen_rate = json.loads(rate_path.read_text(encoding="utf-8"))["test"]["hydraulic_ema"]
    labels = {"drift": "انجراف القياس", "interruption": "فقد القراءات وتأخرها"}
    st.dataframe(pd.DataFrame([
        {"الاختبار": labels[group], "الطريقة": name, "كشف في المنطقة الصحيحة": f"{m['hits']}/{m['events']}",
         "بدايات إنذار كاذبة": m["false_alarm_starts"], "وسيط التأخير (ث)": m["median_delay_s"]}
        for group, report_group in finished["tests"].items()
        for name, m in (("النظام النهائي", report_group["locked_hybrid"]), ("المعايرة المرجعية", report_group["current"]))
    ]), hide_index=True, width="stretch")
    st.metric("متوسط خطأ تقدير الفاقد في مجموعة التدفق", f"{chosen_rate['active_mae_lpm']:.3f} L/min")
    st.caption("نتائج محاكاة على نطاق الحساسين. التنبيه الأولي يظهر بعد انحراف القراءة، قبل التأكيد عند استمرار الإشارة.")
    st.download_button("تنزيل تقرير الاختبار النهائي", final_path.read_bytes(), "final_prototype_evaluation.json", "application/json")
    ltown_path = model_outputs / "ltown_onset" / "evaluation.json"
    if ltown_path.is_file():
        ltown = json.loads(ltown_path.read_text(encoding="utf-8"))["historical_2019"]
        st.subheader("إعادة تشغيل L-TOWN على بيانات 2019")
        st.dataframe(pd.DataFrame([
            {"الطريقة": label, "الأحداث المطابقة خلال 24 ساعة": f"{m['detected_within_24h']}/{m['events']}",
             "إنذارات غير مطابقة": m["unmatched_alarms"]}
            for label, m in (("كاشف بداية التسريب", ltown["onset"]), ("النموذج المرجعي", ltown["previous"]))
        ]), hide_index=True, width="stretch")
        st.caption("بيانات مرجعية استُخدمت سابقًا. هذه شبكة مستقلة عن ماكيت المشروع.")
        st.download_button("تنزيل تقرير L-TOWN", ltown_path.read_bytes(), "ltown_onset_evaluation.json", "application/json")

with history_tab:
    st.subheader("اختبار النموذج الأساسي السابق")
    test = report["test"]
    st.write(f"اختبار محاكاة مستقل حسب السيناريو · {test['runs']} جلسة · عينة كل {report['sample_step_s']} ثوانٍ.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("كشف في المنطقة الصحيحة", f"{test['detected_correct_zone']}/{test['observable_zone_events']}")
    c2.metric("إنذارات خارج التسريب المرصود", test["false_alarm_episodes"])
    c3.metric("وسيط التأخير", f"{test['median_detection_delay_s']:g} s" if test["median_detection_delay_s"] is not None else "—")
    c4.metric("متوسط خطأ تقدير الفاقد", f"{test['active_flow_mae_lpm']:.3f} L/min" if test["active_flow_mae_lpm"] is not None else "—")
    st.caption("الإنذار المبكر يلتقط انحرافًا بعد بداية التسريب وقبل تأكيده. التغطية تمتد بين حساسي كل منطقة.")
    st.download_button("تنزيل تقرير التقييم وإعدادات التقسيم", json.dumps(report, indent=2), "evaluation.json", "application/json")

    study = OUTPUT.parent / "model_comparison"
    path = study / "prototype_report.json"
    if path.is_file():
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        selection = evaluation["selected_on_validation"]["family"]
        candidate = next(row["test"] for row in evaluation["comparison"] if row["family"] == selection)
        reference = evaluation["legacy_baseline_test"]
        st.subheader("نفس اختبار المحاكاة للموديل الجديد والكاشف الحالي")
        st.caption(f"{candidate['runs']} جلسة محاكاة على GIS الماكيت · التنبيهات للتقييم")
        st.dataframe(pd.DataFrame([
            {"الطريقة": label, "الكشف في المنطقة الصحيحة": f"{m['hits']}/{m['events']}",
             "إنذارات كاذبة": m["false_alarm_starts"], "وسيط التأخير (ث)": m["median_delay_s"],
             "خطأ الفاقد (لتر/دقيقة)": round(m["flow_mae_lpm"], 3)}
            for label, m in (("الموديل المرشح", candidate), ("موازنة التدفق الحالية", reference))
        ]), hide_index=True, width="stretch")
        st.download_button("تنزيل المقارنة ونتائج السيناريوهات", path.read_bytes(), path.name, "application/json")
    field_path = study / "field_review" / "evaluation.json"
    if field_path.is_file():
        field_report = json.loads(field_path.read_text(encoding="utf-8"))
        field_test = field_report["results"]["test"]
        st.subheader("اختبار إضافي لاختلاف معايرة الحساسات")
        st.caption(f"{field_test['flow_aware']['runs']} جلسة محاكاة جديدة على الماكيت")
        labels = {"flow_aware": "موازنة بمعايرة متعددة التدفقات", "prior_boosted": "Boosted Trees السابق",
                  "current_dashboard": "موازنة التدفق الحالية"}
        st.dataframe(pd.DataFrame([
            {"الطريقة": labels[name], "الكشف في المنطقة الصحيحة": f"{m['hits']}/{m['events']}",
             "بدايات إنذار كاذبة": m["false_alarm_starts"], "وسيط التأخير (ث)": m["median_delay_s"],
             "خطأ الفاقد على العينات المشتركة (لتر/دقيقة)": round(m["flow_mae_common_active_samples_lpm"], 3)}
            for name, m in field_test.items()
        ]), hide_index=True, width="stretch")
        st.download_button("تنزيل تقرير اختبار المعايرة", field_path.read_bytes(), "field_evaluation.json", "application/json")
    research_path = study / "research_shadow" / "evaluation.json"
    if research_path.is_file():
        challenge = json.loads(research_path.read_text(encoding="utf-8"))
        st.subheader("اختبار الكاشف الزمني في مجموعتين جديدتين")
        challenge_names = {"drift": "انجراف القياس", "interruption": "فقد القراءات وتأخرها"}
        methods = {"candidate": "المرشح المثبّت", "previous_field_baseline": "المعايرة الحالية",
                   "original_boosted": "Boosted Trees السابق"}
        st.dataframe(pd.DataFrame([
            {"الاختبار": challenge_names[group], "الطريقة": label,
             "الكشف في المنطقة الصحيحة": f"{case[method]['hits']}/{case[method]['events']}",
             "بدايات إنذار كاذبة": case[method]["false_alarm_starts"],
             "وسيط التأخير (ث)": case[method]["median_delay_s"]}
            for group, case in challenge["tests"].items() for method, label in methods.items()
        ]), hide_index=True, width="stretch")
        st.download_button("تنزيل تقرير الكاشف الزمني", research_path.read_bytes(), "research_evaluation.json", "application/json")

# -*- coding: utf-8 -*-
"""Masar (مسار) — Streamlit demo: Risk + Impact, Smart Interventions, AI Advisor (RAG).

Visual language mirrors the "Physio Monitor AI" dark clinical dashboard style,
applied to MASAR: dark navy, gradient teal title, red accents, metric cards,
centered verdict card, bilingual English + Egyptian Arabic.

Risk model: XGBoost on OULAD (train 2013 / test 2014, honest AUC ~0.79), day-60 early warning.
Advisor: RAG over the real Zagazig University FCI credit-hour bylaws (2019 ed.).
Run: streamlit run streamlit_app.py
"""
import os
from pathlib import Path

import numpy as np
import joblib
import xgboost as xgb
import streamlit as st

HERE = Path(__file__).parent

os.environ.setdefault("MASAR_BYLAWS", str(HERE / "zu_fci_real_bylaws.json"))
os.environ.setdefault("MASAR_CATALOGUE", str(HERE / "zu_fci_partial_catalogue.json"))
os.environ.setdefault(
    "MASAR_NOTICE",
    "Zagazig Univ. FCI Credit-Hour Bylaws (Undergraduate, 2019 ed., zu.edu.eg). English text is an unofficial translation.",
)

st.set_page_config(page_title="MASAR | مسار", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")

EDU_LEVELS = ["A Level or Equivalent", "HE Qualification", "Lower Than A Level",
              "No Formal quals", "Post Graduate Qualification"]
AGE_BANDS = ["0-35", "35-55", "55<="]
BAND_AR = {"low": "منخفض", "moderate": "متوسط", "high": "مرتفع"}
DRIVER_AR = {
    "total_clicks": "إجمالي النقرات على المنصة", "active_days": "أيام النشاط",
    "vle_items_used": "عدد الموارد المستخدمة", "clicks_last_14d": "نقرات آخر 14 يوم",
    "assessments_submitted": "الواجبات المسلّمة", "avg_score": "متوسط الدرجات",
    "late_submissions": "التسليمات المتأخرة", "num_of_prev_attempts": "المحاولات السابقة",
    "studied_credits": "الساعات المسجلة",
}
ADVISOR_NAME = "Dr. Demo"

# ------------------------------------------------------------------ style
st.markdown("""
<style>
.masar-title {
  text-align:center; font-size:44px; font-weight:800; letter-spacing:1px;
  background: linear-gradient(90deg, #2dd4a7 0%, #14b8a6 50%, #34d399 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  margin-bottom:0px; padding-top:6px;
}
.masar-sub {text-align:center; color:#8b95b5; font-size:15px; margin-top:2px; margin-bottom:14px;}
.status-strip {
  text-align:center; margin: 6px auto 14px auto; max-width:560px;
  border:1.5px solid #2dd4a7; color:#2dd4a7; border-radius:20px;
  padding:5px 16px; font-size:13px; font-weight:600; letter-spacing:1px;
}
.metric-card {
  background:#131a2e; border:1px solid #1f2a4a; border-radius:14px;
  padding:14px 18px 12px 18px; margin-bottom:10px;
}
.metric-label {color:#8b95b5; font-size:13px; margin-bottom:2px;}
.metric-value {font-size:32px; font-weight:700; color:#ffffff; line-height:1.15;}
.pill {display:inline-block; padding:2px 12px; border-radius:11px; font-size:12px; font-weight:700; margin-top:6px;}
.pill-green {background:rgba(45,212,167,.12); color:#2dd4a7; border:1px solid #2dd4a7;}
.pill-orange {background:rgba(243,156,18,.12); color:#f39c12; border:1px solid #f39c12;}
.pill-red {background:rgba(255,75,75,.12); color:#ff4b4b; border:1px solid #ff4b4b;}
.verdict-card {
  border:2.5px solid #2dd4a7; border-radius:18px; background:#10182b;
  max-width:660px; margin:14px auto; padding:26px 20px; text-align:center;
}
.verdict-label {color:#8b95b5; letter-spacing:3px; font-size:12px; font-weight:600;}
.verdict-text {font-size:38px; font-weight:800; margin:8px 0 4px 0;}
.verdict-conf {color:#c7cee6; font-size:17px; font-weight:600; margin-bottom:6px;}
.verdict-ar {color:#2dd4a7; font-size:15px;}
.case-card {
  background:#131a2e; border:1px solid #1f2a4a; border-radius:12px;
  padding:12px 16px; margin-bottom:8px; color:#e8ecf5; font-size:14px;
}
.stTabs [data-baseweb="tab-list"] {justify-content:center; gap:18px;}
.stTabs [data-baseweb="tab"] {font-weight:700; font-size:15px;}
div[data-testid="stSidebar"] {background:#0d1425;}
.masar-note {color:#5d6785; font-size:12px; text-align:center; margin-top:18px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    from impact_engine import ImpactEngine
    from masar_interventions import InterventionService
    import masar_advisor
    from masar_advisor import Advisor

    # Prefer fastembed (ONNX, no torch): same paraphrase-multilingual-MiniLM-L12-v2
    # vectors (cos vs sbert = 1.000), ~3x lighter - fits Streamlit Cloud's 1GB RAM.
    # Falls back to sentence-transformers, then TF-IDF, if fastembed is missing.
    try:
        from fastembed import TextEmbedding

        class _FEWrapper:
            name = "fastembed:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

            def __init__(self):
                self._m = TextEmbedding("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

            def encode(self, texts, normalize_embeddings=True):
                v = np.array(list(self._m.embed(list(texts))), dtype=np.float32)
                if normalize_embeddings:
                    v = v / np.linalg.norm(v, axis=1, keepdims=True)
                return v

        _shared = _FEWrapper()

        class FastEmbedder:
            def __init__(self, texts):
                self.kind = "fastembed"
                self.m = _shared
                self.doc = _shared.encode(texts)
                self.name = _shared.name

            def scores(self, q):
                return self.doc @ self.m.encode([q], normalize_embeddings=True)[0]

        masar_advisor.Embedder = FastEmbedder
    except Exception:
        pass  # sentence-transformers / TF-IDF fallback inside masar_advisor

    art = joblib.load(HERE / "risk_model_xgb.pkl")
    engine = ImpactEngine.from_file(HERE / "study_plan.json")
    advisor = Advisor(os.environ["MASAR_BYLAWS"], os.environ["MASAR_CATALOGUE"])
    service = InterventionService(advisors={ADVISOR_NAME})
    return art, engine, advisor, service


ART, ENGINE, ADVISOR, SERVICE = load_artifacts()
MODEL, FEATURES, THRESHOLD = ART["model"], ART["features"], ART["threshold"]

if "last_record" not in st.session_state:
    st.session_state.last_record = {}   # (student_id, course) -> adapter record
if "chat" not in st.session_state:
    st.session_state.chat = []          # [{"role": "user"/"assistant", "content": str}]


def score_student(student_id, edu, age, prev_attempts, credits, total_clicks,
                  active_days, vle_items, clicks14, subs, avg, late, course):
    import masar_adapter

    row = {f: 0.0 for f in FEATURES}
    row.update({"total_clicks": float(total_clicks), "active_days": float(active_days),
                "vle_items_used": float(vle_items), "clicks_last_14d": float(clicks14),
                "assessments_submitted": float(subs), "avg_score": float(avg),
                "late_submissions": float(late), "num_of_prev_attempts": float(prev_attempts),
                "studied_credits": float(credits)})
    edu_col = "highest_education_" + edu.replace(" ", "_")
    age_col = "age_band_" + age.replace("<=", "le_")
    if edu_col in row:
        row[edu_col] = 1.0
    if age_col in row:
        row[age_col] = 1.0
    X = np.array([[row[f] for f in FEATURES]])
    proba = float(MODEL.predict_proba(X)[0, 1])
    dm = xgb.DMatrix(X, feature_names=FEATURES)
    contrib = MODEL.get_booster().predict(dm, pred_contribs=True)[0, :-1]
    top = np.argsort(-np.abs(contrib))[:3]

    a = ENGINE.assess(course, proba)
    rec = {"id_student": student_id or "DEMO-1", "code_module": course,
           "probability": a["probability"], "severity": a["severity"],
           "priority": a["final_risk"], "band": a["band"]}
    for k, j in enumerate(top, 1):
        rec[f"driver{k}"] = FEATURES[j]
        rec[f"driver{k}_value"] = float(X[0, j])
        rec[f"driver{k}_shap"] = round(float(contrib[j]), 4)
        rec[f"driver{k}_direction"] = "increases_risk" if contrib[j] > 0 else "decreases_risk"
    iv_record = masar_adapter.to_intervention_record(rec, impact_engine=ENGINE)
    st.session_state.last_record[(rec["id_student"], course)] = iv_record
    new_cases = SERVICE.propose(iv_record)
    return rec, a, top, contrib, X, new_cases


def pill(text, color):
    return f'<span class="pill pill-{color}">{text}</span>'


def metric_card(col, label, value, pill_html=""):
    col.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>{pill_html}</div>',
        unsafe_allow_html=True)


def build_pdf(title, lines):
    """Small English-only PDF (Helvetica core font) via fpdf2; None if unavailable."""
    try:
        from fpdf import FPDF
    except Exception:
        return None
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, "Generated by MASAR demo - Zagazig Univ. FCI project", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for ln in lines:
        pdf.set_font("Helvetica", "", 10)
        safe = str(ln).encode("latin-1", "replace").decode("latin-1")  # core font is Latin-1
        pdf.multi_cell(0, 6, safe, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🎓 MASAR | مسار")
    sid = st.text_input("كود الطالب | Student ID", "DEMO-1")
    course = st.selectbox("المادة (خطة تجريبية OULAD) | Course (demo plan)",
                          sorted(ENGINE.courses.keys()), index=len(ENGINE.courses) - 1)
    edu = st.selectbox("المؤهل | Education", EDU_LEVELS)
    age = st.selectbox("السن | Age band", AGE_BANDS)
    st.divider()
    st.markdown("### 📡 النموذج | Model")
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">XGBoost · OULAD day-60 early warning</div>'
        f'<div class="metric-value" style="font-size:24px;">AUC ≈ {ART["metrics"]["auc"]:.2f}</div>'
        f'{pill("honest split: train 2013 / test 2014", "green")}</div>',
        unsafe_allow_html=True)
    st.caption(f"حد الإنذار | flagging threshold: {THRESHOLD:.2f}")
    st.caption("المستشار يجاوب من اللائحة الحقيقية فقط | Advisor answers only from the real bylaws.")

# ------------------------------------------------------------------ header
st.markdown('<div class="masar-title">MASAR — Student Success Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="masar-sub">مسار — منصة الإنذار المبكر والتدخل الذكي للتعثر الدراسي | Zagazig Univ. FCI</div>',
            unsafe_allow_html=True)
st.markdown('<div class="status-strip">● LIVE DEMO — REAL MODEL · REAL BYLAWS · REAL AUDIT CHAIN</div>',
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📊 تقييم الخطر | Risk & Impact",
                                  "🎯 التدخلات | Interventions",
                                  "🤖 المستشار | AI Advisor",
                                  "📈 تحليلات النموذج | Model Analytics"])

# ------------------------------------------------------------------ tab 1
with tab1:
    st.markdown("### 🧪 اختبار يدوي لبيانات الطالب | Manual Student Parameter Testing")
    st.caption("ظبط مؤشرات الطالب واضغط احسب | Tune the student's indicators and press Score. "
               "بيانات الهوية في الشريط الجانبي | Identity fields live in the sidebar.")
    s1, s2 = st.columns(2)
    with s1:
        avg = st.slider("متوسط الدرجات حتى الآن | Avg score so far", 0, 100, 55)
        late = st.slider("تسليمات متأخرة | Late submissions", 0, 6, 1)
        subs = st.slider("واجبات مسلّمة | Assessments submitted", 0, 8, 2)
        prev = st.slider("محاولات سابقة | Previous attempts", 0, 3, 0)
    with s2:
        clicks = st.slider("إجمالي النقرات | Total clicks", 0, 4000, 400, 10)
        clicks14 = st.slider("نقرات آخر 14 يوم | Clicks last 14 days", 0, 500, 20, 5)
        days = st.slider("أيام نشطة | Active days", 0, 60, 10)
        credits = st.slider("الساعات المسجلة | Studied credits", 30, 240, 120, 30)
    items = st.slider("موارد مستخدمة | VLE items used", 0, 100, 15)

    if st.button("احسب الخطر | Score", type="primary", use_container_width=True):
        try:
            rec, a, top, contrib, X, new_cases = score_student(
                sid, edu, age, prev, credits, clicks, days, items, clicks14, subs, avg, late, course)
            st.markdown(f"### نتيجة التقييم | Assessment for {rec['id_student']} — {course}")
            p = a["probability"]
            above = p >= THRESHOLD
            band = a["band"]
            pill_prob = pill("⚠️ فوق حد الإنذار | ABOVE THRESHOLD" if above
                             else "✅ تحت حد الإنذار | BELOW THRESHOLD",
                             "red" if above else "green")
            pill_band = pill(f"الدرجة: {BAND_AR[band]} | {band.upper()}",
                             {"low": "green", "moderate": "orange", "high": "red"}[band])
            m1, m2, m3, m4 = st.columns(4)
            metric_card(m1, "احتمالية الرسوب | Failure probability", f"{p:.1%}", pill_prob)
            metric_card(m2, "جسامة الأثر | Impact severity", f"{a['severity']:.2f}")
            metric_card(m3, "الخطر النهائي | Final risk", f"{a['final_risk']:.3f}", pill_band)
            metric_card(m4, "تدخلات مقترحة | Suggested interventions", str(len(new_cases)),
                        pill("راجع تبويب التدخلات" if new_cases else "لا جديد",
                             "orange" if new_cases else "green"))

            v_color, v_en, v_ar = {
                "high":   ("#ff4b4b", "HIGH RISK", "⚠️ الطالب معرض لخطر الرسوب — التدخل مطلوب دلوقتي"),
                "moderate": ("#f39c12", "MODERATE RISK", "⚠️ الطالب محتاج متابعة وتدخل خفيف"),
                "low":    ("#2dd4a7", "ON TRACK", "✅ المؤشرات كويسة — الطالب على المسار السليم"),
            }[band]
            st.markdown(
                f'<div class="verdict-card" style="border-color:{v_color};">'
                f'<div class="verdict-label">LIVE AI RISK ASSESSMENT | التقييم اللحظي</div>'
                f'<div class="verdict-text" style="color:{v_color};">{v_en}</div>'
                f'<div class="verdict-conf">Failure probability | احتمالية الرسوب: {p:.1%}</div>'
                f'<div class="verdict-ar">{v_ar}</div></div>',
                unsafe_allow_html=True)

            st.caption(f"جسامة الأثر | Impact severity: {a['severity']:.2f}"
                       f"  (مواد معتمدة عليه: {len(a['reasons']['blocked_courses'])},"
                       f"  يُطرح مرة في السنة: {'نعم' if a['reasons']['offered_once_a_year'] else 'لا'},"
                       f"  سنة نهائية: {'نعم' if a['reasons']['final_year'] else 'لا'})")
            st.markdown(f"**الإجراء المقترح | Recommended action:** {a['recommended_action']}")
            st.markdown("**أهم العوامل | Top drivers (SHAP):**")
            for k, j in enumerate(top, 1):
                name = FEATURES[j]
                arrow = "🔺 يزيد الخطر" if contrib[j] > 0 else "🔻 يقلل الخطر"
                st.markdown(f"{k}. {DRIVER_AR.get(name, name)} = {X[0, j]:g}  ({arrow}, {contrib[j]:+.3f})")
            if new_cases:
                st.success(f"التدخلات المقترحة | Suggested interventions ({len(new_cases)}): "
                           + ", ".join(new_cases) + " — راجعها في تبويب التدخلات | see the Interventions tab")
            else:
                st.info("لا توجد تدخلات جديدة (خطر منخفض أو لا قاعدة تنطبق) | No new interventions.")

            pdf = build_pdf(f"MASAR Student Risk Report - {rec['id_student']}", [
                f"Student: {rec['id_student']}    Course: {course}",
                f"Failure probability: {p:.1%} (threshold {THRESHOLD:.2f})",
                f"Impact severity: {a['severity']:.2f}    Final risk: {a['final_risk']:.3f}    Band: {band}",
                f"Recommended action: {a['recommended_action']}",
                "Top SHAP drivers: " + ", ".join(
                    f"{FEATURES[j]}={X[0, j]:g} ({contrib[j]:+.3f})" for j in top),
                f"Suggested interventions: {', '.join(new_cases) if new_cases else 'none'}",
            ])
            if pdf:
                st.download_button("📄 تحميل تقرير الطالب PDF | Download Student Risk Report (PDF)",
                                   data=pdf, file_name=f"masar_report_{rec['id_student']}.pdf",
                                   mime="application/pdf")
        except Exception as e:
            st.error(f"خطأ | Error: {type(e).__name__}: {e}")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.markdown("### 🎯 دورة حياة التدخلات | Intervention Lifecycle")
    st.caption("كل تدخل يحتاج اعتماد المرشد | Every action needs advisor approval. "
               "جرّب: احسب خطر طالب ضعيف، اعتمد التدخل، حسّن بياناته وأعد الحساب، ثم اعمل متابعة.")
    if st.button("تحديث | Refresh"):
        pass
    cases = list(SERVICE.cases.values())
    if not cases:
        st.info("لا توجد حالات بعد — احسب خطر طالب في التبويب الأول | No cases yet — score a student in the first tab.")
    else:
        for c in cases:
            line = (f"**{c['id']}** — طالب {c['student_id']} / {c['course_code']} — {c['rule']} ({c['priority_label']})<br>"
                    f"الإجراء | Action: {c['action']}  |  الحالة | Status: **{c['status']}**")
            if c.get("delta") is not None:
                line += f"  |  متابعة: {c['priority_before']:.3f} → {c['priority_after']:.3f} ({c['verdict']})"
            if c.get("reject_reason"):
                line += f"  |  سبب الرفض: {c['reject_reason']}"
            st.markdown(f'<div class="case-card">{line}</div>', unsafe_allow_html=True)
        st.divider()
        case_id = st.selectbox("اختر حالة | Pick a case", [c["id"] for c in cases])
        reason = st.text_input("سبب الرفض (إلزامي عند الرفض) | Dismissal reason (required for dismiss)")
        b1, b2, b3, b4, b5 = st.columns(5)
        try:
            if b1.button("✅ اعتماد | Approve"):
                SERVICE.approve(case_id, ADVISOR_NAME)
                st.success(f"{case_id} اعتُمد — المتابعة بعد 7 أيام | approved, follow-up in 7 days.")
            if b2.button("🚫 رفض | Dismiss"):
                SERVICE.reject(case_id, ADVISOR_NAME, reason or "")
                st.warning(f"{case_id} رُفض | dismissed.")
            if b3.button("▶️ بدء | Start"):
                SERVICE.start(case_id, ADVISOR_NAME)
                st.info(f"{case_id} بدأ التنفيذ | in progress.")
            if b4.button("🔁 متابعة | Follow-up"):
                c = SERVICE.cases[case_id]
                key = (c["student_id"], c["course_code"])
                if key not in st.session_state.last_record:
                    st.error(f"أعد حساب الخطر للطالب {key[0]} في {key[1]} من التبويب الأول أولاً "
                             f"| Re-score this student in the Risk tab first.")
                else:
                    out = SERVICE.follow_up(case_id, ADVISOR_NAME, st.session_state.last_record[key])
                    st.success(f"الخطر {out['priority_before']:.3f} → {out['priority_after']:.3f} — {out['verdict']}"
                               + (f"  |  💡 اقتراح إغلاق: {out['close_suggestion']}" if out.get("close_suggestion") else ""))
            if b5.button("✔️ إغلاق | Close"):
                SERVICE.close(case_id, ADVISOR_NAME, "demo close")
                st.success(f"{case_id} أُغلق | closed.")
        except Exception as e:
            st.error(f"⛔ {e}")

        pdf = build_pdf("MASAR Intervention Log", [
            f"{c['id']} | student {c['student_id']} | {c['course_code']} | {c['rule']} | "
            f"action: {c['action']} | status: {c['status']}" for c in cases])
        if pdf:
            st.download_button("📄 تحميل سجل التدخلات PDF | Download Intervention Log (PDF)",
                               data=pdf, file_name="masar_interventions.pdf", mime="application/pdf")

    st.divider()
    if st.button("سجل المراجعة | Show audit log"):
        ok = SERVICE.log.verify()
        st.markdown(f"سلامة السجل (hash-chain) | integrity: {'✅ سليم | OK' if ok else '❌ مكسور | BROKEN'}")
        for e in SERVICE.log.entries:
            st.markdown(f"#{e['seq']} `[{e['ts']}]` **{e['actor']}** — {e['event']} — {e['case_id']}  `{e['hash']}`")

# ------------------------------------------------------------------ tab 3
with tab3:
    st.markdown("### 🤖 المستشار الأكاديمي | AI Bylaws Advisor")
    st.caption("اسأل عربي أو إنجليزي عن اللائحة: الساعات المسموحة، المتطلبات السابقة، الحرمان من الغياب، "
               "الإعادة، الإنذار الأكاديمي، التخرج. الأسئلة اللي مش من اللائحة بيترفض.  \n"
               "Ask about the bylaws in Arabic or English; out-of-scope questions are refused.")
    st.markdown("جرّب | Try: _لو رسبت في HU100 إيه اللي هيحصل؟_ · _ما هو الحد الأقصى للساعات؟_ · "
                "_What are the graduation requirements?_ · _مين عميد الكلية؟_")
    _emb_name = getattr(ADVISOR, "embedder_name", None) or getattr(getattr(ADVISOR, "emb", None), "name", "unknown")
    st.caption(f"Retrieval model: {_emb_name}"
               + ("  ·  ⚠️ fallback mode" if "fallback" in str(_emb_name) else ""))
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("اكتب سؤالك | Type your question")
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        from masar_advisor import render as render_answer
        r = ADVISOR.ask(q)
        out = render_answer(r)
        out += f"\n\n_نوع الإجابة: {r['type']}_"
        if r.get("score") is not None:
            out += f" — _درجة الاسترجاع: {r['score']}_"
        if r.get("also_related"):
            out += f"  \n_مواد مرتبطة: {', '.join(r['also_related'])}_"
        st.session_state.chat.append({"role": "assistant", "content": out})
        with st.chat_message("assistant"):
            st.markdown(out)

# ------------------------------------------------------------------ tab 4
with tab4:
    st.markdown("### 📈 تحليلات النموذج والخطة | Model & Plan Analytics")
    a1, a2, a3, a4 = st.columns(4)
    metric_card(a1, "دقة النموذج (AUC, دفعة 2014) | Model AUC", f"{ART['metrics']['auc']:.3f}")
    metric_card(a2, "حد الإنذار | Flagging threshold", f"{THRESHOLD:.2f}")
    metric_card(a3, "خصائص النموذج | Model features", str(len(FEATURES)))
    metric_card(a4, "مواد الخطة التجريبية | Courses in demo plan", str(len(ENGINE.courses)))

    st.markdown("**أهمية الخصائص (gain) | Feature importance:**")
    imp = MODEL.get_booster().get_score(importance_type="gain")
    imp_sorted = sorted(imp.items(), key=lambda kv: -kv[1])[:12]
    import pandas as pd
    df = pd.DataFrame({
        "الخاصية | feature": [DRIVER_AR.get(k, k) for k, _ in imp_sorted],
        "gain": [v for _, v in imp_sorted],
    }).set_index("الخاصية | feature")
    st.bar_chart(df)

    st.caption("النموذج متدرب على OULAD (جامعة بريطانية مفتوحة) بفصل زمني أمين: تدريب 2013، اختبار 2014. "
               "خطة المواد AAA–GGG توضيحية لأغراض العرض. | Trained on OULAD with an honest temporal split; "
               "the AAA–GGG study plan is illustrative.")

st.markdown(f'<div class="masar-note">{os.environ["MASAR_NOTICE"]}</div>', unsafe_allow_html=True)

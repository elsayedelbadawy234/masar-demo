# -*- coding: utf-8 -*-
"""Masar (مسار) — Streamlit demo: Risk + Impact, Smart Interventions, AI Advisor (RAG).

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

st.set_page_config(page_title="Masar Demo | مسار", page_icon="🎓", layout="wide")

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


# ---------------------------------------------------------------- header
st.title("مسار | Masar — العرض التجريبي الحي | Live Demo")
st.markdown(f"""
ثلاث منظومات شغالة على بيانات حقيقية | Three working modules on real data:

1. **تقييم الخطر | Risk & Impact** — XGBoost على OULAD (إنذار مبكر عند اليوم 60، AUC ≈ {ART['metrics']['auc']:.2f} على دفعة 2014) + محرك الجسامة الأكاديمية.
2. **التدخلات الذكية | Smart Interventions** — اقتراح → اعتماد المرشد → متابعة → سجل مراجعة hash-chained. مفيش إجراء بيتطبق لوحده.
3. **المستشار الأكاديمي | AI Advisor** — RAG يجاوب من لائحة كلية حاسبات ومعلومات جامعة الزقازيق الحقيقية (نظام الساعات المعتمدة، إصدار 2019) ويرفض اللي مش في اللائحة.

_Risk model: day-60 early warning, AUC ≈ {ART['metrics']['auc']:.2f} on unseen 2014. Advisor answers only from the real ZU FCI bylaws and refuses otherwise._
""")

tab1, tab2, tab3 = st.tabs(["1️⃣ تقييم الخطر | Risk & Impact",
                            "2️⃣ التدخلات | Interventions",
                            "3️⃣ المستشار | AI Advisor"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.markdown("جرّب طالب: املا البيانات واضغط **احسب** | Fill in a student and press **Score**.")
    c1, c2, c3, c4 = st.columns(4)
    sid = c1.text_input("كود الطالب | Student ID", "DEMO-1")
    course = c2.selectbox("المادة (خطة تجريبية OULAD) | Course (demo plan)",
                          sorted(ENGINE.courses.keys()), index=len(ENGINE.courses) - 1)
    edu = c3.selectbox("المؤهل | Education", EDU_LEVELS)
    age = c4.selectbox("السن | Age band", AGE_BANDS)
    c1, c2, c3, c4 = st.columns(4)
    prev = c1.slider("محاولات سابقة | Previous attempts", 0, 3, 0)
    credits = c2.slider("الساعات المسجلة | Studied credits", 30, 240, 120, 30)
    avg = c3.slider("متوسط الدرجات حتى الآن | Avg score so far", 0, 100, 55)
    late = c4.slider("تسليمات متأخرة | Late submissions", 0, 6, 1)
    c1, c2, c3, c4 = st.columns(4)
    subs = c1.slider("واجبات مسلّمة | Assessments submitted", 0, 8, 2)
    clicks = c2.slider("إجمالي النقرات | Total clicks", 0, 4000, 400, 10)
    clicks14 = c3.slider("نقرات آخر 14 يوم | Clicks last 14 days", 0, 500, 20, 5)
    days = c4.slider("أيام نشطة | Active days", 0, 60, 10)
    items = st.slider("موارد مستخدمة | VLE items used", 0, 100, 15)

    if st.button("احسب الخطر | Score", type="primary"):
        try:
            rec, a, top, contrib, X, new_cases = score_student(
                sid, edu, age, prev, credits, clicks, days, items, clicks14, subs, avg, late, course)
            st.markdown(f"### نتيجة التقييم | Assessment for {rec['id_student']} — {course}")
            p = a["probability"]
            st.markdown(
                f"- احتمالية الرسوب | Failure probability: **{p:.1%}**"
                + ("  ⚠️ فوق حد الإنذار | above the flagging threshold" if p >= THRESHOLD
                   else "  ✅ تحت حد الإنذار | below the flagging threshold"))
            st.markdown(
                f"- جسامة الأثر | Impact severity: **{a['severity']:.2f}**"
                f"  (مواد معتمدة عليه: {len(a['reasons']['blocked_courses'])},"
                f"  يُطرح مرة في السنة: {'نعم' if a['reasons']['offered_once_a_year'] else 'لا'},"
                f"  سنة نهائية: {'نعم' if a['reasons']['final_year'] else 'لا'})")
            st.markdown(f"- الخطر النهائي | Final risk: **{a['final_risk']:.3f}** → "
                        f"درجة: **{BAND_AR[a['band']]} ({a['band']})**")
            st.markdown(f"- الإجراء المقترح | Recommended action: {a['recommended_action']}")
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
        except Exception as e:
            st.error(f"خطأ | Error: {type(e).__name__}: {e}")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.markdown("كل تدخل يحتاج اعتماد المرشد | Every action needs advisor approval. "
                "جرّب: احسب خطر طالب ضعيف، اعتمد التدخل، حسّن بياناته وأعد الحساب، ثم اعمل متابعة.")
    if st.button("تحديث | Refresh"):
        pass
    cases = list(SERVICE.cases.values())
    if not cases:
        st.info("لا توجد حالات بعد — احسب خطر طالب في التبويب الأول | No cases yet — score a student in the first tab.")
    else:
        for c in cases:
            line = (f"**{c['id']}** — طالب {c['student_id']} / {c['course_code']} — {c['rule']} ({c['priority_label']})  \n"
                    f"الإجراء | Action: {c['action']}  |  الحالة | Status: **{c['status']}**")
            if c.get("delta") is not None:
                line += f"  |  متابعة: {c['priority_before']:.3f} → {c['priority_after']:.3f} ({c['verdict']})"
            if c.get("reject_reason"):
                line += f"  |  سبب الرفض: {c['reject_reason']}"
            st.markdown(line)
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

    st.divider()
    if st.button("سجل المراجعة | Show audit log"):
        ok = SERVICE.log.verify()
        st.markdown(f"سلامة السجل (hash-chain) | integrity: {'✅ سليم | OK' if ok else '❌ مكسور | BROKEN'}")
        for e in SERVICE.log.entries:
            st.markdown(f"#{e['seq']} `[{e['ts']}]` **{e['actor']}** — {e['event']} — {e['case_id']}  `{e['hash']}`")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.markdown("اسأل عربي أو إنجليزي عن اللائحة: الساعات المسموحة، المتطلبات السابقة، الحرمان من الغياب، "
                "الإعادة، الإنذار الأكاديمي، التخرج. الأسئلة اللي مش من اللائحة بيترفض.  \n"
                "Ask about the bylaws in Arabic or English; out-of-scope questions are refused.")
    st.markdown("جرّب | Try: _لو رسبت في HU100 إيه اللي هيحصل؟_ · _ما هو الحد الأقصى للساعات؟_ · "
                "_What are the graduation requirements?_ · _مين عميد الكلية؟_")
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

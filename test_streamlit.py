# Programmatic test of streamlit_app.py via streamlit.testing.v1.AppTest
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("/tmp/masar_space/streamlit_app.py", default_timeout=120)
at.run()
assert not at.exception, f"exception on load: {at.exception}"
print("LOAD OK; tabs:", len(at.tabs))


def set_slider(label_part, value):
    s = [x for x in at.slider if label_part in x.label][0]
    s.set_value(value)


def click_button(label_part):
    b = [x for x in at.button if label_part in x.label][0]
    b.click().run()
    assert not at.exception, f"exception after {label_part}: {at.exception}"


def md():
    return "\n".join(m.value for m in at.markdown)


# --- tab 1: score a WEAK student
set_slider("Avg score", 25)
set_slider("Late submissions", 4)
set_slider("Assessments submitted", 1)
set_slider("Total clicks", 50)
set_slider("Clicks last 14 days", 0)
set_slider("Active days", 2)
set_slider("Previous attempts", 2)
at.run()
click_button("Score")
m = md()
assert "نتيجة التقييم" in m and "احتمالية الرسوب" in m
print("SCORE OK:", [l for l in m.splitlines() if "احتمالية" in l][0][:60])
succ = "\n".join(s.value for s in at.success)
assert "IV-" in succ, f"no interventions proposed: {succ}"
print("PROPOSE OK:", succ[:80])

# --- tab 2: approve -> improve student -> follow up
click_button("اعتماد")
assert "اعتُمد" in "\n".join(s.value for s in at.success)
print("APPROVE OK")

set_slider("Avg score", 70)
set_slider("Late submissions", 0)
set_slider("Assessments submitted", 4)
set_slider("Total clicks", 900)
set_slider("Clicks last 14 days", 80)
set_slider("Active days", 25)
at.run()
click_button("Score")
click_button("متابعة")
succ = "\n".join(s.value for s in at.success)
assert "→" in succ and ("improved" in succ or "unchanged" in succ or "worse" in succ), succ
print("FOLLOWUP OK:", succ[:90])

click_button("سجل المراجعة")
m = md()
assert "✅ سليم" in m or "OK" in m
assert "approved" in m and "follow_up_check" in m
print("AUDIT OK")

# --- tab 3: advisor chat
ci = list(at.chat_input)
assert ci, "no chat input"
ci[0].set_value("What are the graduation requirements?").run()
assert not at.exception, f"exception on chat: {at.exception}"
m = md()
assert "138" in m and "Art. 15" in m, "advisor answer missing"
print("ADVISOR OK")

list(at.chat_input)[0].set_value("مين عميد الكلية؟").run()
assert not at.exception
assert "شؤون الطلاب" in md(), "refusal missing"
print("REFUSAL OK")
print("ALL STREAMLIT TESTS PASSED")

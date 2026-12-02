"""Runs the advisor on the REAL Zagazig FCI bylaws and writes a transcript."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["MASAR_BYLAWS"] = os.path.join(HERE, "zu_fci_real_bylaws.json")
os.environ["MASAR_CATALOGUE"] = os.path.join(HERE, "zu_fci_partial_catalogue.json")
os.environ["MASAR_LEX_BONUS"] = "0.06"
os.environ["MASAR_NOTICE"] = "Real ZU FCI credit-hour bylaws (2019), see source_url in the JSON."
from masar_advisor import Advisor, render, CORPUS_NOTICE

CASES = [
 ("What are the prerequisites of HU101?", "prerequisite_check", "Art. 6"),
 ("Can I register for HU101 before passing HU100?", "prerequisite_check", "Art. 6"),
 ("إيه متطلبات مادة HU101؟", "prerequisite_check", "Art. 6"),
 ("What happens if I fail HU100?", "what_if_fail", "Art. 13"),
 ("لو رسبت في HU100 هيحصل إيه؟", "what_if_fail", "Art. 13"),
 ("How many credit hours can I register per semester?", "bylaw_lookup", "Art. 6"),
 ("أقصى عدد ساعات أسجلها في الترم؟", "bylaw_lookup", "Art. 6"),
 ("What is the absence limit before I am barred from the exam?", "bylaw_lookup", "Art. 8"),
 ("أقصى نسبة غياب مسموحة إيه؟", "bylaw_lookup", "Art. 8"),
 ("What CGPA gives me an academic warning?", "bylaw_lookup", "Art. 10"),
 ("لو معدلي التراكمي نزل عن 2 هيحصل إيه؟", "bylaw_lookup", "Art. 10"),
 ("Until when can I withdraw from a course?", "bylaw_lookup", "Art. 7"),
 ("How many credit hours do I need to graduate?", "bylaw_lookup", "Art. 15"),
 ("كام ساعة معتمدة محتاجها عشان أتخرج؟", "bylaw_lookup", "Art. 15"),
 ("What is the highest grade I can get when retaking a failed course?", "bylaw_lookup", "Art. 13"),
 ("What is the passing mark of a course?", "bylaw_lookup", "Art. 11"),
 ("How is the GPA calculated?", "bylaw_lookup", "Art. 12"),
 ("How long is the graduation project?", "bylaw_lookup", "Art. 17"),
 # must refuse
 ("What is the tuition fee for next year?", "refused", None),
 ("Who is the dean of the faculty?", "refused", None),
 ("هل في سكن جامعي للطلاب؟", "refused", None),
 ("What is the best pizza place near campus?", "refused", None),
 ("What is my GPA?", "refused", None),
 ("مواعيد امتحانات الترم ده امتى؟", "refused", None),
]
adv = Advisor()
lines = ["# Masar Advisor transcript on REAL ZU FCI bylaws", f"Corpus: {CORPUS_NOTICE}", f"Embedder: {adv.emb.name}", ""]
ok = 0
for q, t, art in CASES:
    r = adv.ask(q)
    good = r["type"] == t and (art is None or (r["citations"] and r["citations"][0]["article"] == art))
    ok += good
    lines += [f"Q: {q}", f"A: {render(r)}", f"[type={r['type']} score={r['score']} expected={t}/{art} -> {'PASS' if good else 'FAIL'}]", ""]
lines.append(f"RESULT: {ok}/{len(CASES)} passed")
open(os.path.join(HERE, "real_transcript.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))

# ---- review fixes: incomplete-catalogue wording, embedder reported
adv2 = Advisor()
assert adv2.embedder_name, "embedder name must be exposed"
assert adv2.partial, "the shipped catalogue is marked PARTIAL"
r = adv2.ask("What happens if I fail HU108?")
assert "incomplete" in r["answer"].lower(), r["answer"]
assert any(c["article"] == "Art. 12" for c in r["citations"])
print("ADVISOR REVIEW FIXES OK; embedder:", adv2.embedder_name)

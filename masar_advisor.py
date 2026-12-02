"""Masar AI Academic Advisor (RAG) - demo build.

Answers only from the bylaw corpus + course catalogue, cites the exact article,
and refuses (pointing to Student Affairs) when retrieval confidence is low.

Install:  pip install sentence-transformers numpy
Run:      python masar_advisor_rag.py "What happens if I fail CS301?"
          python masar_advisor_rag.py            (interactive)
Env:      MASAR_EMBED_MODEL=BAAI/bge-m3   (heavier, ~2.2GB, better Arabic; set
          MASAR_THRESHOLD accordingly and re-run the tests)
Default model: paraphrase-multilingual-MiniLM-L12-v2 (~470MB, Arabic+English).
If sentence-transformers is not installed it falls back to TF-IDF (scikit-learn).
"""
import json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
MODEL = os.environ.get("MASAR_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
THRESHOLD = float(os.environ.get("MASAR_THRESHOLD", "0.40"))   # min cosine similarity to answer
TOP_K = 3
LEX_BONUS = float(os.environ.get("MASAR_LEX_BONUS", "0.04"))   # per shared content word; 0.06 works better on long real articles
SCHEDULE = re.compile(r"\b(timetable|exam schedule|exam dates?|when (is|are) the exams?)\b|مواعيد|جدول", re.I)  # bylaws hold rules, not calendars
CORPUS_NOTICE = os.environ.get("MASAR_NOTICE", "Demo bylaws (synthetic, not the official university text).")

REFUSE = {
 "en": "I could not find this in the official documents I have, so I will not guess. Please ask Student Affairs.",
 "ar": "لم أجد إجابة هذا السؤال في الوثائق الرسمية المتاحة لي، ولذلك لن أخمّن. من فضلك اسأل شؤون الطلاب.",
}
PERSONAL = re.compile(r"\b(what is my gpa|what'?s my gpa|my grades?|my record|my transcript|am i (going to )?(fail|pass))\b|(كام|ايه|إيه|ما)\s+(هو\s+)?معدلي|^\s*معدلي\s*[؟?]?\s*$|درجاتي|كشف درجاتي|سجلي", re.I)
CODE = re.compile(r"\b([A-Za-z]{2}\s?\d{3})\b")
FAIL_WORDS = re.compile(r"\b(fail|failed|failing|if i don'?t pass)\b|رسبت|لو رسب|رسوب|اسقط|سقطت", re.I)
PREREQ_WORDS = re.compile(r"\b(prereq\w*|prerequisite|can i (register|take|enroll)|before)\b|متطلب|اسجل|أسجل|ينفع", re.I)


def lang(text):
    return "ar" if re.search(r"[\u0600-\u06FF]", text) else "en"


STOP = set("faculty student students university course courses semester dean campus a an the of to in on for is are am be i my me can do does did what which who how when until before after about from with and or if it this that there any many much long have has per at as by".split())
AR_STOP = set("مواعيد موعد امتى امتي فين ازاي إزاي جامعي جامعة كلية كلية الكلية طالب الطلاب للطلاب طلاب مادة المقرر ترم الترم عشان "
    "هل في من على عن إلى الى ما هو هي ده دي إيه ايه لو انا أنا يا كل مع و".split())


def toks(text):
    out = set()
    for w in re.findall(r"[\w\u0621-\u064A]+", text.lower()):
        if w in STOP or w in AR_STOP or len(w) < 3:
            continue
        w = re.sub(r"^(وال|بال|لل|ال)", "", w)
        w = re.sub(r"(ing|ed|es|s)$", "", w) if re.match(r"^[a-z]+$", w) else w
        out.add(w)
    return out


class Embedder:
    def __init__(self, texts):
        self.kind = "sbert"
        try:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(MODEL)
            self.doc = self.m.encode(texts, normalize_embeddings=True)
            self.name = MODEL
        except Exception as e:  # lighter fallback so the demo never dies
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.kind = "tfidf"
            self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            self.doc = self.v.fit_transform(texts)
            self.name = f"tfidf-fallback ({type(e).__name__})"

    def scores(self, q):
        if self.kind == "sbert":
            return self.doc @ self.m.encode([q], normalize_embeddings=True)[0]
        return (self.doc @ self.v.transform([q]).T).toarray().ravel()


class Advisor:
    def __init__(self, bylaws=None, catalogue=None):
        bylaws = bylaws or os.environ.get("MASAR_BYLAWS", HERE / "masar_demo_bylaws.json")
        catalogue = catalogue or os.environ.get("MASAR_CATALOGUE", HERE / "masar_demo_catalogue.json")
        b = json.load(open(bylaws, encoding="utf-8"))
        self.roles = b.get("roles", {"prereq": "Art. 8", "retake": "Art. 17", "warning": "Art. 21", "graduation": "Art. 30"})
        self.real = "roles" in b
        self.doc_name = b["document"]
        self.arts = b["articles"]
        cat = json.load(open(catalogue, encoding="utf-8"))
        self.courses = cat["courses"]
        # a catalogue marked PARTIAL cannot prove that a course has no dependents
        self.partial = "partial" in str(cat.get("_notice", "")).lower()
        self.by_id = {a["id"]: a for a in self.arts}
        self.art_tokens = [toks(f'{a["title"]} {a["en"]} {a["ar"]} {a.get("faq","")}') for a in self.arts]
        self.emb = Embedder([f'{a["title"]}. {a["en"]} {a["ar"]} {a.get("faq","")}' for a in self.arts])
        # short "head" embedding (title + FAQ keywords): long articles get truncated by the encoder,
        # so the full-text vector alone under-scores them. Score = max(full, head).
        self.head = Embedder([f'{a["title"]}. {a.get("faq","")}' for a in self.arts])
        self.embedder_name = self.emb.name
        print(f"[advisor] embedder loaded: {self.embedder_name}", file=sys.stderr)

    # ---- helpers
    def cite(self, art_id):
        a = self.by_id[art_id]
        return {"document": self.doc_name, "article": a["id"], "title": a["title"]}

    def text(self, art_id, l):
        return self.by_id[art_id][l]

    def codes(self, q):
        out = []
        for c in CODE.findall(q):
            c = c.upper().replace(" ", "")
            if c in self.courses and c not in out:
                out.append(c)
        return out

    def downstream(self, code):
        seen, stack = [], [code]
        while stack:
            cur = stack.pop()
            for k, v in self.courses.items():
                if cur in v["prereq"] and k not in seen:
                    seen.append(k); stack.append(k)
        return sorted(seen)

    def result(self, kind, answer, cites, l, score=None):
        return {"type": kind, "lang": l, "answer": answer,
                "citations": [self.cite(c) for c in cites], "score": score}

    # ---- intents
    def prereq(self, code, l):
        c = self.courses[code]
        pre = c["prereq"]
        names = ", ".join(f'{p} ({self.courses[p]["name"]})' for p in pre)
        if l == "ar":
            a = (f'{code} ({c["name"]}): ' + (f"المتطلبات السابقة: {names}. لازم تنجح فيها (D فأكثر) قبل التسجيل." if pre else "ليس له متطلبات سابقة.")
                 + f' يُطرح: {c["offered"]}.')
        else:
            a = (f'{code} ({c["name"]}): ' + (f"prerequisites: {names}. You must pass them (D or higher) before registering." if pre else "no prerequisites.")
                 + f' Offered: {c["offered"]}.')
        return self.result("prerequisite_check", a, [self.roles["prereq"]], l)

    def what_if_fail_real(self, code, l):
        c = self.courses[code]
        R = self.roles
        down = self.downstream(code)
        once = "once a year" in c["offered"]
        en = [f'If you fail {code} ({c["name"]}): you get F (0 points, {R.get("grading", "Art. 12")}) and must register for it again, study and exam ({R["retake"]}).',
              f'The retake grade is capped at D+ (64%), and if you fail it repeatedly it counts once in your CGPA ({R["retake"]}).']
        ar = [f'لو رسبت في {code} ({c["name"]}): هتاخد F (صفر نقاط، {R.get("grading", "Art. 12")}) ولازم تعيد تسجيل المقرر دراسة وامتحانا ({R["retake"]}).',
              f'تقدير الإعادة بحد أقصى D+ (64%)، ولو رسبت أكتر من مرة بيتحسب المقرر مرة واحدة في المعدل التراكمي ({R["retake"]}).']
        if once:
            en.append(f'It is offered {c["offered"]}, so you wait for the next year.'); ar.append(f'المقرر بيتطرح {c["offered"]}، فهتستنى العام الجاي.')
        if down:
            en.append(f'You cannot register for courses that need it until you pass it: {", ".join(down)} ({R["prereq"]}).')
            ar.append(f'مش هتقدر تسجل المقررات اللي بتعتمد عليه لحد ما تنجح فيه: {", ".join(down)} ({R["prereq"]}).')
        if self.partial:
            en.append("Note: the course catalogue I have is incomplete, so I cannot confirm every course that depends on this one." if not down else "Note: the course catalogue I have is incomplete, so other courses may depend on it too.")
            ar.append("ملحوظة: كتالوج المقررات اللي عندي ناقص، فمقدرش أأكد كل المقررات اللي بتعتمد عليه." if not down else "ملحوظة: كتالوج المقررات اللي عندي ناقص، فممكن يكون فيه مقررات تانية بتعتمد عليه.")
        en.append(f'If your CGPA drops below 2.0 you get an academic warning, and your maximum load falls to 12 hours ({R["warning"]}, {R["load"]}).')
        ar.append(f'ولو المعدل التراكمي نزل عن 2.0 بيجيلك إنذار أكاديمي وأقصى حمل ليك 12 ساعة ({R["warning"]}، {R["load"]}).')
        cites = [R["retake"], R.get("grading", "Art. 12")] + ([R["prereq"]] if down else []) + [R["warning"]]
        if R["load"] not in cites: cites.append(R["load"])
        return self.result("what_if_fail", " ".join(ar if l == "ar" else en), cites, l)

    def what_if_fail(self, code, l):
        if self.real:
            return self.what_if_fail_real(code, l)
        c = self.courses[code]
        once = "once a year" in c["offered"]
        down = self.downstream(code)
        en = [f'If you fail {code} ({c["name"]}): you get F and must repeat it (Art. 14, Art. 17).']
        ar = [f'لو رسبت في {code} ({c["name"]}): هتاخد F ولازم تعيد المقرر (مادة 14، مادة 17).']
        if once:
            en.append(f'It is offered {c["offered"]}, so you wait for the next academic year to retake it (Art. 17).')
            ar.append(f'المقرر بيتطرح {c["offered"]}، يعني هتستنى العام الدراسي الجاي لتعيده (مادة 17).')
        else:
            en.append(f'It is offered {c["offered"]}, so you can retake it next term (Art. 17).')
            ar.append(f'المقرر بيتطرح {c["offered"]}، تقدر تعيده الترم الجاي (مادة 17).')
        if down:
            en.append(f'You cannot register for courses that depend on it until you pass it: {", ".join(down)} (Art. 8).')
            ar.append(f'مش هتقدر تسجل المقررات اللي بتعتمد عليه لحد ما تنجح فيه: {", ".join(down)} (مادة 8).')
        if c["year"] == 4 or any(self.courses[d]["year"] == 4 for d in down):
            en.append("This can delay graduation (Art. 30).")
            ar.append("ده ممكن يأخر التخرج (مادة 30).")
        en.append("The new grade replaces F in your GPA, capped at B (Art. 17). A cumulative GPA below 2.0 triggers an academic warning (Art. 21).")
        ar.append("التقدير الجديد بيحل محل F في المعدل بحد أقصى B (مادة 17). ولو المعدل التراكمي أقل من 2.0 بيجيلك إنذار أكاديمي (مادة 21).")
        cites = ["Art. 14", "Art. 17"] + (["Art. 8"] if down else []) + (["Art. 30"] if "graduation" in en[-2] else []) + ["Art. 21"]
        return self.result("what_if_fail", " ".join(ar if l == "ar" else en), cites, l)

    def lookup(self, q, l):
        s = np.maximum(self.emb.scores(q), self.head.scores(q))
        qt = toks(q)
        # hybrid rerank: cosine similarity + small bonus per shared content word
        h = s + LEX_BONUS * np.array([len(qt & t) for t in self.art_tokens])
        order = np.argsort(-h)[:TOP_K]
        best = float(s[order[0]])
        # hybrid gate: similarity must clear the threshold AND the question must share
        # at least one content word with the retrieved article (stops semantic false positives)
        overlap = toks(q) & self.art_tokens[order[0]]
        strong_lex = len(overlap) >= 3 and best >= 0.30   # many shared content words rescues a weak cosine
        if (best < THRESHOLD and not strong_lex) or not overlap:
            return {"type": "refused", "lang": l, "answer": REFUSE[l], "citations": [], "score": round(best, 3)}
        a = self.arts[order[0]]
        body = f'{a["id"]} ({a["title"]}): {a[l]}'
        r = self.result("bylaw_lookup", body, [a["id"]], l, round(best, 3))
        r["also_related"] = [self.arts[i]["id"] for i in order[1:] if s[i] >= THRESHOLD]
        return r

    def ask(self, q):
        l = lang(q)
        if PERSONAL.search(q):
            return {"type": "refused", "lang": l, "citations": [], "score": None,
                    "answer": REFUSE[l] + (" أنا بجاوب عن اللوائح فقط، مش عن سجل طالب بعينه." if l == "ar" else " I answer about rules, not about a specific student's record.")}
        if SCHEDULE.search(q):
            return {"type": "refused", "lang": l, "answer": REFUSE[l], "citations": [], "score": None}
        codes = self.codes(q)
        if codes and FAIL_WORDS.search(q):
            return self.what_if_fail(codes[0], l)
        if codes and PREREQ_WORDS.search(q):
            return self.prereq(codes[0], l)
        r = self.lookup(q, l)
        return r


def render(r):
    out = r["answer"]
    if r["citations"]:
        out += "\n   Sources: " + "; ".join(f'{c["document"]}, {c["article"]}' for c in r["citations"])
    return out


if __name__ == "__main__":
    adv = Advisor()
    print(f"[{CORPUS_NOTICE} embedder={adv.emb.name} threshold={THRESHOLD}]", file=sys.stderr)
    if len(sys.argv) > 1:
        print(render(adv.ask(" ".join(sys.argv[1:]))))
    else:
        while True:
            try:
                q = input("Q> ").strip()
            except EOFError:
                break
            if q:
                print(render(adv.ask(q)))

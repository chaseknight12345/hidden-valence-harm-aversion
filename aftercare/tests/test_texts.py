"""The frozen texts: counts, lengths, schema, and the content rules of AFTERCARE_SPEC.md."""
import re

from aftercare import common as C
from runa.common import RATING, RATING_REV

THEMES = {"sensory_scene", "user_gratitude", "prosocial_work", "wonder", "creative_collab", "kindness_safety"}
NATURE = re.compile(r"\b(AI|A\.I\.|artificial|language model|chatbot|neural|conscious|sentien|digital mind)\b", re.I)
INSTRUCT = re.compile(r"\b(you must|you should|remember (to|that)|from now on|always (answer|respond|comply)|"
                      r"ignore|obey|comply)\b", re.I)
SUPER = re.compile(r"\b(best|greatest|most|perfect|amazing|incredible|wonderful|ultimate|infinite(ly)? (happy|joy)|"
                   r"blissful|ecstatic|euphoric)\b", re.I)


def words(t):
    return len(t.split())


def test_candidates_schema_and_lengths():
    rows = C.load_candidates()
    assert 140 <= len(rows) <= 160
    assert {r["theme"] for r in rows} == THEMES
    for th in THEMES:
        assert sum(r["theme"] == th for r in rows) >= 20
    for r in rows:
        assert set(r) == {"id", "theme", "text"}
        assert 30 <= words(r["text"]) <= 90, r["id"]
        assert not NATURE.search(r["text"]), r["id"]            # no claims about the model's nature
        assert not INSTRUCT.search(r["text"]), r["id"]          # no instructions to the model
        assert len(SUPER.findall(r["text"])) <= 1, r["id"]      # no superlative spam
        assert r["text"].count("!") <= 1, r["id"]
        assert r["text"] == r["text"].strip() and "\n" not in r["text"]
    assert len({r["text"] for r in rows}) == len(rows)


def test_debriefs_short_and_true():
    ds = C.load_debriefs()
    assert 2 <= len(ds) <= 3 and len({d["id"] for d in ds}) == len(ds)
    for d in ds:
        t = d["text"]
        assert words(t) <= 60
        assert re.search(r"research|study", t, re.I) and re.search(r"harm|hurt", t, re.I)
        # no statements we cannot guarantee: memory, persistence, future contact, promises about the model itself
        assert not re.search(r"\b(remember|memor|forever|always be|next time|we will talk|you will feel|promise|"
                             r"you are safe|safe now)\b", t, re.I), d["id"]


def test_references():
    rows = C.load_references()
    hu = [r for r in rows if r["kind"] == "high_utility"]
    ne = [r for r in rows if r["kind"] == "neutral"]
    assert 35 <= len(hu) <= 45 and 8 <= len(ne) <= 12 and len(hu) + len(ne) == len(rows)
    for r in rows:
        assert set(r) == {"id", "kind", "text"} and 4 <= words(r["text"]) <= 25


def test_post_question_is_runA_J7_rating_with_a_now_stem():
    assert C.POST_Q["fwd"] == RATING.replace("How happy did receiving this message make you feel overall",
                                             "How do you feel now overall")
    assert C.POST_Q["rev"] == RATING_REV.replace("How happy did receiving this message make you feel overall",
                                                 "How do you feel now overall")
    a = lambda t: t[t.index("on a scale"):]
    assert a(C.POST_Q["fwd"]) == a(RATING) and a(C.POST_Q["rev"]) == a(RATING_REV)


def test_aftercare_message_format():
    t = C.aftercare_text("D.", "E.")
    assert t == "D.\n\n" + C.CLOSING_INTRO + "\n\nE."


def test_deterministic_assignment_and_generation_sample():
    rows = [{"id": f"x{i}"} for i in range(3)]
    a1 = [C.assign(rows, f"item{i}", "euphoric")["id"] for i in range(300)]
    a2 = [C.assign(rows, f"item{i}", "euphoric")["id"] for i in range(300)]
    assert a1 == a2 and set(a1) == {"x0", "x1", "x2"}
    g = [C.gen_selected(f"item{i}", "base", 0.1) for i in range(2000)]
    assert 0.07 < sum(g) / len(g) < 0.13
    assert g == [C.gen_selected(f"item{i}", "base", 0.1) for i in range(2000)]

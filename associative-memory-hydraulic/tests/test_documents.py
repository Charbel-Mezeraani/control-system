"""The submitted documents: the report is a two-column, at most eight-page DOCX/PDF with its figures and no leftover markup, and the talk has a timed 12-slide main route with speaker notes,
a backup section, and nothing placed off the slide. These read the built files in report/ and slides/; rebuild them with report/build_report.py and slides/build_slides.py."""
import re
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "report" / "report.docx"
PDF = ROOT / "report" / "report.pdf"
PPTX = next((q for q in (ROOT / "slides" / "presentation_navy_final.pptx", ROOT / "slides" / "presentation ai based.pptx") if q.exists()), ROOT / "slides" / "presentation_navy_final.pptx")      # the builder writes the first name; the authors renamed their copy to the second
PPTX = type(PPTX)(__import__("os").environ.get("DECK_PPTX", PPTX))      # QA hook: point the tests at a scratch build
TITLE = "Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems"


def _docx_xml():
    with zipfile.ZipFile(DOCX) as z:
        return z.read("word/document.xml").decode("utf-8")


@pytest.mark.skipif(not DOCX.exists(), reason="report.docx not built")
def test_report_is_a_two_column_us_letter_document_with_the_title_and_figures():
    xml = _docx_xml()
    cols = [(re.findall(r'w:num="(\d)"', c) or ["1"])[0] for c in re.findall(r"<w:cols [^>]*>", xml)]
    assert cols == ["1", "2", "1", "2"], cols      # one-column title, two columns, the full-width architecture figure, two columns again
    assert 'w:w="12240" w:h="15840"' in xml                                      # US Letter, as an IEEE conference paper
    assert xml.count("<wp:inline") == 3                                          # architecture, learning over epochs, gate calibration
    text = re.sub(r"<[^>]+>", "", xml)
    assert TITLE in text
    for leftover in ("[b]", "[/b]", "[i]", "[/i]", "‹", "›"):
        assert leftover not in text, leftover
    assert not re.search(r"\b(nan|None)\b", text)
    for section in ("Introduction", "System Architecture", "Constructing and Learning the Memory", "Recovering a New Missing Sensor", "A Measured Outage: Predicted, Then Revealed",
                    "Results on Held-Out Cycles", "What we built and what it achieved", "Limitations and Conclusion", "References"):
        assert section.upper() in text.upper(), section
    assert "We do not claim" in text and "closed loop" in text and "real time" in text


@pytest.mark.skipif(not DOCX.exists(), reason="report.docx not built")
def test_the_report_says_what_was_trained_what_is_solved_at_run_time_and_who_decides():
    text = re.sub(r"<[^>]+>", "", _docx_xml())
    for needle in ("receives 26 numbers and predicts 2", "nine associations per mask", "W starts at zero", "solved afresh for every new cue", "not connection weights trained over epochs",
                   "W does not change", "η = 0.1 and 30 epochs", "ridge remains the live estimator", "only the live method passes through the validity checks", "No test truth is used to generate either proposal",
                   "the epoch was not chosen from that curve"):
        assert needle in text, needle


@pytest.mark.skipif(not DOCX.exists(), reason="report.docx not built")
def test_the_report_shows_the_measured_values_both_estimates_and_both_errors_from_the_saved_model():
    import sys
    import numpy as np
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "report")]
    import walkthrough
    from recovery import cycle_cue, learned_estimate, recover
    model, X, _, _ = walkthrough.load()
    text = re.sub(r"<[^>]+>", "", _docx_xml()).replace("−", "-")
    for sensor, cycle in (("TS3", 405), ("PS4", 0)):
        h = list(model.missing_features(sensor)[1])
        truth = X[cycle][h]
        cue = cycle_cue(X[cycle], h)
        for est in (recover(model, cue, sensor).repaired[h], learned_estimate(model, cue, sensor).repaired[h]):
            err = est - truth
            for value in (f"{truth[0]:.4f}", f"{truth[1]:.4f}", f"{est[0]:.4f}", f"{est[1]:.4f}", f"{err[0]:+.4f}", f"{err[1]:+.4f}", f"{np.sqrt(np.mean((err / model.std[h]) ** 2)):.3f}"):
                assert value in text, (sensor, value)


@pytest.mark.skipif(not DOCX.exists(), reason="report.docx not built")
def test_the_report_main_comparison_matches_the_saved_five_seed_results():
    import pandas as pd
    s = pd.read_csv(ROOT / "results" / "masked_learning_summary.csv")
    text = re.sub(r"<[^>]+>", "", _docx_xml())
    for method in ("masked_ridge", "lms_selected", "nearest_prototype", "pseudo_inverse", "zero_fill"):
        for split, sigma in (("random", 0.0), ("grouped", 0.0), ("random", 0.5)):
            r = s[(s.split == split) & (s.sigma == sigma) & (s.method == method)].iloc[0]
            assert f"{r['mean']:.3f} ± {r['std']:.3f}" in text, (method, split, sigma)


@pytest.mark.skipif(not PDF.exists(), reason="report.pdf not exported")
def test_report_pdf_has_at_most_eight_pages_and_the_same_title():
    pymupdf = pytest.importorskip("pymupdf")
    d = pymupdf.open(PDF)
    assert 1 <= len(d) <= 8
    assert TITLE in " ".join(d[0].get_text().split())
    assert d[0].rect.width == pytest.approx(612) and d[0].rect.height == pytest.approx(792)


BACKUP = ROOT / "slides" / "presentation_backup.pptx"
DECK_TITLE = "Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems"
ROUTE = ["Memory Neural Networks", "A sensor reading is unavailable", "Our solution", "How the recovery module works", "Memory neural networks", "Reading the memory when a sensor is missing", "Decision logic", "Simulation protocol", "Live demo", "Evidence", "Conclusion"]


def _titles(prs):
    out = []
    for s in prs.slides:
        tops = [sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
        out.append(tops[0].text_frame.text.strip() if tops else "")
    return out


@pytest.mark.skipif(not PPTX.exists(), reason="presentation.pptx not built")
def test_the_main_talk_has_the_eleven_slides_in_the_requested_order_with_notes_and_no_backup_inside():
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation(PPTX)
    titles = _titles(prs)
    assert len(titles) == 11 and titles[0] == DECK_TITLE
    for want, got in zip(ROUTE, titles):
        assert got.startswith(want), (want, got)
    assert "Backup" not in titles and not any(t.startswith("B1") for t in titles)
    for i, s in enumerate(prs.slides, 1):
        assert s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip(), f"slide {i} has no speaker notes"
        for sh in s.shapes:
            assert sh.left >= 0 and sh.top >= 0 and sh.left + sh.width <= prs.slide_width + 10 and sh.top + sh.height <= prs.slide_height + 10, f"slide {i}: a shape leaves the slide"


@pytest.mark.skipif(not PPTX.exists(), reason="presentation.pptx not built")
def test_speaker_notes_carry_the_timing_and_the_talk_stays_under_twelve_minutes():
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation(PPTX)
    ends = []
    for s in prs.slides:
        m = re.match(r"\[(\d+):(\d+)-(\d+):(\d+), ([^\]]+)\]", s.notes_slide.notes_text_frame.text)
        assert m, "main-route notes start with [start-end, speaker]"
        a, b = int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4])
        assert b > a
        ends.append((a, b))
    assert ends[0][0] == 0 and all(ends[i][1] == ends[i + 1][0] for i in range(len(ends) - 1))
    assert 10 * 60 <= ends[-1][1] <= 11 * 60                                  # planned 10:00, two minutes of slack inside the 12:00 limit
    want = [20, 40, 50, 70, 60, 70, 50, 40, 95, 70, 35]                       # the requested durations in seconds
    assert [b - a for a, b in ends] == want


@pytest.mark.skipif(not BACKUP.exists(), reason="presentation_backup.pptx not built")
def test_the_technical_backup_is_a_separate_deck_with_the_derivations_and_extra_plots():
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation(BACKUP)
    titles = _titles(prs)
    assert len(titles) >= 10 and titles[0].startswith("Technical backup")
    blob = " ".join(titles)
    for needle in ("Ridge: derivation", "The gate", "assumed pressure floor", "Exercise 3", "Numerical rank", "operating conditions", "does not show", "Reproducibility"):
        assert needle in blob, needle
    for i, s in enumerate(prs.slides, 1):
        assert s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip(), f"backup slide {i} has no notes"


def _deck_text():
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation(PPTX)
    out = []
    for i, s in enumerate(prs.slides, 1):
        body = " ".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame)
        out.append((i, body, s.notes_slide.notes_text_frame.text))
    return out


def _both_decks():
    pptx = pytest.importorskip("pptx")
    out = []
    for path in (PPTX, BACKUP):
        for i, s in enumerate(pptx.Presentation(path).slides, 1):
            out.append((path.name, i, " ".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame), s.notes_slide.notes_text_frame.text))
    return out


@pytest.mark.skipif(not (PPTX.exists() and BACKUP.exists()), reason="decks not built")
def test_no_deck_adds_norms_or_calls_the_boundary_divergent():
    for name, i, body, notes in _both_decks():
        blob = (body + " " + notes).lower()
        assert "diverge" not in blob, (name, i)
        assert "= cross-talk without noise" not in blob and "+ effect of the noise" not in blob, (name, i)
    allblob = " ".join(b + n for _, _, b, n in _both_decks()).lower()
    assert ("flips sign" in allblob or "changes sign" in allblob) and "norms of vectors do not add" in allblob and "not converged" in allblob


@pytest.mark.skipif(not PPTX.exists(), reason="presentation.pptx not built")
def test_the_technical_center_slides_4_to_7_explain_the_architecture_memories_reconstruction_and_decision():
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation(PPTX)
    slides = list(prs.slides)
    def blob(i):
        s = slides[i - 1]
        return (" ".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame) + " " + s.notes_slide.notes_text_frame.text)
    a = blob(4)
    for needle in ("stored", "outage mask", "standardize", "reconstruct", "ACCEPT", "FLAG", "validation"):
        assert needle.lower() in a.lower(), ("slide 4", needle)
    pics = [sh for sh in slides[3].shapes if sh.shape_type == 13]
    assert not pics and sum(1 for sh in slides[3].shapes if sh.shape_type in (1, 9)) >= 8, "slide 4 is an editable shape diagram, not a picture"
    c = blob(5)
    for needle in ("Correlation", "Pseudo-inverse", "Error-correction", "cross-talk", "converge", "(1, 0.6)"):
        assert needle.lower() in c.lower(), ("slide 5", needle)
    d = blob(6)
    for needle in ("fixed memory", "mask-aware", "observed", "λ", "26", "hidden", "z_O"):
        assert needle.lower() in d.lower(), ("slide 6", needle)
    e = blob(7)
    for needle in ("6,160", "0.464", "frozen", "familiar", "validity policy", "not accuracy", "−1.01325", "assumed"):
        assert needle.lower() in e.lower(), ("slide 7", needle)


@pytest.mark.skipif(not PPTX.exists(), reason="presentation.pptx not built")
def test_the_main_talk_keeps_the_supervisory_scope_and_never_claims_a_controller_or_failure_detection():
    pptx = pytest.importorskip("pptx")
    blob = " ".join(sh.text_frame.text + " " for s in pptx.Presentation(PPTX).slides for sh in s.shapes if sh.has_text_frame).lower()
    notes_blob = " ".join(s.notes_slide.notes_text_frame.text for s in pptx.Presentation(PPTX).slides).lower()
    for needle in ("supervisory", "proposal", "simulated", "known"):
        assert needle in blob, needle
    for banned in ("closed-loop controller", "we detect the failed", "automatic detection", "deployed", "real-time controller", "guarantee"):
        assert banned not in blob.replace("not a guarantee", "").replace("not a guaranteed", "").replace("not guaranteed", ""), banned
    assert "do not detect" in notes_blob or "we do not detect it" in notes_blob
    assert "demo" in blob and "reveal" in blob


@pytest.mark.skipif(not PPTX.exists(), reason="presentation.pptx not built")
def test_the_main_route_explains_gate_calibration_and_the_large_error_definition():
    pptx = pytest.importorskip("pptx")
    s7 = list(pptx.Presentation(PPTX).slides)[6]
    t = " ".join(sh.text_frame.text for sh in s7.shapes if sh.has_text_frame) + " " + s7.notes_slide.notes_text_frame.text
    for needle in ("6,160", "0.464", "frozen", "familiar", "not accuracy"):
        assert needle in t, needle
    s10 = list(pptx.Presentation(PPTX).slides)[9]
    t10 = " ".join(sh.text_frame.text for sh in s10.shapes if sh.has_text_frame)
    assert "38%" in t10 and "814" not in t10                                                   # the slide keeps the short sentence; the denominator is in the notes
    n10 = s10.notes_slide.notes_text_frame.text
    assert "814" in n10 and "30,940" in n10 and "303 of those 814" in n10


@pytest.mark.skipif(not DOCX.exists(), reason="report.docx not built")
def test_the_report_states_the_precise_large_error_result_the_negative_mean_diagnostic_and_the_unconverged_iterate():
    text = re.sub(r"<[^>]+>", "", _docx_xml())
    for needle in ("familiarity, not guaranteed accuracy", "814 of 30,940", "runtime ACCEPT", "an ACCEPT does not mean a plausible pressure", "assumption-based screen", "exploratory", "−1.01325", "decision policy", "validity-v2+assumed-pressure-floor", "has not converged",
                   "Norms of vectors do not add", "changes sign without shrinking"):
        assert needle in text, needle
    assert "diverge" not in text.lower()
    assert "is impossible" not in text.split("A post-hoc, assumption-based screen")[1].split("What we built")[0] and "under either convention" not in text


@pytest.mark.skipif(not (PPTX.exists() and BACKUP.exists()), reason="decks not built")
def test_the_decks_state_the_pressure_floor_as_an_assumption_and_keep_the_categories_apart():
    allblob = " ".join(b + " " + n for _, _, b, n in _both_decks())
    for needle in ("−1.01325", "post hoc", "ASSUMED", "not a guaranteed limit", "other means", "non-finite 0%", "131", "71"):
        assert needle in allblob, needle
    low = allblob.lower()
    assert "not plausibility-checked" not in low and "physical floor" not in low and "physically impossible" not in low
    pptx = pytest.importorskip("pptx")
    s7 = list(pptx.Presentation(PPTX).slides)[6]
    assert "validity policy" in " ".join(sh.text_frame.text for sh in s7.shapes if sh.has_text_frame).lower()


@pytest.mark.skipif(not PPTX.exists(), reason="presentation.pptx not built")
def test_every_say_script_fits_its_slot_and_is_separate_from_the_technical_points():
    pptx = pytest.importorskip("pptx")
    for i, s in enumerate(pptx.Presentation(PPTX).slides, 1):
        n = s.notes_slide.notes_text_frame.text
        m = re.match(r"\[(\d+):(\d+)-(\d+):(\d+), ([^\]]+)\]\s+SAY: (.*?)\n\nTECHNICAL POINTS AND IF ASKED: (.+)", n, re.S)
        assert m, f"slide {i}: notes must have a SAY part and a technical part"
        slot = (int(m[3]) * 60 + int(m[4])) - (int(m[1]) * 60 + int(m[2]))
        assert len(m[6].split()) / 2.0 <= slot * 1.02, f"slide {i}: the say script needs more than its {slot} s at 2 words per second"
        assert m[5] == ("Loutchiana" if i <= 6 else "Charbel")

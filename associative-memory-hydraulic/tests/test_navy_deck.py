"""The navy main talk (slides/presentation_navy.pptx, built by slides/build_slides.py): navy slides without white picture rectangles, and the specific corrections requested for the redesign
(slide 3 wording, slide 5 example label, slide 9 as a visual sequence, slide 10's large-error statement, short slides 2/8/11, a visibly pending submission date)."""
import io
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PPTX = next((q for q in (ROOT / "slides" / "presentation_navy_final.pptx", ROOT / "slides" / "presentation ai based.pptx") if q.exists()), ROOT / "slides" / "presentation_navy_final.pptx")      # the builder writes the first name; the authors renamed their copy to the second
BG = (0x0B, 0x1D, 0x3A)
pytestmark = pytest.mark.skipif(not PPTX.exists(), reason="presentation_navy_final.pptx not built")


def _slides():
    pptx = pytest.importorskip("pptx")
    return list(pptx.Presentation(PPTX).slides)


def _body(s):
    return " ".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame)


def _paragraphs(s):
    return [p.text for sh in s.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs if p.text.strip()]


def test_every_slide_has_the_navy_background_and_every_picture_sits_on_it_without_a_white_rectangle():
    from PIL import Image
    for i, s in enumerate(_slides(), 1):
        assert str(s.background.fill.fore_color.rgb) == "0B1D3A", f"slide {i}: background is not navy"
        for sh in s.shapes:
            if sh.shape_type == 13:
                im = Image.open(io.BytesIO(sh.image.blob)).convert("RGB")
                w, h = im.size
                for xy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                    assert im.getpixel(xy) == BG, f"slide {i}: a picture corner is {im.getpixel(xy)}, not the slide navy"


def test_slide_3_says_chapter_2_learns_a_fixed_matrix_and_our_recall_uses_only_observed_sensors():
    s = _slides()[2]
    body, notes = _body(s), s.notes_slide.notes_text_frame.text
    assert "Chapter 2 learns a fixed associative-memory matrix M" in body
    assert "A zero-filled missing sensor can look like a real zero" in body and "our mask-aware recall uses only observed sensors" in body
    for text in (body, notes):
        assert not re.search(r"complete cue|one[- ]step|one recall step|recalls the matching pattern", text, re.I), text[:80]
    assert "Chapter 2 does discuss recall from partial or noisy cues" in notes and "closed-form solve per cue" in notes and "no iterative training at run time" in notes
    names = [sh.name for sh in s.shapes]
    assert any(n.startswith("Stored-memory icon") for n in names) and "Picture 5" in names          # the small weighted-link icon sits on the picture


def test_slide_5_labels_the_hand_example_as_general_with_b_not_equal_a():
    s = _slides()[4]
    body = _body(s)
    assert "B ≠ A" in body and "(1, 0.6)" in body and "(1, 0)" in body and "cross-talk" in body
    assert body.strip() and s.shapes[0].text_frame.text == "Memory neural networks: three learning rules"
    notes = s.notes_slide.notes_text_frame.text
    assert "(1.36, 0.48, 0)" in notes                                                      # the B = A version of the same effect, in the notes
    assert "independent keys" not in body.lower() and "A A+ A = A" in body                  # the slide states A A+ A = A (superscripts flatten to +), not "exact only for independent keys"
    assert "zero-filled, not a stored key" in body
    assert "A A^+ A = A holds at any rank" in notes and "NOT a failure to recall the stored keys" in notes and "numerical rank 8" in notes


def test_slide_9_is_a_visual_sequence_and_the_command_and_fallbacks_are_in_the_notes():
    s = _slides()[8]
    body, notes = _body(s), s.notes_slide.notes_text_frame.text
    assert "python demo" not in body and "live_demo_transcript" not in body and len(body.split()) < 40
    assert any(sh.shape_type == 13 for sh in s.shapes)
    for needle in ("python demo/live_demo.py --pause --preset typical_accepted", "results/live_demo_transcript_typical_accepted.txt", "results/live_demo_transcript_ps4_failure.txt"):
        assert needle in notes


def test_slide_10_states_the_large_error_count_and_the_share_that_passed_the_gate():
    body = _body(_slides()[9])
    assert "814 of 30,940" in body and "large error" in body
    assert "About 38% of large-error cases passed the gate (mean across five seeds)." in body.replace("  ", " ")
    assert "of those 814" not in body                                                        # the pooled 303 of 814 belongs in the notes, not mixed into the slide sentence
    notes = _slides()[9].notes_slide.notes_text_frame.text
    assert "303 of those 814" in notes and "37.2 percent pooled" in notes


def test_slides_2_8_and_11_have_no_long_repeated_paragraphs():
    sl = _slides()
    for i in (2, 8, 11):
        for p in _paragraphs(sl[i - 1]):
            assert len(p.split()) <= 24, f"slide {i}: paragraph of {len(p.split())} words: {p[:60]}"


def test_the_cover_is_clean_and_carries_a_small_editable_node_motif():
    from pptx.util import Emu
    s0 = _slides()[0]
    body = _body(s0)
    for removed in ("PENDING", "submission date", "Professor Kanaan", "AI Based Control Systems", "Simulated outages on measured data"):
        assert removed not in body, removed                                              # removed by the authors on purpose; they must not return
    assert "Loutchiana Marie" in body and "Charbel Mezeraani" in body and "Memory Neural Networks for Missing Sensor" in body
    groups = [sh for sh in s0.shapes if sh.shape_type == 6]
    assert len(groups) == 1 and groups[0].name.startswith("Cover motif")
    g = groups[0]
    assert Emu(g.left).inches > 8.5 and Emu(g.top).inches > 5.2                           # lower right, clear of the title block
    nodes = [x for x in g.shapes if x.shape_type == 1]
    assert len(nodes) == 9 and sum(1 for x in nodes if "amber" in x.name) == 1             # 5 inputs + 4 outputs, one amber unavailable sensor
    assert len([x for x in g.shapes if x.shape_type == 9 or "link" in x.name]) == 16     # 4 inputs x 4 outputs; the unavailable input has no links


def test_the_notes_name_the_presenters_and_do_not_mention_a_pending_box():
    sl = _slides()
    for i, s in enumerate(sl, 1):
        n = s.notes_slide.notes_text_frame.text
        who = re.match(r"\[[^\]]*, ([^\]]+)\]", n)[1]
        assert who == ("Loutchiana" if i <= 6 else "Charbel"), (i, who)
        assert "PENDING" not in n and "Speaker A" not in n and "Speaker B" not in n
    assert "Charbel runs the demo" in sl[8].notes_slide.notes_text_frame.text


def test_the_deck_keeps_the_honest_supervisory_scope():
    sl = _slides()
    assert "not an implemented controller" in _body(sl[10])
    assert "we did not build it" in sl[2].notes_slide.notes_text_frame.text and "Not built" in _body(sl[10])


# ---- the slide-content pass that follows the trained-readout implementation (slides 4, 5, 6, 8, 9, 10, 11)
def _notes(i):
    return _slides()[i - 1].notes_slide.notes_text_frame.text


def test_slide_5_no_longer_says_b_equals_a_for_the_whole_project():
    s = _slides()[4]
    body = _body(s)
    assert "In our project B = A" not in body and "(in our project B = A)" not in body
    assert "Our three full-pattern baselines use B = A" in body and "B ≠ A" in body and "(1, 0.6)" in body   # the hand example stays
    assert "Also trained on AO → AH, not B = A (slide 6)" in body                          # subscripts flatten: A_O -> A_H is the masked readout, not B = A
    assert "NOT B = A" in _notes(5) and "A_O -> A_H" in _notes(5)


def test_slide_6_states_the_precise_result_and_does_not_call_the_two_readouts_identical():
    body, notes = _body(_slides()[5]), _notes(6)
    assert "learned the stored associations and was close on held-out cues; ridge remained live" in body
    assert "not more accurate" not in body and "Same relation" not in body
    assert "NOT numerically identical to the ridge" in notes and "z_O" in notes and "no gate" in notes


def test_slide_8_reports_the_eight_cycle_replay_as_a_demo_trace_and_keeps_the_split_secondary():
    s = _slides()[7]
    body, notes = _body(s), _notes(8)
    assert "not a live plant or a controller" in body and "Closed-loop control was not tested" in body
    assert "7 ACCEPT and 1 FLAG" in notes and "NOT an acceptance-rate estimate" in notes and "the real recover() path" in notes
    assert "real recover()" in body                                                         # the subtitle names the replay
    assert "python demo/live_demo.py --replay --save" in notes
    pics = [sh for sh in s.shapes if sh.shape_type == 13]
    assert pics and max(sh.height for sh in pics) / 914400 > 4.0                           # the workflow and replay picture dominates; the split is only a strip inside it


def test_slide_9_shows_both_proposals_before_enter_and_nothing_the_reveal_prints():
    import inspect
    import sys
    s = _slides()[8]
    body, notes = _body(s), _notes(9)
    assert "39.23" not in body and "−0.22" not in body and "−0.44" not in body                 # neither the measured value nor either error is on the slide
    sys.path.insert(0, str(ROOT / "slides"))
    import navy_figures
    src = inspect.getsource(navy_figures.demo_sequence).split('"""', 2)[2]
    assert "truth" not in src and "l_err" not in src and "d['err']" not in src                 # the figure function cannot draw them: it is never given them
    assert "l_mean" in src and "TRAINED NEURAL MEMORY" in src and "no ACCEPT / FLAG decision" in src and "RIDGE" in src
    for needle in ("--pause", "--replay --save", "BEFORE ENTER", "AFTER ENTER", "TWO proposals", "NO ACCEPT / FLAG decision", "INVALID", "SAME masked cue", "hidden sensor's saved value or its raw file"):
        assert needle in notes, needle


def test_slide_10_has_one_compact_comparison_and_no_cherry_picked_ps4_claim():
    body, notes = _body(_slides()[9]), _notes(10)
    assert body.index("PS4: a FLAG, on purpose") < body.index("The limit of the gate") < body.index("The gaps are small")   # the PS4 FLAG comes first
    assert "test cohorts were reused" in body and "exploratory" in body and "we claim no win" in body and "0.76 vs 0.74" in body
    assert "not a guarantee of accuracy" in body
    for needle in ("ridge 0.461, trained readout 0.465", "ridge 0.467, trained readout 0.474"):
        assert needle in notes, needle


def test_slide_11_says_the_ridge_remained_the_selected_live_estimator():
    body = _body(_slides()[10])
    assert "We trained and tested a masked neural-memory readout; ridge remained the selected live estimator" in body
    assert "best of six" not in body and "best of the six" not in body and "Not built" in body and "closed-loop" in body


def test_slide_4_is_one_picture_and_the_notes_name_the_four_stored_items_and_the_comparison_branch():
    s = _slides()[3]
    assert sum(1 for sh in s.shapes if sh.shape_type == 13) == 1
    n = _notes(4)
    for needle in ("nine stored patterns", "ridge and decision settings", "trained readout weights", "scaler", "no decision gate", "SAME cue", "hidden measurement never enters"):
        assert needle in n, needle

"""TECHNICAL_DEFENSE_GUIDE.md must stay true to the current code and results: every `file::function` reference resolves, every test it names exists, the oral-question list covers the
required topics, its speaking route equals the timings and speakers in the deck's notes, and the key numbers it quotes agree with results/."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "TECHNICAL_DEFENSE_GUIDE.md"
PPTX = next((q for q in (ROOT / "slides" / "presentation_navy_final.pptx", ROOT / "slides" / "presentation ai based.pptx") if q.exists()), ROOT / "slides" / "presentation_navy_final.pptx")      # the builder writes the first name; the authors renamed their copy to the second
PPTX = type(PPTX)(__import__("os").environ.get("DECK_PPTX", PPTX))      # QA hook: point the tests at a scratch build
TEXT = GUIDE.read_text(encoding="utf-8")


def _resolve(path: str) -> Path:
    for base in ("", "src", "demo", "report", "tests"):
        p = ROOT / base / path
        if p.is_file():
            return p
    raise AssertionError(f"{path} does not exist")


def test_every_file_function_reference_resolves_to_a_definition():
    refs = re.findall(r"`([\w/]+\.py)::([\w.]+)`", TEXT)
    assert len(refs) >= 40
    for path, name in refs:
        src = _resolve(path).read_text(encoding="utf-8")
        for part in name.split("."):
            assert re.search(rf"^\s*(def|class) {re.escape(part)}\b", src, re.M), f"{path}::{name}: {part} is not defined"


def test_every_test_named_in_the_guide_exists():
    names = set(re.findall(r"`(test_\w+)`", TEXT)) | {n for _, n in re.findall(r"`(tests/[\w/]+\.py)::(test_\w+)`", TEXT)}
    assert len(names) >= 8
    corpus = "\n".join(f.read_text(encoding="utf-8") for f in (ROOT / "tests").glob("test_*.py"))
    for n in names:
        assert re.search(rf"def {n}\b", corpus), n


def test_at_least_twenty_oral_questions_cover_the_required_topics():
    qs = re.findall(r"^\*\*Q(\d+)\. (.+?)\*\*$", TEXT, re.M)
    assert len(qs) >= 20
    blob = " ".join(q for _, q in qs).lower()
    for topic in ("memory networks", "nine patterns", "standardize", "cross-talk", "pseudo-inverse struggle", "ridge", "threshold", "gate be wrong", "ps4", "negative standard deviation", "control system"):
        assert topic in blob, topic
    for n, _ in qs:                                                                # every question has an answer paragraph after it
        assert re.search(rf"\*\*Q{n}\. .+?\*\*\n\S", TEXT), n


def _guide_route():
    rows = []
    for line in TEXT.splitlines():
        m = re.match(r"\| (\d+):(\d+)–(\d+):(\d+) \| (\d+) .*? \| (Loutchiana|Charbel) \|", line)
        if m:
            rows.append((int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4]), int(m[5]), m[6]))
    return rows


def test_the_speaking_route_has_every_main_slide_and_stays_inside_fifteen_minutes():
    rows = _guide_route()
    assert [r[2] for r in rows] == list(range(1, 12))
    assert rows[0][0] == 0 and all(rows[i][1] == rows[i + 1][0] for i in range(len(rows) - 1))
    assert 10 * 60 <= rows[-1][1] <= 11 * 60                                  # planned 10:00 inside the 12:00 limit
    assert {r[3] for r in rows} == {"Loutchiana", "Charbel"} and [r[3] for r in rows] == ["Loutchiana"] * 6 + ["Charbel"] * 5


@pytest.mark.skipif(not PPTX.exists(), reason="presentation.pptx not built")
def test_the_route_equals_the_timings_and_speakers_in_the_deck_notes():
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation(PPTX)
    deck = []
    for i, s in enumerate(list(prs.slides)[:11], 1):
        m = re.match(r"\[(\d+):(\d+)-(\d+):(\d+), ([^\]]+)\]", s.notes_slide.notes_text_frame.text)
        assert m
        who = m[5]
        deck.append((int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4]), i, who))
    assert _guide_route() == deck


def test_the_numbers_the_guide_quotes_agree_with_the_results():
    cal = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
    row = next(r for r in cal["rows"] if r["split"] == "random" and r["seed"] == 0)
    assert f"{row['tau']:.4f}" in TEXT and f"{row['n_val_scores']:,}" in TEXT and f"{row['n_train']:,} / {row['n_val']} / {row['n_test']}" in TEXT
    assert cal["checks"]["all_equal"]
    assert f"{next(r for r in cal['rows'] if r['split'] == 'grouped' and r['seed'] == 0)['tau']:.3f}" in TEXT
    import pandas as pd
    aud = pd.read_csv(ROOT / "results" / "recovery_audit.csv").groupby("split").mean(numeric_only=True)
    for split in ("random", "grouped"):
        assert f"{aud.loc[split, 'hidden_rmse_all']:.4f}" in TEXT
    assert f"{100 * aud.loc['random', 'invalid_output_rate']:.2f}%" in TEXT and f"{100 * aud.loc['grouped', 'invalid_output_rate']:.2f}%" in TEXT
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    for m in ("masked_ridge", "nearest_prototype", "pseudo_inverse", "zero_fill", "correlation"):
        v = s[(s.experiment == "main") & (s.k_hidden == 1) & (s.sigma == 0.0) & (s.method == m)].masked_rmse_mean.iloc[0]
        assert f"{v:.3f}" in TEXT, m
    ps4 = json.loads((ROOT / "results" / "ps4_zero_state.json").read_text(encoding="utf-8"))
    assert f"{ps4['n_zero']:,} of {ps4['n_cycles']:,}" in TEXT


def test_the_large_error_and_negative_mean_numbers_in_the_guide_match_the_results():
    import pandas as pd
    gc = pd.read_csv(ROOT / "results" / "gate_cases.csv")
    d = gc[(gc["keys"] == "centroid") & (gc.k_hidden == 1) & (gc.sigma == 0.0) & (gc.method == "masked_ridge") & (gc.split == "random")]
    bad = int(round((d.bad_rate_all * d.n_cases).sum()))
    assert f"{bad} of {int(d.n_cases.sum()):,}" in TEXT and f"{round(100 * (1 - d.bad_flagged_share.mean()))}% pass" in TEXT
    nm = json.loads((ROOT / "results" / "negative_mean_diagnostic.json").read_text(encoding="utf-8"))["splits"]
    r = nm["random"]["by_sensor"]["PS4"]
    assert f"{r['negative_mean']} of {r['n']:,}" in TEXT and f"{r['negative_mean_accept_before_floor_check']} of them ACCEPTed" in TEXT
    assert all(b["negative_mean"] == 0 for k, b in nm["random"]["by_sensor"].items() if k != "PS4")
    g = nm["grouped"]["by_sensor"]["PS4"]
    assert f"flags {r['below_floor_accept_before']} of the {r['negative_mean_accept_before_floor_check']}" in TEXT
    assert f"**{r['between_accept_before']} (ordinary) and {g['between_accept_before']} (grouped) negative means between" in TEXT
    import pandas as pd
    a = pd.read_csv(ROOT / "results" / "recovery_audit.csv").groupby("split").mean(numeric_only=True)
    assert f"{100 * a.loc['random', 'accept_rate']:.2f}% / {100 * a.loc['grouped', 'accept_rate']:.2f}%" in TEXT
    assert f"{100 * a.loc['random', 'implausible_mean_flag_rate']:.2f}% / {100 * a.loc['grouped', 'implausible_mean_flag_rate']:.2f}%" in TEXT


def test_the_latency_numbers_in_the_guide_are_those_of_the_saved_demo_transcript():
    t = (ROOT / "results" / "live_demo_transcript_typical_accepted.txt").read_text(encoding="utf-8")
    inf = float(re.search(r"median of \d+ calls ([0-9.]+) ms", t).group(1))
    prep = float(re.search(r"median ([0-9.]+) ms", t).group(1))
    assert f"median {inf:.2f} ms" in TEXT and f"{prep:.2f} ms" in TEXT


def test_the_guide_states_the_floor_as_an_assumption_and_explains_model_id_versus_policy():
    low = TEXT.lower()
    for needle in ("assumption-based", "not a guaranteed limit", "gauge", "131", "71", "validity-v1", "validity-v2+assumed-pressure-floor", "q38", "q39"):
        assert needle in low, needle
    for banned in ("weakest bound valid under both", "physical floor", "holds under gauge and absolute conventions", "under either convention"):
        assert banned not in low, banned
    import pandas as pd
    a = pd.read_csv(ROOT / "results" / "recovery_audit.csv")
    assert set(a.policy_before) == {"validity-v1"} and set(a.policy_after) == {"validity-v2+assumed-pressure-floor"} and a.model_id.nunique() == len(a)

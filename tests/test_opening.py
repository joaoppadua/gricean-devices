"""Post hoc (spec 13.3): whether a response opens with one of the marks the `stripped` version removed."""
from pathlib import Path
import pandas as pd
import pytest
from gricean import opening as O
from gricean.io import write_jsonl

MODELS = ["m_base", "m_sft", "m_dpo"]
MARKS = "?!.,;:"


def _r(model, template, item, version, response, **changes):
    return {"item_id": item, "category": "indirect_request", "language": "en", "control": False, "version": version,
            "model": model, "template": template, "mode": "greedy", "seed": None, "prompt_text": "p",
            "stimulus_text": "p", "response": response, "stamp": "s", "stimuli_checksum": "c", **changes}


def rows(resp: Path) -> Path:
    base = [_r("m_base", False, "a", "stripped", "? Sure."), _r("m_base", False, "b", "stripped", " \n. And then"),
            _r("m_base", False, "a", "full", " It is noon."), _r("m_base", False, "b", "full", ""),
            _r("m_base", False, "a", "embedded", ". ignored"),                       # not a version that is read
            _r("m_base", False, "z", "full", "? no stripped version", category="malformed_instruction"),
            _r("m_base", False, "p", "stripped", "?", language="pt")]
    sft = [_r("m_sft", True, "a", "stripped", "?\n\nIt is noon."), _r("m_sft", True, "b", "stripped", "It is noon."),
           _r("m_sft", True, "a", "full", "It is noon."), _r("m_sft", True, "b", "full", "\"Noon,\" she said."),
           _r("m_sft", True, "a", "stripped", ", yes", mode="sample", seed=1),
           _r("m_sft", False, "a", "stripped", ""), _r("m_sft", False, "b", "stripped", "  ")]
    dpo = [_r("m_dpo", True, "a", "stripped", "It is noon."), _r("m_dpo", True, "b", "stripped", "It is noon.")]
    for name, rs in {"m_base__raw": base, "m_sft__tmpl": sft[:5], "m_sft__raw": sft[5:], "m_dpo__tmpl": dpo}.items():
        write_jsonl(resp / f"{name}.jsonl", rs)
    return resp


def load(resp: Path) -> pd.DataFrame:
    from gricean.report import _load_rows
    return _load_rows(resp)


@pytest.mark.parametrize("text, kind", [("? Sure", "mark"), (" \n. And", "mark"), (",", "mark"), ("Noon.", "text"),
                                        ("\"Noon\"", "other_punctuation"), ("— well", "other_punctuation"),
                                        ("¿Qué?", "other_punctuation"), ("", "no_text"), (" \n", "no_text"),
                                        ("1. First", "text")])
def test_first_visible_character_decides_the_kind(text, kind):
    assert O.opening(text, MARKS) == kind


def test_table_counts_the_ablated_items_in_full_and_stripped(tmp_path: Path):
    t = O.opening_table(load(rows(tmp_path)), MODELS, MARKS, "en")
    assert list(t.columns) == ["mode", "condition", "category", "model", "prompt", "n", "no_text", "mark",
                               "other_punctuation"]
    cell = lambda **k: t.loc[(t[list(k)] == pd.Series(k)).all(axis=1), ["n", "no_text", "mark", "other_punctuation"]].values.tolist()  # noqa: E731
    assert cell(mode="greedy", condition="stripped", model="m_base", prompt="raw") == [[2, 0, 2, 0]]
    assert cell(mode="greedy", condition="full", model="m_base", prompt="raw") == [[2, 1, 0, 0]]    # item z is not ablated
    assert cell(mode="greedy", condition="stripped", model="m_sft", prompt="template") == [[2, 0, 1, 0]]
    assert cell(mode="greedy", condition="full", model="m_sft", prompt="template") == [[2, 0, 0, 1]]
    assert cell(mode="greedy", condition="stripped", model="m_sft", prompt="raw") == [[2, 2, 0, 0]]
    assert cell(mode="sample", condition="stripped", model="m_sft", prompt="template") == [[1, 0, 1, 0]]
    assert set(t["condition"]) == {"full", "stripped"}
    assert list(dict.fromkeys(t["model"])) == MODELS
    with pytest.raises(ValueError, match="language"):
        O.opening_table(load(tmp_path), MODELS, MARKS)


def test_paired_compares_two_models_on_the_same_items(tmp_path: Path):
    got = O.paired(load(rows(tmp_path)), "m_sft", "m_dpo", MARKS)
    assert got == {"n": 2, "both": 0, "only_first": 1, "only_second": 0, "neither": 1, "p": 1.0}
    with pytest.raises(ValueError, match="same items"):
        O.paired(load(tmp_path), "m_sft", "m_base", MARKS)          # m_base has no templated response


def test_build_writes_the_tables_and_the_comparison(tmp_path: Path):
    rows(tmp_path / "resp")
    O.build(tmp_path / "resp", MODELS, tmp_path / "paper", MARKS, comparison=("m_sft", "m_dpo"))
    assert int(pd.read_csv(tmp_path / "paper" / "opening.csv")["mark"].sum()) == 4
    assert (tmp_path / "paper" / "opening_pt.csv").exists()
    text = (tmp_path / "paper" / "opening.txt").read_text()
    assert "marks=?!.,;:" in text
    assert "m_sft vs m_dpo: n=2 both=0 only_first=1 only_second=0 neither=1 mcnemar_exact_p=1.0000" in text
    O.build(tmp_path / "resp", MODELS, tmp_path / "paper2", MARKS)
    assert " vs " not in (tmp_path / "paper2" / "opening.txt").read_text()

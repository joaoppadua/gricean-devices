"""Post hoc (spec 13.3): does a response open with a mark that the `stripped` version removed?

The `stripped` version of a prompt has no punctuation (spec 4.3). A model that goes on writing the
prompt may supply the missing mark before anything else; a model that answers does not. Nothing here
rests on a code: every stored response to an ablated item is read, in `full` and in `stripped`."""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .report import MAIN_LANGUAGE, _languages, _load_rows, _one_language, _suffix
from .turns import mcnemar_exact

KINDS = ("no_text", "mark", "other_punctuation")
KEYS = ["mode", "condition", "category", "model", "prompt"]
CONDITIONS = ("full", "stripped")
COMPARISON = ("olmo_sft", "olmo_dpo")       # the one comparison, fixed before any count (spec 13.3)


def opening(text: str, marks: str) -> str:
    """What the first visible character of a response is: one of `marks` ("mark"), another punctuation
    character ("other_punctuation"), anything else ("text"), or nothing ("no_text"). Spaces and line
    breaks before it are skipped."""
    first = text.lstrip()[:1]
    if not first:
        return "no_text"
    if first in marks:
        return "mark"
    return "other_punctuation" if unicodedata.category(first).startswith("P") else "text"


def _ablated(resp: pd.DataFrame, models: list[str], language: str | None) -> pd.DataFrame:
    """The `full` and `stripped` responses to the items that have a `stripped` version, in one language."""
    df = _one_language(resp[resp["model"].isin(models)], language)
    items = set(df.loc[df["version"] == "stripped", "item_id"])
    return df[df["item_id"].isin(items) & df["version"].isin(CONDITIONS)]


def opening_table(resp: pd.DataFrame, models: list[str], marks: str, language: str | None = None) -> pd.DataFrame:
    """One row per mode, condition, category, model and form of prompt: the responses (`n`) and how many of
    them have no text, open with one of the marks, or open with another punctuation character."""
    df = _ablated(resp, models, language)
    kind = df["response"].map(lambda text: opening(text, marks))
    df = df.assign(condition=df["version"], prompt=np.where(df["template"], "template", "raw"),
                   **{k: kind == k for k in KINDS})
    table = df.groupby(KEYS).agg(n=("response", "size"), **{k: (k, "sum") for k in KINDS}).reset_index()
    order = {"mode": ["greedy", "sample"], "condition": list(CONDITIONS), "model": models,
             "prompt": ["template", "raw"]}
    rank = lambda col: col.map(lambda v: order[col.name].index(v)) if col.name in order else col   # noqa: E731
    return table.sort_values(["mode", "condition", "model", "prompt", "category"], key=rank).reset_index(drop=True)


def paired(resp: pd.DataFrame, first: str, second: str, marks: str, language: str = MAIN_LANGUAGE) -> dict:
    """Greedy responses of two models to the same templated `stripped` prompts: on how many items each opens
    with a mark, and the exact McNemar test on the items where they differ."""
    df = _ablated(resp, [first, second], language)
    df = df[(df["version"] == "stripped") & (df["mode"] == "greedy") & df["template"].astype(bool)]
    a, b = (df[df["model"] == m].set_index("item_id")["response"].map(lambda t: opening(t, marks) == "mark").sort_index()
            for m in (first, second))
    if a.empty or not a.index.equals(b.index) or a.index.duplicated().any():
        raise ValueError(f"{first} and {second} do not have the same items ({len(a)} and {len(b)})")
    only_first, only_second = int((a & ~b).sum()), int((~a & b).sum())
    return {"n": len(a), "both": int((a & b).sum()), "only_first": only_first, "only_second": only_second,
            "neither": int((~a & ~b).sum()), "p": mcnemar_exact(only_first, only_second)}


def build(resp_root: Path, models: list[str], out_dir: Path, marks: str,
          comparison: tuple[str, str] | None = None) -> dict:
    """Write `opening.csv` for each language, and `opening.txt` with the marks and the comparison."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resp = _load_rows(resp_root)
    languages = _languages(resp[resp["model"].isin(models)]) if not resp.empty else []
    for language in languages:
        opening_table(resp, models, marks, language).to_csv(out_dir / f"opening{_suffix(language)}.csv", index=False)
    lines = ["# opening punctuation (spec 13.3): post hoc, responses to the ablated items", f"marks={marks}"]
    got = None
    if comparison is not None and MAIN_LANGUAGE in languages:
        got = paired(resp, *comparison, marks)
        lines += ["# exploratory: fixed before any count in spec 13.3; greedy, templated, `stripped`, English",
                  f"{comparison[0]} vs {comparison[1]}: n={got['n']} both={got['both']} "
                  f"only_first={got['only_first']} only_second={got['only_second']} neither={got['neither']} "
                  f"mcnemar_exact_p={got['p']:.4f}"]
    (out_dir / "opening.txt").write_text("\n".join(lines) + "\n")
    return {"languages": languages, "comparison": got}

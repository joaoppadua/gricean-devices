import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from gricean.paths import enter_repo_root
    enter_repo_root(mo.notebook_dir())   # package paths are relative to the repo root
    import pandas as pd
    from pathlib import Path
    from gricean.stimuli import load_all, current_checksum, CATEGORIES
    from gricean.generate import prompt_forms
    from gricean.lm import ladders, load_registry
    return CATEGORIES, Path, current_checksum, ladders, load_all, load_registry, mo, pd, prompt_forms


@app.cell
def _(current_checksum, load_all, mo, pd):
    items = load_all()
    checksum = current_checksum()
    df = pd.DataFrame([{"id": i.id, "category": i.category, "language": i.language, "control": i.control,
                        "n_versions": len(i.versions), "prompt": i.prompt} for i in items])
    mo.md(f"**Frozen stimuli** · checksum `{checksum[:12]}…` · {len(items)} items")
    return checksum, df, items


@app.cell
def _(CATEGORIES, mo):
    category = mo.ui.dropdown(list(CATEGORIES), value=CATEGORIES[0], label="category")
    category
    return (category,)


@app.cell
def _(category, df, mo):
    mo.ui.table(df[df["category"] == category.value], selection=None)
    return


@app.cell
def _(category, items, mo):
    rows = []
    for it in items:
        if it.category == category.value:
            for v, text in it.versions.items():
                rows.append(f"| {it.id} | {v} | {text} |")
    mo.md("| id | version | prompt |\n|---|---|---|\n" + "\n".join(rows))
    return


@app.cell
def _(category, items, mo):
    _ids = [_it.id for _it in items if _it.category == category.value]
    item = mo.ui.dropdown(_ids, value=_ids[0], label="item")   # open on the first item of the category
    mo.vstack([mo.md("### The prompt as each model receives it (spec §3.4)"), item])
    return (item,)


@app.cell
def _(item, ladders, load_registry, mo, prompt_forms):
    # Read from the stored responses: the text below is the text that ran, not a re-rendering.
    _reg = load_registry()
    _forms = prompt_forms([_reg[_m] for _models in ladders().values() for _m in _models])
    _labels = {"none": "raw text: Stage 1 and Base, and the template control of SFT, DPO and Instruct",
               "chat": "OLMo chat template: SFT, DPO and Instruct",
               "alpaca": "Alpaca-style template: every model of the self-run ladder"}
    _blocks = []
    for _version in ("full", "stripped", "embedded"):
        for _form, _label in _labels.items():
            _text = _forms.get((item.value, _version), {}).get(_form)
            if _text is not None:
                _who = "raw text: every model" if _version == "embedded" else _label
                _blocks.append(f"**`{_version}`**, {_who}\n\n```text\n" + _text.rstrip("\n") + "\n```")
    mo.md("\n\n".join(_blocks) + "\n\nBoth templates end with a line break after the last marker; the model "
          "writes from there. The `embedded` version is never put in a template, for any model."
          if _blocks else "No stored responses for this item yet (`make generate`), so there is no prompt to show.")
    return


if __name__ == "__main__":
    app.run()

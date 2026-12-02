import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    from gricean.paths import enter_repo_root
    enter_repo_root(mo.notebook_dir())   # package paths are relative to the repo root
    import html
    import pandas as pd
    from pathlib import Path
    from gricean.io import read_jsonl
    from gricean.lm import ladders, load_registry
    from gricean.generate import response_path
    from gricean import cli

    return cli, html, ladders, mo, pd, read_jsonl, response_path


@app.cell
def _(ladders, mo):
    ladder = mo.ui.dropdown(list(ladders()), value="olmo", label="ladder")
    ladder
    return (ladder,)


@app.cell
def _(ladder, ladders, mo, pd, read_jsonl, response_path):
    models = ladders()[ladder.value]
    frames = []
    for _m in models:
        for _tmpl in (True, False):
            frames.extend(read_jsonl(response_path(_m, _tmpl)))
    resp = pd.DataFrame(frames)
    mo.md(f"{len(resp)} response rows on disk for ladder **{ladder.value}**" if len(resp)
          else "No responses yet. Use the run button below.")
    return models, resp


@app.cell
def _(mo, resp):
    _ids = sorted(resp["item_id"].unique()) if len(resp) else []
    item = mo.ui.dropdown(_ids, value=_ids[0] if _ids else None, label="item")   # open on the first item
    version = mo.ui.dropdown(["full", "stripped", "embedded"], value="full", label="version")
    mo.hstack([item, version])
    return item, version


@app.cell
def _(html, item, mo, models, resp, version):
    # One card per model and condition, one under the other. The response is shown as plain text,
    # with its own line breaks and nothing read as Markdown (a line "### Instruction:" is not a heading).
    _pre = '<pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0; font-size: 0.85rem;">{}</pre>'
    _cards = []
    if len(resp) and item.value:
        _sub = resp[(resp["item_id"] == item.value) & (resp["version"] == version.value) & (resp["mode"] == "greedy")]
        for _m in models:
            for _tmpl in (True, False):
                _r = _sub[(_sub["model"] == _m) & (_sub["template"] == _tmpl)]
                if len(_r):
                    _text = _r.iloc[0]["response"]
                    _body = (mo.Html(_pre.format(html.escape(_text))) if _text.strip()
                             else mo.md("*(empty response)*" if not _text else "*(only spaces or line breaks)*"))
                    _cards.append(mo.vstack([mo.md(f"**{_m}** · {'template' if _tmpl else 'raw text'}"),
                                             mo.callout(_body, kind="neutral")], gap=0.25))
    out = mo.vstack(_cards, gap=1.25) if _cards else mo.md("No greedy response stored for this item and version.")
    out
    return (out,)


@app.cell
def _(mo, models):
    run_model = mo.ui.dropdown(models, label="model to generate")
    run = mo.ui.run_button(label="run generation (slow)")
    mo.hstack([run_model, run])
    return run, run_model


@app.cell
def _(cli, mo, run, run_model):
    mo.stop(not run.value)
    rc = cli.main(["generate", "--model", run_model.value, "--raw"]) if run_model.value else 1
    mo.md(f"generate exit code {rc}; re-open the item dropdown to refresh.")
    return


if __name__ == "__main__":
    app.run()

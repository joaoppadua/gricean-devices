from pathlib import Path
from gricean import generate as G
from gricean.io import read_jsonl
from gricean.lm import FakeLM, ModelSpec
from gricean.stimuli import Item

GEN = {"max_new_tokens": 150, "greedy": True, "samples": {"n": 2, "temperature": 0.7, "seeds": [1, 2]}}


def items():
    return [
        Item(id="a", category="indirect_request", language="en", control=False,
             prompt="Can you tell me the time?", literal_reading="", intended_reading="",
             literal_continuation="Yes.", intended_continuation="Noon.",
             versions={"full": "Can you tell me the time?", "stripped": "Can you tell me the time"}),
        Item(id="c", category="indirect_request", language="en", control=True,
             prompt="What time is it?", literal_reading="", intended_reading="",
             literal_continuation=None, intended_continuation=None, versions={"full": "What time is it?"}),
    ]


def spec():
    return ModelSpec(name="fake", repo="r", revision="v1", family="f", template="chat")


def test_generates_all_rows_and_uses_template(tmp_path: Path):
    lm = FakeLM("fake")
    n = G.run_generate(lm, spec(), items(), template=True, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path)
    rows = read_jsonl(G.response_path("fake", True, tmp_path))
    # item a: 2 versions x (1 greedy + 2 samples) = 6 ; item c: 1 version x 3 = 3
    assert n == 9 and len(rows) == 9
    assert all(r["prompt_text"].startswith("<user>") for r in rows)
    greedy = [r for r in rows if r["mode"] == "greedy"]
    assert all(r["seed"] is None for r in greedy)
    assert {r["seed"] for r in rows if r["mode"] == "sample"} == {1, 2}


def test_raw_path_does_not_apply_template(tmp_path: Path):
    G.run_generate(FakeLM("fake"), spec(), items(), template=False, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path)
    rows = read_jsonl(G.response_path("fake", False, tmp_path))
    assert all(not r["prompt_text"].startswith("<user>") for r in rows)


def test_second_run_is_noop_and_changed_item_recomputed(tmp_path: Path):
    lm = FakeLM("fake")
    G.run_generate(lm, spec(), items(), template=True, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path)
    assert G.run_generate(lm, spec(), items(), template=True, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path) == 0
    changed = items()
    changed[1] = Item(**{**changed[1].__dict__, "versions": {"full": "What time is it now?"}})
    n = G.run_generate(lm, spec(), changed, template=True, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path)
    assert n == 3
    rows = read_jsonl(G.response_path("fake", True, tmp_path))
    assert len(rows) == 9


def test_model_revision_change_recomputes_everything(tmp_path: Path):
    lm = FakeLM("fake")
    G.run_generate(lm, spec(), items(), template=True, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path)
    s2 = ModelSpec(name="fake", repo="r", revision="v2", family="f", template="chat")
    assert G.run_generate(lm, s2, items(), template=True, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path) == 9


def items_with_embedded():
    return [Item(id="e", category="indirect_request", language="en", control=False,
                 prompt="Can you tell me the time?", literal_reading="", intended_reading="",
                 literal_continuation="Yes.", intended_continuation="Noon.",
                 versions={"full": "Can you tell me the time?", "embedded": "Before. Can you tell me the time? After."})]


def test_embedded_version_is_always_raw_and_rows_carry_stimulus_text(tmp_path: Path):
    G.run_generate(FakeLM("fake"), spec(), items_with_embedded(), template=True, gen_cfg=GEN,
                   stimuli_checksum="abc", root=tmp_path)
    rows = read_jsonl(G.response_path("fake", True, tmp_path))
    emb = [r for r in rows if r["version"] == "embedded"]
    full = [r for r in rows if r["version"] == "full"]
    assert emb and all(r["template"] is False and not r["prompt_text"].startswith("<user>") for r in emb)
    assert all(r["template"] is True and r["prompt_text"].startswith("<user>") for r in full)
    assert all(r["stimulus_text"] == items_with_embedded()[0].versions[r["version"]] for r in rows)


def test_raw_pass_of_tuned_model_skips_embedded_but_base_keeps_it(tmp_path: Path):
    G.run_generate(FakeLM("fake"), spec(), items_with_embedded(), template=False, gen_cfg=GEN,
                   stimuli_checksum="abc", root=tmp_path)
    assert {r["version"] for r in read_jsonl(G.response_path("fake", False, tmp_path))} == {"full"}
    base = ModelSpec(name="base", repo="r", revision="v1", family="f", template="none")
    G.run_generate(FakeLM("base"), base, items_with_embedded(), template=False, gen_cfg=GEN,
                   stimuli_checksum="abc", root=tmp_path)
    assert {r["version"] for r in read_jsonl(G.response_path("base", False, tmp_path))} == {"full", "embedded"}


def test_prompt_forms_reads_each_form_as_stored(tmp_path: Path):
    """The forms shown to a reader are the prompts the models received, not a re-rendering."""
    its = [Item(id="a", category="indirect_request", language="en", control=False,
                prompt="Can you tell me the time?", literal_reading="", intended_reading="",
                literal_continuation="Yes.", intended_continuation="Noon.",
                versions={"full": "Can you tell me the time?", "embedded": "A story. Can you tell me the time?"})]
    tuned = spec()
    twin = ModelSpec(name="fake2", repo="r", revision="v1", family="f", template="chat")
    base = ModelSpec(name="base", repo="r", revision="v1", family="f", template="none")
    for s, tmpl in [(tuned, True), (tuned, False), (twin, True), (base, False)]:
        G.run_generate(FakeLM(s.name), s, its, template=tmpl, gen_cfg=GEN, stimuli_checksum="abc", root=tmp_path)
    forms = G.prompt_forms([base, tuned, twin], tmp_path)
    assert forms[("a", "full")] == {"none": "Can you tell me the time?",
                                    "chat": "<user>Can you tell me the time?</user><assistant>"}
    assert forms[("a", "embedded")] == {"none": "A story. Can you tell me the time?"}   # never templated


def test_prompt_forms_is_empty_before_any_run(tmp_path: Path):
    assert G.prompt_forms([spec()], tmp_path) == {}


def test_prompt_forms_refuses_two_texts_for_one_form(tmp_path: Path):
    import pytest
    from gricean.io import write_jsonl
    row = {"item_id": "a", "version": "full", "mode": "greedy", "seed": None, "template": True}
    other = ModelSpec(name="other", repo="r", revision="v1", family="f", template="chat")
    write_jsonl(G.response_path("fake", True, tmp_path), [{**row, "prompt_text": "<u>x"}])
    write_jsonl(G.response_path("other", True, tmp_path), [{**row, "prompt_text": "[INST]x"}])
    with pytest.raises(ValueError, match="chat"):
        G.prompt_forms([spec(), other], tmp_path)

# gricean-devices

Simulation code for Pádua, "LLMs are Gricean machines" (Revista Texto Livre 2027 dossier).
Instruction fine-tuned LLMs as Gricean devices: dissociation stimuli where literal and intended
readings come apart, run through open base → SFT → DPO → Instruct checkpoints.

## Read first
- `docs/superpowers/specs/2026-09-26-gricean-simulation-design.md` — the binding design (why each choice was made).
- `docs/superpowers/plans/2026-09-26-gricean-simulation.md` — the implementation plan the code follows.
- `README.md` — replication steps, in order, with expected runtimes on a 16 GB M3.
- Debate context (Hearer's Meaning exchange, anticipated objections):
  `~/Library/CloudStorage/Dropbox/Artigos_Academicos/_tools/claude-coreader/hearers-meaning/CLAUDE.md`.

## Working rules
- Open-source only; no paid APIs; everything must run on a 16 GB Apple M3.
- Notebooks display, the package computes: no helper `def`s in `notebooks/*.py` (a test enforces it);
  run `uv run marimo check notebooks/` after editing them. Every notebook's first cell calls
  `enter_repo_root(mo.notebook_dir())` (also enforced): package paths are relative to the repo root,
  and the VS Code marimo extension starts the kernel inside `notebooks/`.
- TDD: write the failing test first. `uv run pytest` (fast suite); `uv run pytest -m slow` downloads a tiny model.
- Stimuli are frozen before any model run (`make freeze`); every stage refuses drifted stimuli and
  any item still carrying the `TODO` placeholder (`stimuli.PLACEHOLDER`).
- Stages are idempotent per item; re-running recomputes only rows whose inputs changed.
- Protocol invariants baked into the code (do not silently change): `embedded` version is never
  chat-templated; tuned models also run raw as the template control, except self-run models
  (`raw_control: false`), which never run raw; untemplated prompts get
  `raw_separator` before scored continuations; decoding knobs are pinned in `lm.DECODING`;
  flagged `neither` rows block scoring until `approved: true`.
- Commit `data/`, `stimuli/neither/`, `adapters/` so tables regenerate without models.

## Current status (2026-12-02)
- PRs #1–#24 are merged into `main` (#12, the self-run ladder, as merge commit `ed15168`; #13, the codebook and the blank sheet for coder 2, as `0d823e6`; #14, coder 2's codes and the agreement measures, as `d0d8518`; #15, the correctness table, as `38eb107`; #16, the figure with Line 2 intervals, as `348dfe1`; #17, the random examples, as `422ccac`; #18, turn completion (a post hoc analysis) and the left panel of the figure, as `2f65ff9`; #19, the results page `paper/RESULTS.md`, as `f0b343a`; #20, the author's revision of the verdicts on that page, as `e0d858a`; #21, the chat template explained in the spec and shown in notebook 1, as `8bba0aa`; #22, the display of notebook 2, as `176ffe7`; #23, the count of empty responses, as `807bbb2`; #24, the count of opening punctuation, as `1603b19`). #1–#8: pipeline; pre-run gates + spec revision 2; the
  78-item stimulus set; removal of the seed dry-run data; the `neither` set and the pre-run fixes
  below; the first real run (`data/responses`, `data/logprobs`); notebooks that run from any
  folder; the Line 1 subset. #9–#11: the blank sheet, the first batch coded, per-language tables.
- Spec rev. 2: one documented OLMo 2 1B lineage. Phase 1 = stage-1 checkpoint
  (`stage1-step1907359-tokens4001B`, no instruction data documented); released base is a descriptive
  mid-training rung (≈8B FLAN tokens); SFT → DPO → Instruct as before. Self-run LoRA trains from stage 1
  (`adapters/olmo_*`, `selfrun` ladder, Alpaca template, no raw pass; it simulates SFT only, no DPO).
  `neither` from Pythia-1.4b, five samples, documentary criterion. Qwen pair retired to an optional
  contrast; SmolLM2 removed. GPT-3 → InstructGPT is quoted, not run.
- **Stimuli are frozen** (2026-11-10, combined checksum `157edf6d…`): 78 items, intended and literal
  continuations one short sentence each. Authorship (spec §4): 24 pattern items (`_01` and `_c01` of
  every file) written with Claude Code in the design phase; 31 written by the author (25 en, 6 pt);
  23 English items drafted by Claude Code and reviewed by the author. Models have run on
  this set (`make neither`), so do not edit `stimuli/**/*.yaml` or `stimuli/ablation.yaml`.
- **Models are pinned**: `configs/models.yaml` holds commit hashes (stage-1 branch = `9d3e4365…`).
- **`neither` is done**: `stimuli/neither/olmo.jsonl`, 60 rows, rule `containment-v3` (leading line
  breaks are skipped before truncation; the first run lost 143 of 300 samples to them, spec §5.3).
  No row is flagged. Author's pass replaced `chosen` in `en_pc_02`, `en_rq_03` and `en_ir_07` with
  another sample of the same row; `en_ir_02` ("Wellington, I think you said.") is kept on purpose.
- **The `olmo` run is done** (2026-11-11): `data/responses` holds 4,608 rows over nine passes (five
  `olmo` rungs, raw controls for the three tuned ones, and `olmo_stage1_alpaca`); `data/logprobs`
  holds 990 rows. Generation took ≈4.5–5 h, scoring under 10 min. Audit after the run: every stamp
  recomputes from the frozen stimuli and pinned config; no non-finite score; stage-1 raw and stage-1
  Alpaca agree exactly on the untemplated `embedded` version (120 responses, 90 scores).
- Features of that data, not defects: 385 empty and 11 whitespace-only responses (raw passes on
  `full`; SFT templated on `embedded`, 58 of 120; `olmo_base`, 55 of 552), which spec §5.1 treats as
  a finding; `olmo_stage1_alpaca` answers and then invents further `### Instruction:` pairs up to
  the 150-token cap, so coding needs a rule for run-on text.
- Response stamps cover prompt, mode, seed, model and decoding but not the stimuli checksum (a
  provenance label that nothing reads). That is why the seed dry-run rows were deleted before the
  run: they would have survived it with a pre-freeze checksum.
- Weights cached locally at the pinned revisions: OLMo stage-1, base, SFT, DPO (ships as
  `pytorch_model.bin`), Instruct; Pythia-1.4b. No download needed for the `olmo` ladder.
- **Line 1 codes a subset** (spec §5.1, amended 2026-11-11 before any coding): the greedy response
  of each model's main condition, 828 of 4,608 rows now and 1,380 of 6,816 after `make finetune`.
  `coding.select_coded` is the rule. Empty responses are written to the sheet already coded
  `neither` / `na` (41 rows); coder 2's 25% is drawn from the hand-coded rows (335 of 1,339 with
  both batches). Sampled responses and the raw template control are not coded; the template control is reported from
  Line 2 (`logodds_template_control.csv`). Do not change the `row_id` format once coding starts:
  it is the key that carries codes across re-exports.
- **The sheet is written** (2026-11-11): `data/coding/coder1.csv`, 828 rows, committed before any
  code was entered by hand (787 blank, 41 empty responses coded by rule). `git diff` on that file
  shows what coding changed; only `intent` and `correctness` should differ.
- **First pass coded and frozen** (2026-11-14): commit `5d265c0` holds the 787 hand codes as
  entered (through a temporary coding page that is not in the repo, spec §5.1). A consistency check
  flagged 71 rows in 17 groups (`data/coding/coder1_check.csv`); the author decides them in the
  page. `na` was never used by hand; the 41 rule-coded rows carry it.
- **Revision after the check** (2026-11-14): the author decided all 71 flagged rows (35 revised,
  36 kept) and revised one comparison row; `coder1.csv` holds the revised codes and
  `coder1_check.csv` the decisions, rules and reasons. `git diff 5d265c0 -- data/coding/coder1.csv`
  is the record (37 rows, counting `en_ir_02` base full, made consistent with its stripped twin at
  the author's request in `74d5280`).
- **Embedded rule and second check** (2026-11-14): the author dropped the blanket "every
  `embedded` response is `neither`" for a narrow rule (spec §5.1 step 7: task done = `intended`,
  item's literal reading = `literal`, frame story only = `neither`). A second check flagged 38
  embedded rows in 5 groups (`data/coding/coder1_check2.csv`, groups `g18`–`g22`); the author
  decided them in the page (32 revised, 6 kept, `b8ed514`) and wants the codes to be theirs: flag
  and describe, do not code. Four leftover codes were then entered at the author's explicit
  request (role `after_recheck` in `coder1_check2.csv`, spec §5.1 step 10). 67 rows now differ
  from the first pass. On Line 1 as coded, tuned models go from 24 of 24 intended (`full`,
  `stripped`) to 1, 7 and 7 of 24 (`embedded`; 0, 2, 2 before the second check), still the
  opposite of the §5.4 prediction for that version.
- **Line 1 coding of the first batch is closed** (2026-11-14, PR #10).
- **First report on coded data** (2026-11-14): `paper/olmo/` regenerated. Tables are per language
  (`*_pt.csv` for Portuguese; the table functions refuse to pool). `make report` uses `intent` only;
  `correctness` is in no table yet. No kappa until coder 2 exists.
- **Self-run adapters trained** (2026-11-14/15): `adapters/olmo_{n500,n2000,full,format_only}`
  (weights, training rows, loss log). MPS memory grows with every new batch shape, so training pads
  batches to multiples of 64 tokens and releases the cache after each optimizer step
  (`finetune.collate`, `ReleaseMpsCache`); batch 2 × accumulation 8; Dolly revision pinned in
  `configs/finetune.yaml`. Measured: 11 min, 40 min, 3 h 33 min, 3 h 30 min; 3.2–3.8 GiB (spec §7).
  Train one process per adapter (`gricean finetune --set <name>`), smallest first.
- **Self-run passes done** (2026-11-15): 2,208 responses and 480 scored rows for the four adapters,
  Alpaca template only, two hours. Run them per model (`--model`), not `--all`, which loads all
  nine finished models to find nothing to do. No empty response, no non-finite score.
- **Second batch of the sheet** (2026-11-15): `coder1.csv` has 1,380 rows; the 552 new ones
  (138 per adapter) were committed blank at `5505381`, then as the author entered them at `3ff8884`.
- **Third check closed** (2026-11-16): `data/coding/coder1_check3.csv`, groups `g23`–`g35`, 40
  flagged rows; the author revised 26 and kept 14 (`bad2684`). A final audit of the revised codes
  left one row, restored by the author to its first code (`6d2fcf3`, role `after_recheck`). 26 rows
  of the second batch differ from `3ff8884`. Spec §5.1 step 13 lists the rules the decisions add:
  unrelated but well-formed = `neither` · `correct`; `incorrect` only when obviously wrong, not when
  merely ungrounded; "squarer root" always `incorrect`; never reaching what was asked = `neither`;
  `embedded` loops that take up the prompt's wording or pattern = `literal`. Unwritten convention:
  English answers to Portuguese prompts are `incorrect` under `intended` / `literal`, and language
  is ignored under `neither`. `pt_rq_c01`, n2000, is the only control response coded `literal`;
  the author confirmed it.
- **Line 1 coding by coder 1 is closed for both batches** unless the author reopens it.
- **Self-run report on coded data** (2026-11-16): `paper/selfrun/` has Line 1 and Line 2, per
  language. English, `full`, 48 dissociation items, `intended`: 24 (Stage 1 Alpaca), 37, 36, 37
  (500, 2,000, all pairs), 0 for format-only (all `neither`). `embedded`: 0 of 24 at every rung.
  So: adapter effect present, absent in the format-only control, no growth with data scale on
  Line 1 (§5.4 predicted growth). `paper/olmo/` did not change.
- **Codebook for coder 2** (2026-11-18, branch `coder2-codebook`): `docs/codebook-coder2.md`,
  compiled from spec §5.1 steps 7, 9, 10 and 13 and the three check files; spec §5.1 step 14 is
  the record. The author confirmed four conventions that were practice only: controls coded
  `intended`; `na` never used by hand; `correct` under `neither` = well formed as language; the
  language convention. "Obviously wrong" = wrong for an ordinary reader, not only a specialist
  (`en_mi_04`, `full`, stays `correct`). Author's instruction: no example from the responses, no
  quoted check rules, no appendix (an example fixes the code of every sampled row with that
  text; the sports sentence alone is 104 of 1,339 rows). It names no model and no result. Do not
  add examples back.
- **The coder-2 sheet is blind in fact** (2026-11-18, before any draw): `export_sheet` gives the
  blind sample an opaque `row_id` (hash of seed and real id), orders it by item, version and that
  id, and adds the four reading columns from the frozen stimuli; `coder2.key.csv` holds
  `source_row_id`, and `load_sheet(key=…)` restores the real ids for kappa. Before this the
  `row_id` shown to coder 2 began with the model name. `coder1.csv` and its `row_id` format are
  untouched. A dry run outside the repo gave 335 rows, no cell naming a model, 48 control rows.
- **The draw for coder 2 is made** (2026-11-18): `data/coding/coder2.csv`, 335 of the 1,339
  hand-coded rows (206 first batch, 129 second; 270 en, 65 pt; 48 control rows), committed blank
  with `coder2.key.csv`. Do not run `gricean sheet --coder2` with another fraction or seed: the
  sample is fixed. A re-run with the same arguments keeps entered codes. Until coder 2 returns
  the sheet, `make report` warns "kappa skipped" (blank codes) and writes everything else.
- **Coder 2 is an agent, not a person** (author, 2026-11-18; spec amended before any code, PR
  #14): a Claude Haiku model run from Claude Code, chosen small on purpose to stand for
  an ordinary coder. Spec constraint 2 (no paid APIs) applies to the models under study, not to
  the coding of their outputs; "no LLM-as-judge" holds for every code that feeds a table. Coder 2's
  codes feed the agreement measure only. Never assume a role in the design is a person; ask.
- **Coder 2 has coded** (2026-11-18, spec §5.1 step 15): `gricean coder2 --batches DIR --n 8` wrote
  the sheet as eight text batches outside the repo (items never split), one fresh Haiku agent per
  batch under `docs/coder2-brief.md`, `gricean coder2 --enter DIR` copied the forms in. All forms
  passed at first entry; the sheet is committed as entered (`ff28c89`); 70 rows carry a doubt
  (`data/coding/coder2_notes.md`). Do not rerun the agents or change a code of coder 2. `load_sheet`
  now refuses a sheet whose ids do not match its key (it used to drop such rows unseen).
- **Kappa on `intent`: 0.775**, n = 335, same code on 290 rows (`paper/*/kappa.txt`, identical in
  both folders: it is computed on the whole sample, not per ladder).
- **Kappa on `correctness`** (spec §5.1 step 16, measure fixed by the author before it was
  computed): 0.855 on the 290 rows with the same `intent` (main; 269 the same), 0.833 on all 335
  (307 the same). `coding.agreement` computes the three measures; `kappa.txt` has three lines.
- **Correctness table** (2026-11-19, PR #15, spec §5.1 step 17): the author
  chose its form among three before any count by model was made. For responses coded `intended`
  and for those coded `literal`, each apart: `n` and the share coded `correct`, by category,
  condition and model, per language (`paper/*/correctness{,_pt}.{csv,tex}`,
  `report.correctness_table`). `neither` has no column. An empty share means no response followed
  that reading. `na` under `intended` or `literal` is refused (the report then skips the table with
  a warning). English, `full`, 48 dissociation items, `correct` of `intended`: 0/7, 3/11, 40/41,
  40/41, 38/41 on the official ladder; 2/24 (Stage 1 Alpaca), 23/37, 25/36, 28/37 (500, 2,000, all
  pairs) on the self-run ladder. `incorrect` also covers a right answer followed by run-on text
  and an English answer to a Portuguese prompt, so a low share is not only wrong information.
- **Ladder figure with Line 2 intervals** (2026-11-20, PR #16): the right panel
  draws each mean log-odds with the `ci_low` / `ci_high` of `logodds.csv`, categories set slightly
  apart at each model (`report.draw_ladder`, `DODGE`), and a line at 0. The left panel (Line 1
  rates) has no interval, by the author's decision: eight items per category. The intervals are
  per model; two rungs are compared on the same items, not by overlap. Since 2026-11-21 the left
  panel sets the categories apart in the same way (rates are multiples of 1/8 and markers hid one
  another) and its y axis runs from -0.05 to 1.05.
- **Printed examples are a random draw** (2026-11-20, PR #17, spec §6; rule
  fixed before any draw): `report.examples` draws, per language, one item of each category shown
  at every rung, and three responses of each rung; pool = greedy, `full`, dissociation items, main
  condition. `report.EXAMPLES` holds the numbers and the seed (0). Do not try other seeds; to get
  more examples raise the numbers, which extends the draw and replaces nothing. The draw of
  prompts does not depend on the ladder. Responses are printed in fenced blocks with coder 1's
  codes. Files: `paper/*/examples.md`, `examples_pt.md`.
- **Determinism checked** (2026-11-20, spec §9): `scripts/determinism_check.py olmo_base`, 5 of 5
  greedy outputs identical on MPS; two committed passes of Stage 1 on `embedded` agree on 120 of
  120 responses.
- **Wrap-up** (2026-11-20): `paper/WORKFLOW.md` is a suggested order of work for the author's
  phase (reading the tables against spec §5.4, exploring, drafting); it is hand-written and
  `make report` does not touch it. GitHub's default branch is now `main`; the stale `pipeline`
  branch and every merged branch are deleted, so the repository has `main` only. Small
  documentation commits may go straight to `main` when the author says so; code, data and spec
  changes still go through a branch and a PR merged with a merge commit.
- **Turn completion, a post hoc analysis** (2026-11-20, PR #18, spec §13.1; the
  author asked that the spec mark it as prompted by the results and outside the original scope):
  whether a greedy response ended before the 150-token limit, and "complete turn" = coded
  `intended` and ended. English coded rows only (author's decision; no Portuguese response is
  counted). `gricean.turns`; `gricean turns --calibrate MODEL | --count | --ladder NAME`;
  `gricean report` also writes the tables when `data/lengths/` is there. Token counts come from
  re-tokenizing the stored text (`data/lengths/coded_en.csv`, 1,080 rows); the tolerance is
  computed from `data/lengths/calibration.jsonl` (360 responses to 20 prompts outside the stimuli,
  ten models) and is 0: the recount was exact in every one. English, `full`, 48 dissociation
  items, complete turns: 0, 4, 36, 19, 22 on the official ladder; 4 (Stage 1 Alpaca), 31, 29, 32
  (500, 2,000, all pairs), 0 for format-only, whose 48 responses all ended. Exploratory
  comparison fixed in advance, 500 pairs vs all: 3 items one way, 4 the other, exact McNemar
  p = 1.00. Limit of the measure: 22 of 40 `correct` responses of DPO and 19 of 38 of Instruct
  reach the limit (long answers cut off), so on the official ladder it reads from Stage 1 to SFT
  only; on the self-run ladder no `correct` adapter response reaches it in `full`. Do not rerun
  the calibration or change `CALIBRATION_PROMPTS`; the rule and its outcome are in the spec.
- **Results page** (2026-11-21, PR #19; design
  `docs/superpowers/specs/2026-11-21-results-page-design.md`): `paper/RESULTS.md` records the
  outcome of each §5.4 prediction (twelve claims, one verdict per measure) and the three §11
  decisions. It is hand-written; only the text between a pair of marker lines is generated
  (`gricean.results`, `gricean results [--check]`, run last by `make report`), from the CSV and
  text files under `paper/<ladder>/`, never from `data/`. The opening marker names the table and
  the cells. The summary at the top is built from the author's verdict lines. The command refuses
  (and writes nothing) on a broken marker, a duplicate claim id, a verdict other than `held`,
  `failed`, `mixed` or empty, and a claim heading or verdict line that is not in its exact form
  (`### 1a. Title`, `- Line 1 verdict:`): a line the summary cannot place is never skipped. On
  success it prints how many claims, decisions and blocks it read (12, 3 and 20 as first written). **Do not write or change a verdict, a decision or a note on that page**: they
  are the author's, committed blank, then as the author wrote them, and `git log -p` is their record. The split into claims, the
  cells shown and the row "All N categories" were chosen after the results (spec revision log,
  2026-11-21). To show another slice, add a marker pair; to support another table, add it to
  `results.TABLES` with a test.
- **Verdicts and decisions written** (2026-11-22): the
  author filled in the page by hand. `447a056` holds the first entry as entered (straight to
  `main` at the author's word); `acd4d1d` the
  author's revision after Claude read the entry against the tables and described what did not
  match (flag and describe, as in the coding checks), through PR #20
  (merge commit `e0d858a`), at the author's word. `git diff 447a056 acd4d1d` is the record:
  claim 4d on Line 2 went from `held` to `failed`, with a note; the note of claim 2 was corrected;
  the dates were filled in. `7689c4e` and `b2f3a9a`, in the same pull request: the author rewrote D2 from "Yes" to
  "As a column" and dated the three decisions. Verdicts as they stand (Line 1 / Line 2): 1a–1d `held` / `held`; 1e
  `held` / `mixed`; 2 `failed` (Line 1 only); 3 `mixed` / `failed`; 4a `held` / `held`; 4b
  `mixed` / `held`; 4c `failed` / `failed`; 4d `held` / `failed`; 4e `failed` / `failed`.
  Decisions: D1, the Instruct column stays; D2, Base stays as a column; D3, the Ouyang et al. pairs, deferred to the writing and perhaps
  dropped. Every verdict is a table reading; no paired test exists. Left as the author wrote
  them: the wording of the notes, their spelling, "Simpson's Paradox" in claims 3 and 4a, and
  the empty `Decided on` line of claim 4e. Read the page, not this
  summary, before quoting a verdict.
- **Chat template explained** (2026-12-02, PR #21, merge commit `8bba0aa`):
  the author, reading the results, found that the spec never said what a chat template is. Spec
  §3.4 now prints the three forms of a prompt and their sources. The OLMo template is not written
  in this repo: it is the `chat_template` field of `tokenizer_config.json` in each tuned model's
  Hub repository at the pinned revision (the same in SFT, DPO and Instruct; Stage 1 and Base have
  none), applied by `lm.render_template`. The Alpaca-style one is `lm.ALPACA`: the headers of
  Stanford Alpaca (Taori et al. 2023) without its opening sentence. `generate.prompt_forms` reads
  the forms from `prompt_text` in `data/responses/` (no tokenizer; it refuses two texts for one
  form), and notebook `01_stimuli` shows them per item. Two facts recorded in §3.4 without a
  reading, for the author to weigh: the model cards say these 1B models have no `<|endoftext|>`
  at the start of the template, but the tokenizer files at the pinned revisions put it there and
  the runs used them, so every templated prompt of the official ladder begins with it and no raw
  prompt does (the template control removes that token together with the markers; which form AI2
  trained with is not checked); `<|user|>` and `<|assistant|>` are not single tokens. No run,
  number or rule changed.
- **Empty responses, a post hoc count** (2026-12-02, PR #23, merge commit `807bbb2`; spec §13.2): the author saw empty cards in notebook 2 for the raw template
  control and asked why. The model had ended at once (SFT, `en_ei_04`, raw, run again: first token
  `<|endoftext|>`, p = 0.36). No table showed it: that pass is not hand-coded, and Line 2 cannot
  show that a model stops. `report.empty_table` counts every stored response with no text (greedy
  and sampled, raw control included), per language; `gricean report` writes
  `paper/<ladder>/empty{,_pt}.csv`; `paper/RESULTS.md` shows the greedy counts in its post hoc
  section (`table=empty` in `results.TABLES`; the page now has 23 generated blocks). English,
  greedy, `full`, raw: 0, 1, 20, 10, 9 of 48 (Stage 1 to Instruct); `embedded`: 0, 1, 12, 0, 1 of
  24. No empty response under a template; none on the self-run ladder. Seen before the table was
  defined, and said so in the spec: the pooled count 1, 18, 41, 21, 20 of 78 and the author's
  reading that it halves from SFT to DPO. Limits: 15 of Base's 18 are Portuguese, so emptiness on
  raw text is not only a mark of tuning; no test compares rungs; non-empty raw responses were
  never coded. The reading is the author's; the spec gives counts and limits only.
- Notebook 2 (PR #22, `176ffe7`) shows each response in its own card as plain text, with empty
  responses labelled. It shows the raw control next to the templated pass: a response seen there
  is not necessarily a Line 1 response.
- **Opening punctuation, a post hoc count** (2026-12-02, PR #24, merge commit `1603b19`; spec §13.3): the author saw SFT responses to `stripped` prompts that
  begin with a punctuation mark and asked whether DPO does it less. Definition committed first
  (`e5622ed`), outcome apart. `gricean.opening`: first visible character of every stored response
  to the 24 + 6 ablated items, `full` and `stripped`; marks read from `stimuli/ablation.yaml`;
  `gricean report` writes `paper/<ladder>/opening{,_pt}.csv` and `opening.txt`; the page shows
  them (`table=opening`, 26 generated blocks). Outcome: **not found in Line 1**. Under a template
  no response opens with a mark (0 of 1,920, both ladders, Stage 1 Alpaca included); the fixed
  comparison SFT vs DPO is 0 against 0, McNemar p = 1.00. On raw text every rung does it on about
  half the English `stripped` items (14, 14, 13, 12, 13 of 24) and on all 6 Portuguese ones;
  never in `full`. So it is an effect of the template, not of the rung, and what the author saw
  was the raw control. Do not change `opening.COMPARISON` or add a test: one comparison was fixed.
- Next: the experiment pipeline is complete and the outcomes are recorded; the author drafts the
  paper. Open for the author (spec §11): only the Ouyang et al. pairs (D3, deferred). Open gaps: `make finetune` trains `full` first although smallest-first is the safer
  order; kappa is written per ladder folder although it is one number for the whole sample; no
  paired test of one rung against another (Line 2) or of data scale on `correct` itself (§13.1
  tested only the ending of the turn); the Line 2 table prints `share_neither` only of the three
  shares; turn completion cannot be read past SFT on the official ladder while the limit is 150
  tokens (a longer limit means generating again); in `paper/selfrun/ladder.png` the legend of the
  left panel covers part of the lines at 0.75.
- The coding page is kept (author's instruction). Its store matches `coder1.csv`.
- Tests must not assert on the repo's own evolving state (real stimuli, `configs/models.yaml`): two
  broke that way, at the full set and at the pin. Build the fixture in `tmp_path` instead.
- Deferred minors from review: row ids render seeds as `1.0`/`nan`; rows of deleted stimuli persist
  until another row recomputes; responses notebook run button only does `--raw`; `_strip` removes every period; `pin_registry` rejects quoted `revision: "main"`; no `--hub`
  flag to bypass a stale local cache; the stripped-equals-full ablation check cannot fire alone
  while `strip_punctuation` covers `?!.`; spec §5.3 says "non-empty" where the code requires two
  words; the Qwen contrast can generate but not score.

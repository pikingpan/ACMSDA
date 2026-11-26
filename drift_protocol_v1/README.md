# Cross-modal representation-drift protocol — research code

Reference implementation of the measurement protocol and experiments reported in

> **Measuring cross-modal representation drift: a validity protocol and the
> measurement–intervention gap**
> Guanqin Pan, Zuqiang Meng, Tianhua Li — *Neurocomputing* (submitted).

This package contains the code that produces every number, figure and table in
the manuscript. It is a curated subset of the project's `code/` directory:
manuscript-editing, bibliography and PDF-publishing utilities are excluded
(see §8) because they do not compute anything the paper reports.

The package is **runnable as shipped**: `results/` is included, so every figure
and every table can be regenerated without re-training a single model.

---

## 1. Directory layout

```
drift_protocol_v1/
├── README.md                  this file
├── requirements.txt           pinned reference environment
├── MANIFEST.csv               path, bytes, sha256 for every file below
├── code/                      77 modules (the research code)
├── results/                   run outputs read by the figure/table step
└── 噪声关联评估/
    └── neurocomputing_drift_paper/
        └── figs/              (empty) output directory for generated figures
```

> **Note on the CJK directory.** `make_paper_figs.py` derives its output
> directory from `os.path.dirname(os.path.dirname(__file__))`. Because the
> original project keeps figures under `噪声关联评估/neurocomputing_drift_paper/figs`,
> that literal path is preserved here. If your filesystem cannot represent
> those characters, edit `FIGDIR` at the top of `code/make_paper_figs.py`;
> nothing else depends on it.

## 2. Environment

```bash
python -m pip install -r requirements.txt
python code/_env_check.py          # reports which packages resolve, and whether
                                   # the HuggingFace mirror is reachable
```

If `huggingface.co` is unreachable, set `HF_ENDPOINT=https://hf-mirror.com`
before any download; `code/_env_check.py` and the data modules honour it.

Hardware used for the published results: one RTX 4060 Laptop GPU (8 GB) and
31.7 GB of system RAM. All *analysis* is CPU-only (manuscript, Appendix A.3);
a GPU is needed only to create new trajectories.

## 3. Quick start — regenerate every figure and table

```bash
python -X utf8 -W ignore code/make_paper_figs.py
```

This reads `results/*.json`, writes 15 vector figures (`figs/*.pdf`) plus
their PNG previews, and rewrites `tables_v08.tex` (the LaTeX table file
included by the manuscript). A subset can be regenerated with `--only`:

```bash
python -X utf8 -W ignore code/make_paper_figs.py --only thr,cca,g6peak
```

Regenerating the figures from this package reproduces the manuscript's PNGs
**byte for byte** (the PDFs differ only in embedded creation timestamps).

## 4. Figure and table map

`make_paper_figs.py` emits fifteen figures. Fourteen are included in the
manuscript; `fig_paired_response` is generated but not currently included.

| Manuscript label | Generator function | Output file |
|---|---|---|
| `fig:threshold` | `fig_threshold` | `fig_threshold.pdf` |
| `fig:h0detect` | `fig_h0_detectability` | `fig_h0_detectability.pdf` |
| `fig:power` | `fig_power_multiplier` | `fig_power_multiplier.pdf` |
| `fig:onset` | `fig_onset_tautology` | `fig_onset_tautology.pdf` |
| `fig:guard` | `fig_guard_lambda` | `fig_guard_lambda.pdf` |
| `fig:powerbound` | `fig_power_bound` | `fig_power_bound.pdf` |
| `fig:cca` | `fig_cca_depth` | `fig_cca_depth.pdf` |
| `fig:depth` | `fig_depth_profiles` | `fig_depth_profiles.pdf` |
| `fig:forms` | `fig_trajectory_forms` | `fig_trajectory_forms.pdf` |
| `fig:instr` | `fig_instrument_independence` | `fig_instrument_independence.pdf` |
| `fig:axes` | `fig_three_axes` | `fig_three_axes.pdf` |
| `fig:dose` | `fig_noise_dose_response` | `fig_noise_dose_response.pdf` |
| `fig:g6peak` | `fig_g6_peak` | `fig_g6_peak.pdf` |
| `fig:g6L` | `fig_g6L` | `fig_g6L.pdf` |
| *(not included)* | `fig_paired_response` | `fig_paired_response.pdf` |
| `fig:synthetic` | — | `exp_e1_e4.png` (pre-existing asset, not generated here) |

Tables are written by `tex_tables()` in the same script into `tables_v08.tex`,
which carries the labels `tab:h0detect`, `tab:power`, `tab:pairedresp`,
`tab:guard`, `tab:lambdapaired`, `tab:depthprof`, `tab:forms`, `tab:instr`,
`tab:corpora`.

## 5. Module map

### 5.1 Measurement core

| Module | Role |
|---|---|
| `driftmetrics.py` | Gauge-invariant cross-modal drift: rank-normalised L1 distance between cross-modal similarity profiles on a frozen anchor set, read through a frozen CCA basis; eRank and control-statistic helpers. Pure numpy/scipy. |
| `layer_alignment.py` | Makes layer-wise cross-modal alignment well-posed: standardisation → optional PCA → regularised linear CCA. |
| `layerwise_drift.py` | Layer-wise drift profiles and drift localisation (prerequisite for the allocation experiment). Mock and CLIP backends. |
| `anchor_data.py` | Construction and loading of the **real** cross-modal anchor sets, with content hashing. |
| `train_data.py` | Training split (COCO Karpathy `restval`) used for the fine-tuning trajectories. |
| `cub_data.py` | CUB-200-2011 anchor and training sets. |
| `flickr_data.py` | Flickr30K test split — the second anchor set for cross-corpus replication. |
| `train_trajectory.py` | Connects the drift metric to real fine-tuning trajectories; the training loop behind the paper's trajectory results. |
| `analyze_trajectory.py` | Trajectory analysis, decoupled from training, so it can be re-run on cached features without a GPU. |

### 5.2 Experiments

| Module | Role |
|---|---|
| `exp_synthetic.py` | Synthetic falsification experiments E1–E4 (naive metrics over-report drift; calibration of the proposed metric). |
| `exp_real_anchor.py` | Drift measurement on the real COCO anchor set. |
| `why_cmnc_insensitive.py` | Quantitative account of why top-1 retrieval flip rate is insensitive to drift (the retrieval-margin / sensitivity-rate law). |
| `test_gauge.py`, `demo_layer_alignment.py` | Numerical checks of the gauge-invariance proposition and of whether regularised CCA makes mid-layer alignment well-posed. |
| `sweep_cca.py` | Diagnoses CCA regularisation on the real anchor features. |
| `shallow_probe.py`, `gate_fix.py` | Diagnosis and correction of the shallow-layer gating problem. |
| `g6_localize.py`, `g6_report.py` | Layer-wise localisation hit rate on a real model, scored against criteria fixed before running. |
| `g6_localize_L.py`, `g6_report_L.py` | The ViT-L/14 depth extension, with its own pre-registered criteria. |
| `flat_bg_report.py` | The matched-background-reference verdict (the peaked tier). |
| `lambda_curve_report.py`, `lambda_paired_test.py`, `layer_ablation_report.py`, `exp_m1.py`, `exp_m1_report.py` | Strength-allocation axis: global λ response curve, seed-paired λ comparison, single-layer ablation, and whether a *local* λ beats the best *global* λ. |
| `pred_guard.py` | Prediction-level consistency guard (the third guard). |
| `concept_space.py`, `concept_drift.py`, `concept_dose_response.py`, `concept_space_report.py` | Concept-level drift from class-name anchors: the ceiling-limited diagnostic and its dose–response. |
| `compare_corpora.py` | Cross-corpus replication of the layer-wise conclusions. |

### 5.3 Run drivers

| Module | Role |
|---|---|
| `_run_tier1_B.py` | Tier 1, experiment B: image-side caption shuffle control. Resumable. |
| `_run_tier1_CA.py` | Tier 1, experiments A + C: noise-rate sweep and extra seeds. Resumable. |
| `_run_tier1_D.py` | Tier 1, experiment D: caption-selection robustness. |
| `_run_tier1_F.py` | Tier 1, experiment F: full fine-tuning trajectories. |
| `_tier1_chain.ps1`, `_watch_AC.ps1` | Windows orchestration for the above (resume, per-run process isolation, progress logging). |
| `_tier2_NC` / `_run_tier2_ext.py`, `_tier2_verdict.py`, `_tier2_precheck.py`, `_tier2_check_anchor*.py` | Tier 2: drift profiles of two noisy-correspondence baselines, their power extension, and the pre-registered verdict. |
| `_tier3_*.py` | Tier 3: IIMM comparison, its null infrastructure, calibration of the table conventions, and the verdict. |
| `_bench_L14.py`, `_bench2_L14.py`, `_bench3_L14.py`, `_gen_L14.py`, `_smoke_fullft.py`, `_test_nc_loss.py`, `_test_gauge_r10.py` | Throughput/cost probes, feature-cache generation and smoke tests. |

### 5.4 Ledgers, power and instruments

| Module | Role |
|---|---|
| `_c1_power_ledger.py` | Per-claim power / minimum-detectable-effect ledger. The pass/fail rule is fixed in the module docstring **before** the run. |
| `_c1_augment6.py` | The n = 6 extension of that ledger. |
| `_g6L_power.py` | Pre-registered power for the ViT-L/14 tier, written before the data landed. |
| `_g6L_instr.py` | Instrument-independence ladder: how much information two instruments actually share. |
| `_g6_h0conv.py` | The two onset conventions on the `clean` tier, and whether the hit is capability or definition. |
| `_g6_bgref.py` | Re-derives the distributed-tier reading using the condition field rather than filenames. |
| `_tier1_depth_table.py`, `_tier1_numbers.py`, `_tier1_D_report.py` | Regenerate individual manuscript tables and number summaries. |

### 5.5 Figures and tooling

| Module | Role |
|---|---|
| `make_paper_figs.py` | Reads `results/` and produces all figures and `tables_v08.tex`. It deliberately **calls** the verdict functions in `g6_report*`, `flat_bg_report`, `_g6_h0conv`, `_g6L_power` and `_g6L_instr` rather than re-implementing them, so plotted numbers and the text reports stay bit-identical. |
| `_env_check.py` | Reports which packages resolve and whether the HF mirror is reachable. |
| `_check_imports.py` | Import and byte-compiles every module in `code/`. |

## 6. Where the twelve-item checklist lives

The manuscript's §"practical protocol" states a twelve-item checklist; the
items that map onto a single module are:

| Checklist item | Module |
|---|---|
| (1) freeze a content-hashed anchor set | `anchor_data.py` |
| (4) fit the readout once at t₀ and freeze it | `layer_alignment.py` |
| (5) report every checkpoint as a full row, including eRank | `driftmetrics.py`, `analyze_trajectory.py` |
| (8) localise by onset under Bonferroni correction, never argmax | `g6_report.py`, `g6_report_L.py` |
| (10a) budget-matched null references | `_g6_bgref.py`, `flat_bg_report.py` |
| (10b) small-sample prediction-interval multiplier | `_g6L_power.py`, `_c1_power_ledger.py` |
| (11) report every guard as a pair with the task metric | `pred_guard.py` |
| (12) match the reference to the drift regime; prefer the paired response profile | `flat_bg_report.py`, `_g6L_instr.py` |

Items (2), (3), (6), (7) and (9) are enforced as assertions and reporting
conventions inside the modules above rather than as separate scripts.

## 7. Reproducing from scratch

`results/` is included, so §3 needs no training. To rebuild `results/` itself
you need the corpora and a GPU; the training recipe is fixed in the
manuscript's Appendix A.3:

* batch 48, AdamW, learning rate 1e-4, 16 epochs, checkpoint every 48 steps;
* noise injection shuffles captions with a seed-fixed RNG;
* anchor sets are identified by the five content hashes listed in Appendix A.3,
  so a rebuilt anchor set can be verified against the manuscript.

Run order for a fresh rebuild: `anchor_data.py` → `train_trajectory.py` →
`analyze_trajectory.py` → the experiment modules → `make_paper_figs.py`.

## 8. What is deliberately not included

Excluded because it edits or audits the *manuscript* rather than computing a
result, and would not run without the LaTeX source:

* prose/style tooling and the rule modules that apply it (`_polish_*`,
  `_lang_probe.py`, `_tense_probe.py`, `_acronym_probe.py`, `_rewrap_tex.py`);
* bibliography and reference resolution (`_bib_*`, `_ref_*`, `_crossref_*`,
  `make_v09_bib.py`, `make_v09_paper.py`);
* build, journal-compliance and publishing scripts (`_build_paper.ps1`,
  `_cas_convert.py`, `_publish_pdf.py`, `_journal_audit.py`);
* the number audits that check the manuscript's text against `results/`
  (`_chk_*.py`, `_drill_*.py`, `_g6L_front.py`, `_p1p2_check.py`,
  `_p3_check.py`, `_p4_check.py`). These are the implementation of the
  "gate-checked checklist", but they parse `main_v09.tex` and therefore have
  nothing to operate on outside the manuscript repository.

Also not included: the corpora themselves, the cached feature tensors and the
figures (all are regenerated or downloaded).

## 9. Integrity

`MANIFEST.csv` lists every file with its byte size and SHA-256, so a copy can be
verified before or after transfer:

```bash
python -c "import csv,hashlib,os; [print('%-70s %s' % (r['path'], 'OK' if hashlib.sha256(open(r['path'],'rb').read()).hexdigest()==r['sha256'] else 'MISMATCH')) for r in csv.DictReader(open('MANIFEST.csv', encoding='utf-8'))]"
```

## 10. Citation, contact and license

* **Citation.** If you use this code, please cite the paper above.
  *(The repository URL is still a placeholder in the manuscript — see the
  `\TODO{repository URL}` note there; this package is what that URL will point
  to.)*
* **Contact.** Guanqin Pan (School of Mathematics, Center for Applied
  Mathematics of Guangxi, Guangxi University) — corresponding author:
  Zuqiang Meng.
* **License.** To be decided by the authors before public release.

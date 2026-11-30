# Conference Guidelines (NeurIPS 2026 format)

This run uses the NeurIPS 2026 style file (`neurips_2026.sty`, bundled next to
`template.tex`). The paper is written in English.

## Submission deadline / literature cutoff

This is a writing test outside the official submission window. Use
**2026-11-30** as the deadline, so `cutoff_date = 2026-11-30`. Papers after
this date must not be cited.

## Page limit

The main text (from the abstract to the end of the Conclusion, including
figures and tables) is limited to **9 pages**. References, the appendix and
the NeurIPS Paper Checklist do not count toward the limit and may follow on
further pages. Reviewers are not obliged to read the appendix.

## Mandatory sections

In this order:

1. Abstract (one paragraph, 4-6 sentences, about 150-250 words)
2. Introduction
3. Related Work
4. Method
5. Experiments
6. Limitations (NeurIPS asks for an explicit limitations discussion)
7. Conclusion
8. References
9. Appendix (optional)
10. NeurIPS Paper Checklist (`checklist.tex`, already included by
    `template.tex`; answer every item with Yes / No / NA and a one-line
    justification instead of the TODO markers)

## Formatting rules

- Use `\documentclass{article}` with `\usepackage{neurips_2026}` exactly as in
  `template.tex`; do not change margins, fonts or spacing.
- Single column, Times font (loaded by the style file), 10 pt.
- Default submission is anonymous: no author names, affiliations,
  acknowledgements or links that reveal identity.
- Citations with natbib (`\citep`, `\citet`, numeric style); bibliography
  style `plainnat`, file `refs.bib`.
- Tables with booktabs (`\toprule`, `\midrule`, `\bottomrule`); no vertical
  rules.
- Figures at 300 DPI or vector; every figure and table referenced in the text;
  captions below figures and above tables.
- All figures and tables of the main results must appear before the
  Conclusion; extra tables go to the appendix.

## Content rules specific to this paper

- Sign convention: every gain is reported so that **+ = better, − = worse**
  (RMSE gain = percent reduction of RMSE).
- Every long-lead (day 5-10) gain must be reported together with the damping
  control (blend of the fine-tuned base with climatology only). Do not present
  the +17 % day-10 gain over the base as physical information: most of it is
  damping; the core's own share is about +2 % at day 10.
- Values recomputed from rounded tables must be called approximate.
- Comparisons with NeuralGCM, ClimODE and WeatherBench 2 models are from
  different test years, grids, target times or initial-state resolutions;
  state this wherever such numbers appear and never claim to beat these
  models.
- Do not describe the tendency core as learning or discovering the equations,
  or as decomposing the data: the primitive-equation operator G(x) is a fixed
  input feature, and the network learns the one-day tendency from data.

## Topic scope

Machine learning for physical sciences; weather and climate forecasting;
physics-informed and hybrid machine learning.

## Review criteria

Soundness, novelty, clarity, significance, reproducibility (data splits,
iterations, hardware, seeds), and honest treatment of limitations and
baselines.

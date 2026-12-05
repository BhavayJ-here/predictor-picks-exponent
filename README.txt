The Predictor Picks the Exponent: Convergence-Time Scaling in Latent-Variable Prediction
https://zenodo.org/records/24864919-- paper preprint
download here----https://github.com/BhavayJ-here/predictor-picks-exponent/raw/refs/heads/main/Predictor%20picks%20the%20exponent.pdf
or, visit Predictor picks the exponent.md / https://raw.githubusercontent.com/BhavayJ-here/predictor-picks-exponent/main/Predictor%20picks%20the%20exponent.md

Code and results for the paper. CPU only.

Run
  pip install -r requirements.txt
  python reproduce.py                      section 3 numbers from results/, no training, seconds
  jupyter notebook "FINAL OUTPUT PLATO.ipynb"
  The notebook reuses results/ when present; delete results/ and results_ext/ to retrain.

Files
  FINAL OUTPUT PLATO.ipynb   execution that produced results/ and the analysis tables
  results/                   12 worlds, 209 runs (179 primary + 30 linear)
  results_ext/e1_lam/        linear arm, whitening weight x 150k budget
  results_ext/e2_chain/      cluster-chain worlds, family C
  results_ext/e2_grid/       CHECK_EVERY 100 vs 25, identity arm
  results_ext/e3_k/          K = 2, 4, 6 sweep, not used in the paper
  results_ext/e4_seed/       second training seed, worlds A1 and A5
  preregistration.json       P1-P4, exported from the notebook's PREREG dictionary (2026-11-08)
  speed_eigengap.png         Figure 1
  reproduce.py               179 runs, slopes, CIs, contrasts, depth ratio, A0 budget check

reproduce.py scope
  Section 3 numbers only. The linear, seed, chain and grid tables in sections 4 and 6 come from
  the notebook's extension cells (outputs saved) and results_ext/.

Result files
  Each run stores two curve points: start and endpoint. Files rebuilt from run logs say so in
  their note field; the logs are not included.

Preregistration
  preregistration.json is an export of the notebook's PREREG dictionary, dated 2026-11-08.
  Its file time is the export time, not the date the criteria were written.

A0
  A1-A5 and B0-B5 are the 11 confirmatory worlds; A0 replicates a world seen before P1-P4 were
  written.
  A0's one-block records were saved with gap keys one horizon low: each budget equals
  budget_for(g+4), and its g16 and g20 records are the same run. Relabelled to 8-20 with the
  duplicate dropped, leaving 179 primary runs out of 180 slots. reproduce.py checks the budgets.

Saved notebook outputs
  The notebook's saved outputs show 180 primary runs, mlp_res -2.00 and the older figure.
  Rerunning the analysis cells on results/ gives 179, -2.025 and speed_eigengap.png as shipped.

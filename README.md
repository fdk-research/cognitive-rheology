# Two timescales of emotional inertia — analysis code

Code, validation runs and nulls for the preprint *Two timescales of emotional inertia* (OSF project https://osf.io/bhnmz/).

## What is here

- `src/taulib.py` — the estimators: exact maximum likelihood for an Ornstein–Uhlenbeck process plus white error on irregular timestamps (`tau_ml`), the lag-1 comparator (`tau_ac1`), the variogram (`tau_vario`; the validated pinned-sill version is `tau_vario2` in `src/vario2.py`), and the simulator used by every null (`simulate_ou`).
- `src/kossa*.py`, `src/twoscale_k*.py`, `src/push.py` — the single-case analyses (Kossakowski & Wichers): block × item τ, the process share ω, decimation, the two-timescale likelihood with its matched nulls and the phase-detrended refit.
- `src/fischer3.py`, `src/fischer_omega.py`, `src/third2.py`, `src/post_audit.py`, `src/floor_win.py` — the forty-person analyses (Fisher): variance decomposition with permutation nulls, convergence between estimators, ω, and the post-audit windowed recomputation.
- `src/twoscale_f.py`, `src/twoscale_f_null.py`, `src/bailon.py`, `src/jang_slow.py`, `src/jang_detr.py`, `src/nepal.py`, `src/defect7.py` — replications and the like-for-like (detrended) nulls.
- `src/estimator_vs_design.py`, `src/powermap.py` — the estimator comparison and the design map.
- `src/duo_conv.py`, `src/exp_vs_log.py`, `src/decay_shape.py` — the memory contrast (Duolingo).
- `audits/` — the second audit's check scripts; both audit reports are reproduced in `supplementary/`.
- `figures/tau_individuel.html` — the three-panel figure (self-contained HTML).

## Data

All data are third-party and open; nothing is redistributed here.

| dataset | how to obtain |
|---|---|
| Fisher et al. 2017 | https://osf.io/zefbc/ |
| Kossakowski et al. 2017 | *Journal of Open Psychology Data* supplement (ESMdata.csv) |
| Geschwind, Bailon (CoVidAffect), Nepal | `pip install openesm`; `openesm.get_dataset("0010")`, `("0018")`, `("0040")` |
| Jang et al. 2024 | https://doi.org/10.1038/s41597-024-04147-6 (Emotion Diary.xlsx) |
| Duolingo learning traces | Settles & Meeder 2016 (`learning_traces.13m.csv`) |

Scripts expect the files under a `DATASETS/` directory; edit the paths at the top of each script.

## Reproducing

```
pip install numpy scipy pandas openpyxl openesm
python src/estimator_vs_design.py     # why the estimator matters
python src/fischer3.py                # person share of tau + permutation null
python src/third2.py                  # convergence ML vs variogram (validates the variogram first)
python src/kossa.py && python src/kossa_omega.py && python src/twoscale_k.py && python src/twoscale_k2.py
python src/push.py                    # decimation
python src/twoscale_f.py && python src/twoscale_f_null.py
python src/bailon.py && python src/jang_slow.py && python src/jang_detr.py && python src/defect7.py
python src/post_audit.py && python src/floor_win.py
```

Every script prints its nulls before its results. Several take minutes (exact likelihood on 1,476-point series); `powermap.py` takes hours.

## Discipline

No estimator was applied to real data before recovering known parameters on that dataset's own time grid; two estimators failed and were discarded. Every claim is paired with a null that could have contradicted it. Two independent adversarial code audits were run (11 and 9 defects; the reported numbers are the corrected ones). The full defect list, with effects and corrections, is in `supplementary/DEMONSTRATION_fr.md`.

## Citation

Dambakizi, F. (2026). *Two timescales of emotional inertia.* Preprint, OSF: https://osf.io/bhnmz/. Code: https://github.com/fdk-research/emotional-inertia.

## License

Code: MIT. Text and figures: CC-BY 4.0.

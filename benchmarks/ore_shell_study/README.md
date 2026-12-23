# Ore-shell study: Bootu Creek and Kilamongo South

Data, settings, scripts and results behind the paper *How much do modelling choices change an ore shell? A drill-hole test
on the Bootu Creek manganese deposit, Australia* (R.W. Ndonde). The shells are test models and not Mineral Resources.

## Data and licence

`data/bootu_collar.csv`, `bootu_survey.csv` and `bootu_assay.csv` hold 341 drill holes at the Shekuma (West seam) and Gogo
(East seam) deposits. They are an extract of:

> Northern Territory geochemical and drilling datasets. Northern Territory Geological Survey, Digital Information Package
> 001, August 2026. https://geoscience.nt.gov.au/web/handle/1/94622 (accessed 5 December 2026)

© Northern Territory of Australia (Northern Territory Geological Survey) 2026, licensed under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). **These data keep
that licence**; the BSD licence of DeepRBF covers the scripts only. Changes made: holes selected by area; manganese converted
from ppm to per cent; one orientation per hole (the first survey station); seam names and 1 m composites added. The Survey has
not endorsed this work and gives no warranty for the data.

`make_composites.py` rebuilds `data/bootu_composites_1m.csv` from the three tables. The paper uses the 290 holes north of the
line in `seam_lib.py`. `settings/` holds those holes in the form the workflow reads, and the settings of the base shells.
The Kilamongo South holes are in `examples/kilamongo`.

## Scripts

`python run_all.py` repeats every run, draws the figures and compares the numbers with the paper. It needs DeepRBF 4.2.0,
scikit-image and matplotlib, and GSTools, GemPy and LoopStructural for their rows of Table 10. An interrupted run continues
where it stopped. Your output goes to `run/`; `results/` holds the numbers used in the paper and is not changed.

| Paper | Script | Stored result |
|---|---|---|
| Table 1, composites | `make_composites.py` | `data/bootu_composites_1m.csv` |
| Section 3.6, threshold from the training holes | `nested_threshold.py` | `nested_threshold.jsonl` |
| Tables 4 and 5, Fig. 1 shells | `thin_intercepts.py` | `base_west_report.json`, `base_east_report.json` |
| Section 4.1, missed holes by nugget and method | `choices.py`, then `thin_intercepts.py` | `thin_intercepts_10m_grid.csv` |
| Tables 6 and 7, Figs. 2a and 3 | `choices.py West`, `choices.py East`; the flat plane is in `fewer_holes.py` | `choices_*.jsonl` |
| Tables 8 and 9, Fig. 2b | `fewer_holes.py West`, `fewer_holes.py East` | `fewer_holes_*.jsonl` |
| Sections 3.3 and 4.3, nugget test | `nugget_test.py` | `nugget_test.csv` |
| Table 10 and Fig. 4 | `other_interpolators.py`; `other_programs.py SEAM SEED METHODS` | `other_interpolators.jsonl`, `other_programs.jsonl` |
| Figs. 1 to 4 | `figures.py` | drawn from the files above |
| Table 11 | `synthetic_lenses.py 33.4,50 0.7,1.2 5` | `synthetic_lenses.txt` |
| Table 12 | `kilamongo.py` | `kilamongo.jsonl` |
| Section 3.8, `kt3d` check | `../kt3d_check/` | `../kt3d_check/kt3d_check.csv` |
| Not in this paper but in the software paper: block grades in the shells and a leave-one-hole-out check | `grade_inside_shell.py` | `grade_inside_shell.json` |
| Tables 13 and 14 | `../bench_repeats.py --settings settings` | `../results/repeats_4.2.0*` |

`other_programs.py` needs GSTools, GemPy and LoopStructural for their rows. Table 10 used `FRAME=world` and `FRAME=curved`,
`LOOP_N=20000`, and `GP_ONE=1` for GemPy with one series (environment variables). A full run of all scripts takes several
hours on a small computer.

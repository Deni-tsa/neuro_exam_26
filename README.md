# 2026_ACN_group1

Scripts and notebooks for the Group 1 report in Advanced Cognitive Neuroscience 2026.

| Path | Contents |
| --- | --- |
| `src/01`–`06_*.py` | Per-participant pipeline: anatomy, forward model, filtering, ICA, epochs, source time courses |
| `src/params.py` | Analysis parameters, per-participant settings and file paths |
| `src/utils/` | Helper functions |
| `src/logs/` | Markers from an earlier pipeline run |
| `nbs/subject_analysis.ipynb` | Decoding for one participant |
| `nbs/group_analysis.ipynb` | Group statistics on the decoding results |
| `nbs/` (other notebooks) | Exploratory and course notebooks |
| `behav_analysis/` | Note that the behavioural analysis was done in RStudio |

## How to run

1. Set up the environment and Jupyter kernel:

   ```bash
   bash setup_env.sh
   bash env_to_jupyter.sh
   source env/bin/activate
   ```

2. Run the scripts in order from `src/`, once per participant (`0188`–`0195`):

   ```bash
   cd src
   python 03_filter.py --subject 0188
   ```

3. Run `subject_analysis.ipynb` for each participant, then `group_analysis.ipynb`.

The data is not in this repo. The code expects the course's UCloud setup: data in `/work`, and the repo inside a user folder named like `Name#1234`.

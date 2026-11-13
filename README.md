# Neuro Exam E26

Scripts and notebooks for the Group 1 report in Advanced Cognitive Neuroscience 2026.

| Path | Contents |
| --- | --- |
| `src/01`–`06_*.py` | Per-participant preprocessing: anatomy, forward model, filtering, ICA, epochs, LCMV source time courses |
| `src/07_mva.py` | Per-participant decoding of successive PAS levels (contrast regressed out, L1 logistic regression) |
| `src/08_produce_group_df.py` | Combines the per-participant decoding results into `group_MVA.csv` |
| `src/params.py` | Analysis parameters, per-participant settings and file paths |
| `src/utils/` | Helper functions (`MVA_utils.py` holds the decoding helpers) |
| `nbs/Group_level.Rmd` | Group statistics on `group_MVA.csv` (R) |
| `nbs/*.ipynb` | Exploratory notebooks (photodiode, epoch metadata, filtering/ICA, source reconstruction, contrast regression) |
| `behav_analysis/` | Behavioural analysis (R Markdown, run in RStudio) |

## How to run

1. Set up the environment and Jupyter kernel:

   ```bash
   bash setup_env.sh
   bash env_to_jupyter.sh
   source env/bin/activate
   ```

2. From `src/`, run scripts `01`–`07` in order for each participant (`0188`–`0195`):

   ```bash
   cd src
   python 01_anatomy.py --subject 0188
   ```

3. Combine the results and run the group analysis:

   ```bash
   python 08_produce_group_df.py
   ```

   Then copy `group_MVA.csv` (saved in the MEG derivatives folder) next to `nbs/Group_level.Rmd` and knit it in RStudio.

The data is not in this repo. The code expects the course's UCloud setup: data in `/work`, and the repo inside a user folder named like `Name#1234`.

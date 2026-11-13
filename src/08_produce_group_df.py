import pandas as pd
from pathlib import Path
from params import fnames, DATES

if __name__ == "__main__":

    """
    This code combines the subject-level DF produced into a master data frame for ease of group analysis
    """

    dfs = []
    # Looping over dictionary keys to get subject names
    for sub in DATES.keys():
        csv_path = Path(fnames.df_to_group(subject=sub))
        if csv_path.exists():
            df_sub = pd.read_csv(csv_path, dtype={"subject": str})
            dfs.append(df_sub)
        else:
            print(f"WARNING: Missing CSV for subject {sub} at {csv_path}")

    # Stacking all subject data vertically into one long-format DataFrame
    df_master = pd.concat(dfs, ignore_index=True)

    # Save master CSV in the top-level MEG derivatives folder
    out_path = Path(fnames.meg_derivatives) / "group_MVA.csv"
    df_master.to_csv(out_path, index=False)
    print(f"Saved master group table ({len(df_master)} rows across {df_master['subject'].nunique()} subjects) to:\n{out_path}")
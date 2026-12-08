import mne
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV

from os.path import join
from params import fnames, param_grid 
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.MVA_utils import MIN_NUM, C1, RegressOutContrast, Kfold



if __name__ == "__main__":
    parser = setup_argparser(description=" Multivariate Analysis - Subject Level ", subject=True)
    args = parser.parse_args()
    subject = args.subject

    """
    This script performs multivariate analysis at the subject level using the reconstructed
    source time courses. The signal is restricted to the lobes and time windows of interests.
    Comparisons are performed on succesive PAS levels and the sample inequality is addressed through:
    1) Minimum number of samples per PAS level (40, guaranteeing at least 32 training trials per class
    in each fold),
    2) Repeated Stratified Undersampling.
    (N_REPEATS balanced draws of n_per_class trials per condition), 
    ensuring 50:50 class balance during fold-wise OLS contrast regression, Z-score standardization,
    and L1 logistic regression.

    The component attributable to contrast is regressed out of the data.

    This is done to preserve the most data while ensuring analytic rigour.
    """

    # ------------------------------------------------------------------
    # Defining paths
    # ------------------------------------------------------------------

    # Path to load subject's STCs, not averaged
    stcs_path = fnames.stcs(subject=subject)

    # Path to save dataframe
    df_path = fnames.df_to_group(subject= subject) #Add to params 
    
    # ------------------------------------------------------------------
    # Loading STCS with pickle
    # ------------------------------------------------------------------
    # Loading the saved dictionary containign STCs with associated metadata
    # ROIs and behavioural
    with open(stcs_path, "rb") as f:
        stcs = pickle.load(f)

    roi_data = stcs["roi_data"]
    times = np.round(stcs["times"], 3)  # Rounding to ms so both windows have exactly same amount of samples
    meta = stcs["metadata"].reset_index(drop=True)

    
    # ------------------------------------------------------------------
    # Open a report 
    # ------------------------------------------------------------------
    report_path = fnames.classifier_report(subject=subject) 
    report = setup_report(report_path, title=f"Within Participant analysis for subject | {subject}") 

    # ------------------------------------------------------------------
    # Defining conditions of interest for classification, time windows and 
    # selecting only correct trials. 
    # ------------------------------------------------------------------  
    # Defining the two equal-length time windows to study the two neaural signals of interest
    time_windows = {
        "VAN": (times >= 0.132) & (times <= 0.320), # Early window: 132–320 ms
        "P3a": (times >= 0.324) & (times <= 0.512)  # Late window:  324–512 ms
    }

    pas_comparisons = {
        "NE_vs_WG": (1, 2),
        "WG_vs_ACE": (2, 3),
        "ACE_vs_CE": (3, 4)
    }

    lobes_to_test = ["Occipital", "Frontal"]

    # To preserve data I repeatedly subsample the majority class
    N_REPEATS = 10 # 10 Sumbsamplings, can be shifted to 5 if too long

    # ------------------------------------------------------------------
    # Multivariate Analysis
    # ------------------------------------------------------------------

    results = []

    # Looping over comparisons in the previous dictionary
    for comp_name, (pas_low, pas_high) in pas_comparisons.items():

        # Checking trial counts for each condition before running classification
        n_low = ((meta["correct"] == 1) & (meta["subjective_response"] == pas_low)).sum()
        n_high = ((meta["correct"] == 1) & (meta["subjective_response"] == pas_high)).sum()

        if n_low < MIN_NUM or n_high < MIN_NUM:
            print(
                f"Skipping {comp_name}: insufficient correct trials "
                f"(PAS {pas_low}: {n_low}, PAS {pas_high}: {n_high}; threshold = {MIN_NUM})"
            )
            continue

        n_per_class = min(n_low, n_high)

        # Boolean mask: correct trials belonging to either pas_low or pas_high
        trial_mask = (
            (meta["correct"] == 1) & 
            (meta["subjective_response"].isin([pas_low, pas_high]))
        ).to_numpy()

        # Binary target vector (0 for lower PAS, 1 for higher PAS) and contrast vector
        y_pair = (meta.loc[trial_mask, "subjective_response"].to_numpy() == pas_high).astype(int)
        # the float.32 is to prevent memory issues
        contrast_pair = meta.loc[trial_mask, "target_contrast"].to_numpy(dtype=np.float32)

        # ------------------------------------------------------------------
        # Repeated Stratified Undersampling Split Generator
        # ------------------------------------------------------------------
        # Finding trial indices for the lower (0) and higher (1) PAS levels
        idx_0 = np.where(y_pair == 0)[0]
        idx_1 = np.where(y_pair == 1)[0]

        # Number of random balanced draws (10 repeats x 5 folds = 50 total splits).
        # If classes already have identical trial counts, 1 repeat is sufficient.
        n_reps = 1 if (n_low == n_high) else N_REPEATS
        rng = np.random.default_rng(99)
        undersampled_cv_splits = []

        for rep in range(n_reps):
            # Randomly subsampling both classes to n_per_class (strict 50:50 balance)
            sub_0 = rng.choice(idx_0, size=n_per_class, replace=False)
            sub_1 = rng.choice(idx_1, size=n_per_class, replace=False)
            sub_idx = np.concatenate([sub_0, sub_1])

            # Stratifying the balanced subset into 5 folds (80% train, 20% test)
            skf_rep = StratifiedKFold(
                n_splits=Kfold.n_splits, shuffle=True, random_state=99 + rep 
                # + rep gives each partition its own random seed so that it is not
                # partitioned again in the precise same folds in each iteration.
            )
            for tr_local, te_local in skf_rep.split(sub_idx, y_pair[sub_idx]):
                # Mapping local subsample indices back to row indices of X_with_contrast
                undersampled_cv_splits.append((sub_idx[tr_local], sub_idx[te_local]))

        # Slicing all Lobes and flatten them to (n_features * n_times) for classifier
        # which strictly requires 2D vactors
        for lobe_name in lobes_to_test:
            for win_name, time_mask in time_windows.items():
                # Slicing correct pair trials (axis 0); and time window (axis 2)
                # Shape: (n_pair_trials, n_sources_in_lobe, time points in time mask)
                X_window = roi_data[lobe_name][trial_mask][:, :, time_mask]

                # Flattening spatial and temporal features into 2D: (n_pair_trials, n_features)
                X_features = X_window.reshape(len(X_window), -1)
                n_features = X_features.shape[1]

                # Stacking the contrast vector as the final column
                # Shape: (n_pair_trials, n_features + 1(contrast))
                X_with_contrast = np.column_stack([X_features, contrast_pair])

                # ---------------------------------------------------------------
                ## ANALYSIS PIPELINE
                # Building a Pipeline dynamically so that there is no info leakage
                # ---------------------------------------------------------------

                Analysis_Pipeline = Pipeline([
                    # First step is source time courses cleaning, to isolate and remove
                    # variation in NAI attributable to the contrast alone.
                    ("regress_out_contrast", RegressOutContrast(n_features=None)),
                    # We work on Z-scored data to avoid the classifier learning, rather 
                    # than the differences associated with the different PAS levels, the
                    # ones due to difference in amplitude across lobes and epochs 
                    ("scaler", StandardScaler()),
                    # CLassification step 
                    ("clf", LogisticRegression(
                        l1_ratio= 1, # Lasso penalty, given diffent number of vertices
                                      # across lobes, setting correlated signal
                                      # to 0 helps preventing the lobe's size being 
                                      # a salient difference (correlated signal)
                        solver = "liblinear", # This solver optimises 1 feature weight at a time, so
                                              # with Lasso penalty quickly sets to 0 close vertices
                                              # speeding up convergence
                        C = C1, #Set to 1 as standard
                        tol=1e-3,
                        max_iter = 1000,
                        random_state = 99
                    ))
                ])

                # ---------------------------------------------------------------
                # Wrapping Analysis_Pipeline into GridSearchCV (Nested CV)
                # ---------------------------------------------------------------
                inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=99)

                nested_estimator = GridSearchCV(
                    estimator=Analysis_Pipeline,
                    param_grid=param_grid,   # Imported from params.py
                    cv=inner_cv,
                    scoring="roc_auc",
                    n_jobs=1                 # Must be 1 so it doesn't clash with n_jobs=-1 below
                )

                # ---------------------------------------------------------------
                # Evaluation with 5-Fold Stratified Cross-Validation and computation
                # Of ROC AUC 
                # ---------------------------------------------------------------
                # ROC-AUC is completely invariant to class imbalance—unlike raw accuracy, 
                # random guessing always yields an expected ROC-AUC of exactly 0.50 regardless of 
                # whether the trial ratio is 50:50 or not. 
                # Balanced Accuracy = 0.5 * [ TP / (TP + FN) + TN / (TN + FP) ]
                # ROC is Receiver operating characteristic 
                # Evaluates the true positive rate as continuous dependently on the threshold used for
                # classification
                # AUC is Area under the curve, integrates between 0 and 1 the TruePositive rate as 
                # function of False Poritive rate
                cv_scores = cross_validate(
                    nested_estimator,
                    X_with_contrast,
                    y_pair,
                    cv=undersampled_cv_splits,
                    scoring=["balanced_accuracy", "roc_auc"],
                    return_estimator=True,
                    n_jobs=-1
                )

                best_cs = [est.best_params_["clf__C"] for est in cv_scores["estimator"]]
                modal_c = pd.Series(best_cs).mode().iloc[0]

                mean_acc = cv_scores["test_balanced_accuracy"].mean()
                mean_auc = cv_scores["test_roc_auc"].mean()

                print(
                    f"{subject} | {comp_name:<10} | {lobe_name:<9} | {win_name:<3} | "
                    f"n/class={n_per_class:<3} | Acc={mean_acc:.3f} | AUC={mean_auc:.3f}")

                results.append({
                    "subject": subject,
                    "pas_comparison": comp_name,
                    "lobe": lobe_name,
                    "time_window": win_name,
                    "trials_per_class": n_per_class,
                    "accuracy": mean_acc,
                    "roc_auc": mean_auc,
                    "modal_C": modal_c
                })

    # Saving as Data Frame for ease
    df_results = pd.DataFrame(results)


    # ------------------------------------------------------------------
    # Plotting each comparison's accuracy & the number of comparisons/trials considered
    # ------------------------------------------------------------------
    plt.ioff()
    fig1, ax1 = plt.subplots(figsize=(7, 4.5), dpi=120)

    comp_labels = list(pas_comparisons.keys())
    # Computing mean accuracy and trial counts per comparison
    comp_summary = (
        df_results.groupby("pas_comparison", sort=False)
        .agg(
            mean_acc=("accuracy", "mean"),
            mean_auc=("roc_auc", "mean"),
            n_per_class=("trials_per_class", "first"),
            n_models=("accuracy", "count")
        )
        .reset_index()
    )

    x_pos = np.arange(len(comp_summary))
    bars = ax1.bar(
        x_pos - 0.18, comp_summary["mean_acc"], width=0.35,
        color="#3b528b", edgecolor="black", label="Balanced Accuracy"
    )
    bars_auc = ax1.bar(
        x_pos + 0.18, comp_summary["mean_auc"], width=0.35,
        color="#5ec962", edgecolor="black", label="ROC-AUC"
    )

    ax1.axhline(0.50, color="black", linestyle="--", linewidth=1.2, label="Chance (0.50)")

    # Annotating bar tops and displaying trial counts on x-tick labels
    xtick_labels = []
    for i, row in comp_summary.iterrows():
        xtick_labels.append(
            f"{row['pas_comparison'].replace('_', ' ')}\n"
            f"(n={row['n_per_class']}/class, {row['n_per_class']*2} tot)"
        )
        ax1.text(
            i - 0.18, row["mean_acc"] + 0.012, f"{row['mean_acc']:.2f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )
        ax1.text(
            i + 0.18, row["mean_auc"] + 0.012, f"{row['mean_auc']:.2f}",
            ha="center", va="bottom", fontsize=9
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(xtick_labels, fontsize=10)
    ax1.set_ylim(0.35, 0.90)
    ax1.set_ylabel("Classification Score", fontweight="bold")
    ax1.set_title(
        f"Subject {subject}: Mean Decoding per PAS Comparison\n"
        f"({len(comp_summary)} PAS comparisons × {len(lobes_to_test)} Lobes × "
        f"{len(time_windows)} Windows = {len(df_results)} models)",
        fontweight="bold", fontsize=11
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    report.add_figure(
        fig1,
        title=f"Summary Accuracy by PAS Comparison | {subject}",
        caption="Mean decoding accuracy and ROC-AUC collapsed across lobes and time windows, showing equalized trial counts per comparison.",
        tags=("mvpa", "summary"),
        replace=True
    )
    plt.close(fig1)

    # ------------------------------------------------------------------
    # Plotting comparison's accuracy across the two time windows for each lobe
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(3, 1, figsize=(7, 9), sharex=True, sharey=True, dpi=120)
    bar_width = 0.32
    lobe_x = np.arange(len(lobes_to_test))

    for ax, comp_name in zip(axes2, pas_comparisons.keys()):
        sub_df = df_results[df_results["pas_comparison"] == comp_name]
        if sub_df.empty:
            ax.text(0.5, 0.5, f"Skipped (< {MIN_NUM} trials/group)", ha="center", va="center", fontsize=11)
            ax.set_title(f"{comp_name.replace('_', ' ')}: N/A", fontweight="bold", fontsize=11)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            continue
    
        n_cls = sub_df["trials_per_class"].iloc[0]

        van_scores = [
            sub_df[(sub_df["lobe"] == l) & (sub_df["time_window"] == "VAN")]["accuracy"].values[0]
            for l in lobes_to_test
        ]
        p3a_scores = [
            sub_df[(sub_df["lobe"] == l) & (sub_df["time_window"] == "P3a")]["accuracy"].values[0]
            for l in lobes_to_test
        ]

        rects_van = ax.bar(
            lobe_x - bar_width / 2, van_scores, width=bar_width,
            color="#404040", edgecolor="black", label="VAN range (132–320 ms)"
        )
        rects_p3a = ax.bar(
            lobe_x + bar_width / 2, p3a_scores, width=bar_width,
            color="#bfbfbf", edgecolor="black", label="P3a range (324–512 ms)"
        )

        # Annotating exact values on bars
        for rect in rects_van:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
        for rect in rects_p3a:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=9)

        ax.axhline(0.50, color="black", linestyle=":", linewidth=1.2)
        ax.set_ylim(0.35, 0.85)
        ax.set_ylabel("Proportion classified", fontweight="bold")
        ax.set_title(
            f"{comp_name.replace('_', ' ')} (n = {n_cls} trials/class)",
            fontweight="bold", fontsize=11
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes2[0].legend(loc="upper right", frameon=True, edgecolor="black")
    axes2[-1].set_xticks(lobe_x)
    axes2[-1].set_xticklabels(lobes_to_test, fontweight="bold", fontsize=11)
    axes2[-1].set_xlabel("Sources used for classification", fontweight="bold", fontsize=11)
    plt.tight_layout()

    report.add_figure(
        fig2,
        title=f"Lobe x Time Window Decoding | {subject}",
        caption="Classification accuracy per PAS comparison across Occipital and Frontal lobes for the VAN and P3a windows.",
        tags=("mvpa", "lobe-comparison"),
        replace=True
    )
    plt.close(fig2)


    
    # Adding Results to report for each subject
    report.add_html(df_results.to_html(index=False), title=f"Decoding Results | {subject}", replace=True)
    save_report(report, report_path)

    # Saving CSV for group analysis
    csv_path = Path(df_path).with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(csv_path, index=False)
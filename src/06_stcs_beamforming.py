import mne
from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import math
import numpy as np

from os.path import join
from params import SRC_SPACING, VOL_SPACING, L_FREQ, H_FREQ, FILT_METHOD, SUBJECT_TO, fnames, SRC_INFO, lobe_definitions
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


if __name__ == "__main__":
    parser = setup_argparser(description="Compute source time courses from epochs (through LCMV Beamforming)", subject=True)
    args = parser.parse_args()
    subject = args.subject

    """
    This script recontructs source time courses (inverse modeling). The method used
    to estimate sources is an adaptive vector filter (beamformer)

    """

    # ------------------------------------------------------------------
    # Defining paths
    # ------------------------------------------------------------------

    # Path for the sources, we will use surface ones for replication purposes
    src_path = fnames.src_surface(subject=subject, surf_spacing=SRC_SPACING)

    # Path for the spatial transform
    trans_path = fnames.head_mri_trans(subject=subject)

    # Path for the forward model
    fwd_path = fnames.forward_model(subject=subject,src_info=SRC_INFO, subject_to=SUBJECT_TO)

    # Path for the morphed stcs
    #morph_path = fnames.morph(subject= subject, src_info= SRC_INFO,subject_to=SUBJECT_TO)
    
    # Path for STCs unmorphed
    stcs_path = fnames.stcs(subject=subject)

    # Path for the epochs
    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    
    # ------------------------------------------------------------------
    # Loading epochs, and choosing all target-epochs
    # ------------------------------------------------------------------
    epochs = mne.read_epochs(epochs_path)

    epochs = epochs[epochs.metadata["epoch_type"]=="target"]

    # ------------------------------------------------------------------
    # Open a report
    # ------------------------------------------------------------------
    report_path = fnames.beamforming_report(subject=subject)
    report = setup_report(report_path, title=f"Source Reconstruction (beamforming) Report | {subject} ") 

    # ------------------------------------------------------------------
    # Computing covariance between sensors for whitening and adding to report
    # ------------------------------------------------------------------  
    """
    A noise covariance matrix (Sigma) is calculated from baseline to stimulus'
    onset. On the diagonal of this matrix there is the variance on each sensor attributable 
    to noise, on the off-diagonal elements there is the "noise" shared by individual couples
    of sensors. 

    """
    noise_cov = mne.compute_covariance(epochs, tmin=None, tmax=0)

    # Plot
    noise_cov_plot = noise_cov.plot(epochs.info)

    # Adding covariance plot to report
    report.add_figure(noise_cov_plot, title=f"Noise covariance for subject | {subject}", tags=('covariance', 'noise'), replace=True)


    # ------------------------------------------------------------------
    # Computing data covariance R for weight estimation and adding it to report.
    # This step is needed to calculate the filter's weights. Should this matrix
    # rank be too low (much shared signal among sensors) it would not be invertible, 
    # and thus beamforming would not be possible since weights are defined as
    # a function of R^(-1)
    # ------------------------------------------------------------------  

    data_cov = mne.compute_covariance(
    epochs, 
    tmin=0,
    tmax=None)
    # Plot covariance matrix to ensure its invertibility 
    data_cov_plot = data_cov.plot(epochs.info)

    # Adding to report
    report.add_figure(data_cov_plot, title=f"Data covariance for subject | {subject}", tags=('covariance', 'signal'),replace=True)

    # ------------------------------------------------------------------
    # Creating a forward model. 
    # ------------------------------------------------------------------ 

    # Coregistration. This code reads in the solution already computed through
    # aligning the fiducial points 
    # This ensure head space and MEG sensors space are aligned, so that the effect 
    # of the sources estimated above is correctly estimated (no errors due to distance)
    # Now trans contains the transformation to align sensor and head space
    trans = mne.read_trans(trans_path)

    # to the same purpose I need information about the position of the channels
    info = epochs.info

    if not fwd_path.exists():
        # Reading in already made surface model
        surface_src = mne.source_space.read_source_spaces(src_path)

        # Making the Boundary element model
        bem_model = mne.bem.make_bem_model(subject=subject, subjects_dir=fnames.subjects_dir,
                            conductivity=[0.3]) # One layer model to save computation

        # Boundary element model solution 
        bem_solution = mne.bem.make_bem_solution(bem_model)
    

        # Computing Leadfield matrix
        # This code computes Leadfield matrix. L maps how 1nA current at a certain source
        # in the brain (r*) would project to all 306 MEG sensors, taking tissue connectivity
        # and distance from sensors into account. 
        # fwd_surf contains L and associated metadata
        fwd = mne.make_forward_solution(
            info, trans=trans,          # - info passes metadata associated with epochs
                                       # - trans passes rotation & translation matrices to align
                                       # participant's head space with MRI coordinates 
                                       # Ensures sensors are placed correctly over participant's brain
            src=surface_src, bem=bem_solution, # bem_sol is volume conductor model
                                # contains geometry and electrical conductivity
                                # values for brain, skull and scalp. It allows
                                # to calculate propagation of magnetic fields. 

            mindist=1.0, n_jobs=4,  # mindist = numerical safeguard, excludes all sources too close to
                            # skull boundary (less than 1 mm away), which might cause singularities 
                            # eg: divisions by near 0.
                            )

        # Saving forward solution
        #fwd_path.parent.mkdir(parents=True, exist_ok=True)
        #fwd.save(fwd_path, overwrite=True)
    else:
        fwd = mne.read_forward_solution(fwd_path)


    # ------------------------------------------------------------------
    # Beamformer
    # ------------------------------------------------------------------   

    # Building the spatial filter by estimating its weights.
    # LCMV: linearly constrained minimum variance beamformer attempts to estimate activity 
    # for a given source while suppressing cross-talk from other regions. 
    # The LCMV operates on time series.
    # spatial_filter contains a set of 3 constraints on the various sources.

    spatial_filter = mne.beamformer.make_lcmv(
        info, 
        fwd, 
        data_cov, 
        reg=0.05,     # 5% Tikhonov regularization prevents bilateral V1-V4 cancellation in this paradigm
        noise_cov=noise_cov, # noise covariance 
        pick_ori = "max-power", # Choosing to use optimal orientation per vertex (this preserves ERF sign)
        weight_norm= "unit-noise-gain-invariant",# normalization applied to the vectors
        rank = "info" 
    )


    # ------------------------------------------------------------------
    # Getting source time courses through beamforming
    # ------------------------------------------------------------------ 

    # Estimating sources independently for each point source (r) and time point (t)
    stcs = mne.beamformer.apply_lcmv_epochs(epochs,
                                     spatial_filter)

    # ------------------------------------------------------------------
    # Defining Bilateral Desikan-Killiany (aparc) Macro-Lobes for analysis
    # ------------------------------------------------------------------

    # Extracting labels
    labels = mne.read_labels_from_annot(
        subject, 
        subjects_dir=fnames.subjects_dir, 
        parc='aparc',  # parcellation used
        hemi='both'  # Both hemispheres 
    )

    
    # Initialising vector to hold the combined lobes
    combined_lobes = {}

    # This code produces a unified list of bilateral labels (explain better) (how are they related to the brain?)
    # Looping over all the macro-regions defined (lobe-name) and their parcels
    # (region_set)
    for lobe_name, region_set in lobe_definitions.items():
        # Exact match on region name (stripping '-lh' / '-rh') to enforce precise 
        # world match so to associate parcels across the two hemispheres
        matched = [lbl for lbl in labels if lbl.name[:-3] in region_set]
        if matched:
            combined_lobes[lobe_name] = sum(matched[1:], matched[0])
    
    # ------------------------------------------------------------------
    # Diagnostic Plot for Report (Evoked absolute amplitude per lobe and PAS)
    # ------------------------------------------------------------------
    plt.ioff()

    # Calculating a global evoked STC to get the vertices count
    stc_global_evoked = mne.beamformer.apply_lcmv(epochs.average(), spatial_filter)

    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(16, 4), dpi=100)
    lobe_vertex_counts = {}
    
    # Defining colors for the 4 PAS levels
    pas_colors = {1: 'black', 2: 'blue', 3: 'orange', 4: 'red'}

    for ax, (lobe_name, lobe_label) in zip(axes, combined_lobes.items()):
        # Safely get the number of vertices by extracting from the global STC
        stc_lobe_global = stc_global_evoked.in_label(lobe_label)
        n_verts = stc_lobe_global.data.shape[0]
        lobe_vertex_counts[lobe_name] = n_verts
        
        # Looping through each PAS level available in the subject's metadata
        for pas_level in sorted(epochs.metadata['subjective_response'].unique()):
            if math.isnan(pas_level):
                continue
                
            # Averaging only the trials for this specific PAS level
            pas_epochs = epochs[epochs.metadata['subjective_response'] == pas_level]
            stc_pas_evoked = mne.beamformer.apply_lcmv(pas_epochs.average(), spatial_filter)
            
            # Extracting and plot the mean absolute amplitude for this PAS level
            stc_lobe = stc_pas_evoked.in_label(lobe_label)
            ax.plot(
                stc_lobe.times, 
                np.abs(stc_lobe.data).mean(axis=0), 
                lw=1.5, 
                color=pas_colors.get(pas_level, 'gray'), 
                label=f"PAS {int(pas_level)}"
            )

        ax.set_title(f"{lobe_name} ({n_verts} vtx)", fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
    axes[0].set_ylabel('Mean |NAI|')
    
    # Creating a single legend only on the final subplot
    handles, labels_leg = axes[-1].get_legend_handles_labels()
    axes[-1].legend(handles, labels_leg, loc='upper right', frameon=False)
    
    plt.tight_layout()
    
    # Adding the figure to the report 
    report.add_figure(
        fig, 
        title=f"Lobe-Level Time Courses by PAS | {subject}", 
        caption="Bilateral lobes evoked time courses split by PAS.",
        tags=('beamforming', 'time-courses', 'rois'),
        replace=True
    )
    
    # Adding the Text using add_html() to keep formatting
    total_verts = stc_global_evoked.data.shape[0]
    html_description = f"""
    <div style="font-size: 14px; line-height: 1.5;">
        <p>Bilateral lobes were defined using the Desikan-Killiany ('aparc') parcellation, following Andersen et al. (2015).</p>
        <p><b>Extracted Source Counts (Total = {total_verts}):</b></p>
        <ul>
            <li><b>Occipital:</b> {lobe_vertex_counts.get('Occipital', 0)} sources</li>
            <li><b>Frontal:</b> {lobe_vertex_counts.get('Frontal', 0)} sources</li>
            <li><b>Parietal:</b> {lobe_vertex_counts.get('Parietal', 0)} sources</li>
            <li><b>Temporal:</b> {lobe_vertex_counts.get('Temporal', 0)} sources</li>
        </ul>
    </div>
    """
    
    report.add_html(
        html_description,
        title=f"Details: Lobe-Level Sources | {subject}",
        tags=('beamforming', 'rois'),
        replace=True
    )
    
    plt.close(fig)

    # ------------------------------------------------------------------
    # Extracting the 5 ROI (4 Lobes + whole brain ["All"]) in Native Space 
    # and saving without morphing 
    # This because Andersen et al. (2005) proved number of vertices to be irrelevant
    # on decoding accuracy of CV, since regularized logistic regression weights informative 
    # patterns and suppresses redundant features. This is because signal across close vertices
    # is highly correlated and the L1 Lasso penalty will suppress redundant features
    # ------------------------------------------------------------------ 

    roi_data = {}
    # As above, for all lobes and parcellation, make an array
    for lobe_name, lobe_label in combined_lobes.items():
        # populating 
        roi_data[lobe_name] = np.array(
            [stc.in_label(lobe_label).data for stc in stcs], dtype=np.float32
        )

    # Adding the whole-brain model 
    roi_data['All'] = np.array([stc.data for stc in stcs], dtype=np.float32)

    # SavING ROI arrays + time vector + trial metadata 
    with open(stcs_path, "wb") as f:
        pickle.dump({
            "roi_data": roi_data,       # Dictionary of 5 arrays: (n_trials, n_sources, n_times)
            "times": epochs.times,      # Time vector 
            "metadata": epochs.metadata # DataFrame with PAS ratings, contrast, correctness
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------ 
    save_report(report, report_path)

    """
    # ------------------------------------------------------------------
    # Morphing to fsaverage so we can analyse at group level
    # ------------------------------------------------------------------ 
    morph = mne.read_source_morph(morph_path)
    stcs_morphed = []
    
    # Processing one by one and delete the original from memory to prevent crashes
    while stcs:
        stc = stcs.pop(0) 
        stcs_morphed.append(morph.apply(stc))

    # ------------------------------------------------------------------
    # Save morphed source time courses
    # ------------------------------------------------------------------ 
    stcs_path = fnames.stcs_morphed(subject=subject, subject_to=SUBJECT_TO)

    with open(stcs_path, "wb") as f:
        pickle.dump(stcs_morphed, f)
    """
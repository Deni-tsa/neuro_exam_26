"""
01_anatomy.py
=============
Anatomy step: builds the head model and source spaces from each participant's
FreeSurfer MRI reconstruction. Uses NO MEG data.

These outputs are needed later for the FORWARD model (how a current at each
source location shows up at each MEG sensor), which is in turn needed for the
INVERSE model (dSPM; estimating source activity from the measured fields).
 
NOTE FOR OUR PROJECT:
The outputs of this script are already precomputed by the course in /work/fwd/
(read-only). All write commands are therefore commented out, so running the
script only recomputes things in memory and saves the HTML report. We read the
precomputed files in later scripts instead.
"""

import mne
from pathlib import Path


from params import SRC_SPACING, VOL_SPACING, SUBJECT_TO, fnames
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report



if __name__ == "__main__":
    parser = setup_argparser(description="Set up BEM and source spaces for a given subject", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Create anatomy report
    # ------------------------------------------------------------------
    report_path = fnames.anatomy_report(subject=subject)
    report = setup_report(report_path, title=f"Anatomy Report | {subject}")
    
    # ------------------------------------------------------------------
    # Setup boundary element model (BEM)
    # ------------------------------------------------------------------
    # The BEM describes the head as nested surfaces (inner skull, outer skull,
    # scalp), each enclosing a compartment with a given electrical
    # conductivity. It is needed to compute how currents in the brain spread
    # through the head and produce magnetic fields at the sensors.
    bem_file = fnames.bem_model(subject=subject)
    bem_sol_file = fnames.bem_sol(subject=subject)
    
     # Try the default 3-layer model first (brain/skull/scalp, conductivities
    # 0.3, 0.006, 0.3 S/m). The surfaces are read from
    # <subjects_dir>/<subject>/bem/ (inner_skull.surf, outer_skull.surf,
    # outer_skin.surf). If the surfaces intersect, MNE raises a RuntimeError
    # and we fall back to a 1-layer model (inner skull only).
    # The 1-layer model is standard and sufficient for MEG, because magnetic
    # fields are hardly affected by the poorly conducting skull.
    try:
        model = mne.make_bem_model(subject, subjects_dir=fnames.subjects_dir)
    except(RuntimeError):
        model = mne.make_bem_model(subject, subjects_dir=fnames.subjects_dir, conductivity=(0.3,))

    # Writing is disabled because we do not have write access to /work/fwd.
    # (This mkdir line is still active, but it does not fail: the folder
    # already exists, and exist_ok=True means nothing is created.)
    bem_file.parent.mkdir(parents=True, exist_ok=True)
 
    #mne.write_bem_surfaces(bem_file, model, overwrite=True)

    # The BEM "solution" precomputes the matrices that make later forward
    # calculations fast. This is what the forward model actually uses.
    bem_sol = mne.make_bem_solution(model, verbose=None)
    #mne.write_bem_solution(bem_sol_file, bem_sol, overwrite=True, verbose=None)

    report.add_bem(subject=subject, title="BEM surfaces", subjects_dir=fnames.subjects_dir, replace=True)

    # ------------------------------------------------------------------
    # Set up source space
    # ------------------------------------------------------------------
    # A source space is the set of candidate locations (dipoles) where the
    # inverse solution will estimate brain activity.

    # Surface source space: dipoles on the cortical (white-matter) surface.
    # oct6 subsamples the FreeSurfer surface (~135,000 vertices per hemisphere)
    # to 4098 sources per hemisphere = 8196 in total, as in the original paper.
    # THIS is the source space we use for the lobe-wise decoding.
    src_surf_path = fnames.src_surface(subject=subject, surf_spacing=SRC_SPACING)
    src_surf = mne.setup_source_space(subject, spacing=SRC_SPACING, subjects_dir=fnames.subjects_dir)
    #mne.write_source_spaces(src_surf_path, src_surf, overwrite=True)

    # Volume source space: a 3D grid of dipoles (10 mm spacing) filling the
    # brain, including deep/subcortical structures. The BEM solution defines
    # the inner skull boundary that the grid must stay inside.
    # NOT needed for our analysis (Desikan-Killiany lobes are cortical).
    src_vol_path = fnames.src_volume(subject=subject, vol_spacing=VOL_SPACING)
    src_vol = mne.setup_volume_source_space(subject, subjects_dir=fnames.subjects_dir, pos=VOL_SPACING, bem=bem_sol)
    #mne.write_source_spaces(src_vol_path, src_vol, overwrite=True)

    # Combined source space: surface + volume in one object.
    # NOT needed for our analysis.
    src_combined_path = fnames.src_combined(subject=subject, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)
    src_combined = src_surf + src_vol
    #mne.write_source_spaces(src_combined_path, src_combined, overwrite=True)
    

    # ------------------------------------------------------------------
    # Compute morphs to fsaverage and save
    # ------------------------------------------------------------------
    # A "morph" maps sources on this subject's brain onto the template brain
    # (fsaverage), so source estimates can be averaged across participants.
    # NOT needed for within-participant decoding (lobe labels can come from
    # each subject's own Desikan-Killiany parcellation); only useful for a
    # group-average source figure.
    
    if not subject == SUBJECT_TO:
    
        # Template (fsaverage) source spaces: the targets of the morph
        paths_subject_to = [
            fnames.src_surface(subject=SUBJECT_TO, surf_spacing=SRC_SPACING), 
            fnames.src_volume(subject=SUBJECT_TO, vol_spacing=VOL_SPACING), 
            fnames.src_combined(subject=SUBJECT_TO, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)
        ]

        # This subject's source spaces: the sources of the morph
        paths_subject_from = [
            src_surf_path,
            src_vol_path,
            src_combined_path
        ]

        # Compute one morph per source-space type (surface, volume, combined)
        for src_to_path, src_from_path in zip(paths_subject_to, paths_subject_from):
            src_to = mne.read_source_spaces(src_to_path)
            src_from = mne.read_source_spaces(src_from_path)
            
            morph = mne.compute_source_morph(
                src_from,
                subject_from=subject,
                subject_to=SUBJECT_TO,
                src_to=src_to,
                subjects_dir=fnames.subjects_dir,
                verbose=False,
            )

            # Build a descriptive file name for the morph from the source-space
            # file name, e.g. "surface-spacing-oct6"
            src_info = src_from_path.name.replace("-src.fif", "")
            src_info = src_info.replace(f"{subject}_", "")

            morph_path = fnames.morph(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)
            #morph.save(morph_path, overwrite=True)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)

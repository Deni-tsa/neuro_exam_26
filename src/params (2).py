from pathlib import Path
from utils.fnames import FileNames


# ------------------------------------------------------------------
# PREPROCESSING PARAMETERS
# ------------------------------------------------------------------

## list of bad channels for each subject
BAD_CHANNELS = {
    "0188": ["MEG0541","MEG0922"],
    "0189": ["MEG2132","MEG2142"],
    "0190": ["MEG0922"],
    "0191": [],
    "0192": [],
    "0193": ["MEG1933"],
    "0194": [],
    "0195": ["MEG0722"],
}

DATES = {
    "0188": "20260908_000000",
    "0189": "20260908_000000",
    "0190": "20260909_000000",
    "0191": "20260909_000000",
    "0192": "20260909_000000",
    "0193": "20260910_000000",
    "0194": "20260910_000000",
    "0195": "20260910_000000",

}

# Previously 0.02
# 0.002 s (2 samples at 1000 Hz) removes 1-sample parallel-port bit-skew glitches 
# while retaining all real trigger pulses.
EVENTS_MIN_DURATION = 0.002

# Triggers dictionary
EVENT_ID = {
    'stimulus/0': 1,
    'stimulus/1': 3,
    'mask': 4,
    'response/stimulus/0': 6,
    'response/stimulus/1': 8,
    'response/PAS/1': 10,
    'response/PAS/2': 12,
    'response/PAS/3': 14,
    'response/PAS/4': 16, 
    'response/auto': 32,
    'response/PAS/auto': 64,
}

## Filtering
L_FREQ = 0.1
H_FREQ = 40
ICA_L_FREQ = 1
FILT_METHOD = "fir"

## Epoching
EPOCHS_TMIN = -0.2
EPOCHS_TMAX = 0.6
BASELINE = (None, 0) # from tmin to time of stimulation
DOWNSAMPLE_RATE = 250
PHOTO_DELAY = 36 #found through photodiode analysis

# ICA
N_ICA_COMPONENTS = 0.90 #explain 90% of variance
ICA_METHOD = "fastica"
RANDOM_STATE = 42
ICA_DECIM= 10 # Take one every 10 epochs


# After visual checks some components are misattributed to blinks due to the
# correlational nature of ICA. We do not want to exclude those and erase 
# signal
# Dictionary mapping subject IDs to components that should be kept
to_keep = {
    "0188": [15],
    "0189": [20],
    "0190": [7],
    "0192": [6],
    "0193": [4],
    "0195": [9, 29]
}


# ------------------------------------------------------------------
# SOURCE MODELLING
# ------------------------------------------------------------------
SRC_SPACING = "oct6"
VOL_SPACING = 10
SRC_INFO = "Beamforming"
SUBJECT_TO = "fsaverage"

# Dictionary defining bilateral lobes through their parcellation  
lobe_definitions = {
    'Occipital': {
        'cuneus', 'lateraloccipital', 'lingual', 'pericalcarine'
    },
    'Frontal': {
        'caudalmiddlefrontal', 'frontalpole', 'lateralorbitofrontal',
        'medialorbitofrontal', 'paracentral', 'parsopercularis',
        'parsorbitalis', 'parstriangularis', 'precentral',
        'rostralmiddlefrontal', 'superiorfrontal'
    },
    'Parietal': {
        'inferiorparietal', 'postcentral', 'precuneus',
        'superiorparietal', 'supramarginal'
    },
    'Temporal': {
        'bankssts', 'entorhinal', 'fusiform', 'inferiortemporal',
        'middletemporal', 'parahippocampal', 'superiortemporal',
        'temporalpole', 'transversetemporal'
    }
}

# ------------------------------------------------------------------
# CLassification & Grid search
# ------------------------------------------------------------------
ncv = 5

param_grid = {
    "clf__C": [0.01, 0.1, 1.0, 10.0]
}

# ------------------------------------------------------------------
# EVOKED
# ------------------------------------------------------------------
#EVOKED_CONDS = 
# Dictionary that drops any epoch where the peak-to-peak amplitude exceeds these values
EVOKED_REJECT = {
    "grad": 4000e-13,  # 4000e-13 T/m (Tesla per meter) for planar gradiometers
    "mag": 4e-12       # 4e-12 T (Tesla) for magnetometers. A spike of more than 4 picoteslas
                       # within a trial is determined to be noise, or an artefaxct, 
                       # not signal. The epoch is dropped
}


# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
# determining the user to find a nice place to save derivatives 
p = Path(__file__)

uCloud_user = next(
    part for part in p.parts
    if "#" in part and part.split("#")[1].isdigit()
)


fnames = FileNames()
fnames.add('root', '/work')
fnames.add('raw', '{root}/raw')


fnames.add('subjects_dir', '{root}/freesurfer')
fnames.add('ucloud_memberfiles', '{root}'+f'/{uCloud_user}')
fnames.add('derivatives', '{ucloud_memberfiles}/derivatives')
fnames.add('meg_derivatives', '{derivatives}/MEG')
fnames.add('fwd', '{root}/fwd')


fnames.add('sub_meg_derivatives', '{meg_derivatives}/{subject}')
fnames.add('sub_raw', '{raw}/{subject}/{date}/workshop_2026_raw.fif')

# subject level derivatives
# module to call files and name them
fnames.add('sub_filtered', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_meg.fif')
fnames.add('sub_filtered_ica', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA_meg.fif')
fnames.add('sub_ica', '{sub_meg_derivatives}/{subject}_ica.fif')
fnames.add('sub_filtered_ica_epochs', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA-epo.fif')

# Behavioural data
fnames.add('sub_behav', '{root}/behav/{subject}_experiment_data.csv')
fnames.add('experiment_data', '{root}/behav/{subject}_experiment_data.csv')

# reports
fnames.add('reports', '{derivatives}/reports')
fnames.add('anatomy_report', '{reports}/{subject}/{subject}_anatomy_report.h5')
fnames.add('preproc_report', '{reports}/{subject}/{subject}_preproc_report.h5')
fnames.add('beamforming_report', '{reports}/{subject}/{subject}_beamforming_report.h5')
fnames.add('classifier_report', '{reports}/{subject}/{subject}_MVA_report.h5')

# bem
fnames.add('bem_model', '{sub_meg_derivatives}/{subject}_bem.fif')
fnames.add('bem_sol', '{sub_meg_derivatives}/{subject}_bem_solution.fif')

# Coregistration transform
fnames.add('head_mri_trans','{root}/freesurfer/trans/{subject}_head_mri-trans.fif')

# source spaces
fnames.add('src_surface', '{fwd}/{subject}/{subject}_surface-spacing-{surf_spacing}-src.fif')
fnames.add('src_volume', '{fwd}/{subject}/{subject}_volume-spacing-{vol_spacing}mm-src.fif')
fnames.add('src_combined', '{fwd}/{subject}/{subject}_combined-surface-spacing-{surf_spacing}-volume-spacing-{vol_spacing}mm-src.fif')

# Forward model 
fnames.add('forward_model', '{fwd}/{subject}/{subject}_{src_info}-fwd.fif')

# Morph
fnames.add('morph', '{fwd}/{subject}/{subject}_surface-spacing-oct6_to_fsaverage-morph.h5')

# STCs morphed 
fnames.add('stcs_morphed', '{meg_derivatives}/{subject}/{subject}_LCMV_to_{subject_to}-morph.pkl')
# STCTS unmorphed
fnames.add('stcs', '{meg_derivatives}/{subject}/{subject}_STCs_native.pkl')

# DFs for Group Analysis path
fnames.add('df_to_group', '{meg_derivatives}/{subject}/{subject}_ROC-AUC_Accuracy.csv')

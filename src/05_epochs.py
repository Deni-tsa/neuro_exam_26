
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from params import fnames, L_FREQ, H_FREQ, FILT_METHOD, EVENT_ID, EVENTS_MIN_DURATION, EPOCHS_TMAX, EPOCHS_TMIN, BASELINE, DOWNSAMPLE_RATE, PHOTO_DELAY
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.photodiode import adjust_timing_of_events_photodiode, rising_edges, falling_edges

def update_event_id(events, event_id):

    # creating a new list events in the specific run
    run_events = np.unique(events[:, 2])

    event_id_run = {key: value for key, value in event_id.items() if value in run_events}

    
    return event_id_run 

if __name__ == "__main__":
    parser = setup_argparser(description="Epoch the data", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Open preprocessing report
    # ------------------------------------------------------------------
    report_path = fnames.preproc_report(subject=subject)
    report = setup_report(report_path, title=f"Preprocessing Report | {subject} ")

    # ------------------------------------------------------------------
    # Load the ICA preprocessed data
    # ------------------------------------------------------------------
    # TODO: Use fnames to define the filepath
    preprocessed_path = fnames.sub_filtered_ica(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    # TODO: Load the data
    preprocessed_data = mne.io.read_raw_fif(preprocessed_path, preload = True)


    # ------------------------------------------------------------------
    # Now you've had some practise working this way! 
    # Try to create headings yourself and add relevant code!
    # What steps need to be done? 

    # Which things can we visualise on the way to make sure everything looks good? 
    # hint hint hints: 
    #   https://mne.tools/stable/generated/mne.Report.html#mne.Report.add_events
    #   https://mne.tools/stable/generated/mne.Report.html#mne.Report.add_epochs
    # maybe also take a look at the photodiode notebook?
    # ------------------------------------------------------------------
    # 1. Finding events in the raw data & defining first sample and sampling frequency
    # ------------------------------------------------------------------
    events = mne.find_events(preprocessed_data, stim_channel="STI101", min_duration=EVENTS_MIN_DURATION)
    SFREQ = preprocessed_data.info["sfreq"]
    FIRST_SAMP = preprocessed_data.first_samp

    # -------------------------------------------------------------------
    # 2. Applying event dictionary to data through function that updates it to include only the events in each run
    # -------------------------------------------------------------------
    event_ids = update_event_id (events, EVENT_ID)

    # Adding events and associated figure to report 
    
    report.add_events(
        events=events,
        title=f"Events found for subject | {subject}",
        event_id=event_ids,
        sfreq=SFREQ,
        first_samp=FIRST_SAMP,
        tags=('events',),
        replace=True
    )

    # Plot events and add them to the report
    events_fig = mne.viz.plot_events(events=events, sfreq=SFREQ, first_samp=FIRST_SAMP, event_id=event_ids, show=False)
    report.add_figure(events_fig, title=f"Event triggers for subject | {subject}", replace=True)

    # -------------------------------------------------------------------
    # 3. Correction of Gabor patches triggers through photodiode data TODO 
    # -------------------------------------------------------------------

    # finding the trigger values for the events with photodiode (the Gabor patches)
    # and selecting them
    stim_trigs = [1, 3]
    # Dictionary comprehension loop to keep in only the events associated with triggers
    stim_event_id = {k: v for k, v in event_ids.items() if v in stim_trigs} 
    # Events before correction
    events_stim_before = events[np.isin(events[:, 2], stim_trigs)].copy()


    # Adding exception for the subject whose photodiode fell off
    if subject == "0188":
        # Plotting initial delay for this subject
        # Centering the 1-second plot window 0.2s before the first stimulus trigger
        first_stim_sec = (events_stim_before[0, 0] - FIRST_SAMP) / SFREQ - 0.2
        photo_fig_before = preprocessed_data.plot(picks="MISC002", events=events_stim_before, event_id=stim_event_id, start =first_stim_sec,duration=1.0,show=False)
        report.add_figure(photo_fig_before, title=f"Trigger delay for subject| {subject} before correction", replace=True)

        # Ensuring correction only affects Gabor patches by defining
        # a mask and applying it to the events
        stim_mask = np.isin(events[:, 2], stim_trigs)

        # Manually correcting gabor amsk events' inception
        events[stim_mask, 0] += PHOTO_DELAY

        # Plotting events after correction
        events_stim_after = events[stim_mask].copy()
        photo_fig_after = preprocessed_data.plot(picks="MISC002", events=events_stim_after, event_id=stim_event_id, start=first_stim_sec, duration=1.0, show=False)
        report.add_figure(photo_fig_after, title=f"After correction| {subject}", replace=True)
    
    # For all other subjects using the utilities function to generate plots
    else:
        # Adjusting timing using photodiode data for all other subjects
        events = adjust_timing_of_events_photodiode(
            raw=preprocessed_data,
            events=events,
            event_id=event_ids,
            photodiode_ch_name="MISC002",
            report=report,
            stim_trigs=stim_trigs
        )

    # -------------------------------------------------------------------
    # 3.5. Extra: check length of Gabor Patches presentation 
    # -------------------------------------------------------------------

    # Excluding subject with incomplete photodiode information
    if subject != "0188":
        photodiode_data = preprocessed_data.get_data(picks="MISC002").squeeze()
        
        # Detecting beginning and end of presentation through photodiode data
        beginnings = rising_edges(photodiode_data, SFREQ)
        endings = falling_edges(photodiode_data, SFREQ)

        # Ensuring their lengths match
        n_stim = min(len(beginnings), len(endings))

        # Claculating duration of Gabor patch presentation in milliseconds
        durations = []

        # Looping over each beginning of presentation
        for start_samp in beginnings:
            # Finding all endings that occur after the specific beginning
            valid_ends = endings[endings > start_samp]
            
            if len(valid_ends) > 0:
                end_samp = valid_ends[0] # Grab the very next ending
                dur_ms = ((end_samp - start_samp) / SFREQ) * 1000
                
                # Sanity check: only keep plausible durations (e.g., under 500 ms and over 15)
                # This prevents  outliers if a falling edge is missed by the algorithm and avoids
                # the flickering mentioned in the photodiode utilities
                if  15< dur_ms < 500:
                    durations.append(dur_ms)

        # Generating and saving a histogram showing the mean duration of stimulus presentation
        fig_dur, ax_dur = plt.subplots(figsize=(6, 4), dpi=300)
        ax_dur.hist(durations, bins=5, color='teal', edgecolor='black')
        ax_dur.set_xlabel("Stimulus Duration (ms)")
        ax_dur.set_ylabel("Count")
        ax_dur.set_title(f"Photodiode Stimulus Durations | Subject {subject}")
        
        # Despine for clean aesthetics
        ax_dur.spines['top'].set_visible(False)
        ax_dur.spines['right'].set_visible(False)
        
        # Add to MNE report and close figure
        report.add_figure(fig_dur, title=f"Stimulus Durations calculated through photodiode for | {subject}", replace=True)
        plt.close(fig_dur)

    # -------------------------------------------------------------------
    # 4. create epochs 
    # -------------------------------------------------------------------
    epochs = mne.Epochs(
        preprocessed_data, 
        events = events,
        event_id = event_ids, 
        tmin = EPOCHS_TMIN, 
        tmax = EPOCHS_TMAX,  
        baseline = BASELINE, 
        reject = None,
        preload = True
    )

    # -------------------------------------------------------------------
    # 5. resample epochs to 250 Hz
    # -------------------------------------------------------------------

    epochs.resample(DOWNSAMPLE_RATE)

    # -------------------------------------------------------------------
    # 6. Add behavioural metadata to epochs 
    # -------------------------------------------------------------------

    # Loading behavioural metadata
    behav_path = fnames.experiment_data(subject=subject)
    behav_data = pd.read_csv(behav_path)

    # Dropping the empty 'Unnamed: 12' column caused by trailing commas 
    behav_data = behav_data.drop(columns=["Unnamed: 12"], errors="ignore")

    # Correction to create a single matrix despite the 4 PAS

    # Repeat each behavioral row 4 times
    behav_data_expanded = behav_data.loc[
    behav_data.index.repeat(4)
    ].reset_index(drop=True)

    # Add epoch type, repeating the sequence for every trial
    behav_data_expanded["epoch_type"] = [
    epoch_type
    for _ in range(len(behav_data))
    for epoch_type in ["target", "mask", "response", "PAS_rating"]
    ]

    # Creating a column called "correct" to isolate trials where the objective
    # response was correct
    # Evaluate correctness: 1 if target matches response, 0 otherwise
    behav_data_expanded["correct"] = (behav_data_expanded["target_type"] == behav_data_expanded["objective_response"]).astype(int)

    # Adding metadata to epochs
    epochs.metadata = behav_data_expanded

    # -------------------------------------------------------------------
    # 7. Add epochs to report
    # -------------------------------------------------------------------
    report.add_epochs(epochs, title=f"Epochs overview for subject| {subject} ", replace=True)

   
    # ------------------------------------------------------------------
    # Save epochs. Remember to include relevant parameters in file name
    # ------------------------------------------------------------------

    epochs_path = fnames.sub_filtered_ica_epochs(
        subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD
    )
    epochs_path.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(epochs_path, overwrite=True)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)
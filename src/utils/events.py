import numpy as np


def update_event_id(event_id: dict, events: np.ndarray) -> dict:
    """
    Return a new event_id dictionary containing only the events that
    actually occurred in a given run.

    MNE's `mne.Epochs` raises an error if `event_id` references a
    description whose event code is not present in `events`. Since
    different runs/participants may not contain the full set of possible
    events, this function trims `event_id` down to only what was
    actually presented.

    Parameters
    ----------
    event_id : dict
        Mapping from event description (str) to event code (int),
        containing ALL possible events that could occur across runs.
    events : np.ndarray, shape (n_events, 3)
        The events array for a specific run, as returned by
        `mne.find_events` or `mne.events_from_annotations`. The event
        codes are expected in the third column (events[:, 2]).

    Returns
    -------
    dict
        A new dictionary containing only the description -> code pairs
        from `event_id` whose code is present in `events`.

    Examples
    --------
    >>> event_id = {"cat": 1, "dog": 2, "bird": 3, "fish": 4, "mouse": 5}
    >>> events = np.array([[0, 0, 1], [10, 0, 2], [20, 0, 2], [30, 0, 4]])
    >>> update_event_id(event_id, events)
    {'cat': 1, 'dog': 2, 'fish': 4}
    """
    present_codes = set(np.unique(events[:, 2]))

    return {
        description: code
        for description, code in event_id.items()
        if code in present_codes
    }
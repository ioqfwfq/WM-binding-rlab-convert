from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import scipy.io


def _load_events_mat(events_file: Path) -> np.ndarray:
    """
    Load eventsRaw.mat and return the events array.

    The array has shape (N, 3):
      col 0 — Neuralynx timestamp in microseconds
      col 1 — TTL code
      col 2 — 1 = rising edge, 0 = falling edge
    """
    mat = scipy.io.loadmat(str(events_file), simplify_cells=True)
    return mat["events"]


def _load_behavior_csv(behavior_file: Path) -> pd.DataFrame:
    """
    Load the behavioral CSV file produced by the task script.

    Expected columns (288 trials):
      trial, rt, acc, key, t_pre_stim, t_delay1, t_delay2,
      first_cat, second_cat, first_num, second_num,
      first_pic, second_pic, probe_cat, probe_pic,
      probe_validity, probe_num, correct_answer, rt_sliding_mean
    """
    return pd.read_csv(str(behavior_file))


# Canonical datMat column order (make_stimarray.m c.col.*): v1 = first 18,
# v2 appends the 6 catch columns (19-24).
_DATMAT_COLS_V1 = [
    "trial", "rt", "acc", "key", "t_pre_stim", "t_delay1", "t_delay2",
    "first_cat", "second_cat", "first_num", "second_num",
    "first_pic", "second_pic", "probe_cat", "probe_pic",
    "probe_validity", "probe_num", "correct_answer",
]
_DATMAT_COLS_CATCH = [
    "is_catch", "catch_pic", "catch_correct", "catch_key", "catch_rt", "catch_acc",
]


def _numerosity_from_pic(pic_id) -> float:
    """Numerosity (1 or 5) from a picture ID's last two digits: 10-19 -> 1, 20-29 -> 5.

    first_num/second_num are NOT stored in datMat (assignments are commented out in
    make_stimarray.m), so they must be derived from the pic IDs. This reproduces the
    values the CSV pipeline wrote (verified: 0/288 mismatches).
    """
    try:
        last_two = int(str(int(float(pic_id)))[-2:])
    except (TypeError, ValueError):
        return float("nan")
    if 10 <= last_two <= 19:
        return 1.0
    if 20 <= last_two <= 29:
        return 5.0
    return float("nan")


def _load_behavior_mat(behavior_file: Path) -> pd.DataFrame:
    """
    Load behavior directly from the task's datMat.mat (preferred input over the CSV).

    datMat is a (trials x ncols) numeric matrix: ncols == 18 (v1) or 24 (v2, which
    appends the catch columns). Returns the same columns the CSV path yields, deriving
    the fields datMat does not store:
      - first_num / second_num : datMat cols 10/11 are all-NaN by design -> derived
        from first_pic/second_pic via the last-two-digit numerosity scheme.
      - rt_sliding_mean : no datMat column -> 10-trial rolling mean of rt.
    (v2 catch columns 19-24 are loaded but not yet written to the NWB.)
    """
    mat = scipy.io.loadmat(str(behavior_file), simplify_cells=True)
    datmat = np.asarray(mat["datMat"], dtype=float)
    ncols = datmat.shape[1]
    names = list(_DATMAT_COLS_V1) + (_DATMAT_COLS_CATCH if ncols >= 24 else [])
    names = names[:ncols]
    df = pd.DataFrame(datmat[:, : len(names)], columns=names)

    # Derive numerosity from picture IDs (datMat first_num/second_num are NaN by design)
    df["first_num"] = df["first_pic"].apply(_numerosity_from_pic)
    df["second_num"] = df["second_pic"].apply(_numerosity_from_pic)

    # rt_sliding_mean is not stored in datMat -> compute (10-trial rolling mean of rt)
    df["rt_sliding_mean"] = pd.to_numeric(df["rt"], errors="coerce").rolling(window=10).mean()

    return df


def _load_behavior(behavior_file: Path) -> pd.DataFrame:
    """Behavior loader: datMat.mat is primary, the *_behfile.csv is the fallback.

    Dispatches by file extension -- point ``behavior_file`` at the datMat.mat to use
    the (preferred) .mat path, or at a *_behfile.csv for the legacy CSV path.
    """
    behavior_file = Path(behavior_file)
    if behavior_file.suffix.lower() == ".mat":
        return _load_behavior_mat(behavior_file)
    return _load_behavior_csv(behavior_file)


def _extract_trial_timestamps(events: np.ndarray) -> pd.DataFrame:
    """
    Extract per-trial event timestamps from the raw events array.

    TTL codes per trial (rising edge only):
      10 → fixation cross onset  (= trial start)
       1 → encoding image 1 ON
       2 → encoding image 1 OFF
       3 → encoding image 2 ON
       4 → encoding image 2 OFF  (= maintenance onset)
       5 → probe ON
       6 → response

    Returns a DataFrame with one row per trial and columns:
      timestamps_FixationCross, timestamps_Encoding1, timestamps_Encoding1_end,
      timestamps_Encoding2, timestamps_Encoding2_end,
      timestamps_Maintenance, timestamps_Probe, timestamps_Response
    All timestamps are in seconds.
    """
    # Keep only rising edges, drop TTL 0 and experiment-level codes (89, 90, 91)
    rising = events[(events[:, 2] == 1) & (events[:, 1] >= 1) & (events[:, 1] <= 10)]

    timestamps_us = rising[:, 0]
    codes = rising[:, 1].astype(int)

    # Convert microseconds to seconds (relative to Unix epoch, matching pynwb convention)
    from datetime import datetime, timedelta
    from dateutil.tz import tzutc

    def us_to_sec(us):
        return (datetime.fromtimestamp(0, tzutc()) + timedelta(microseconds=us)).timestamp()

    timestamps_sec = np.array([us_to_sec(us) for us in timestamps_us])

    # Each trial has 7 events in order: 10, 1, 2, 3, 4, 5, 6
    # Parse trial-by-trial starting from each TTL 10, skipping spurious extra codes.
    trial_order = [10, 1, 2, 3, 4, 5, 6]

    trial_times = []
    catch_onset = []     # v2: TTL 7 (catchOnset); NaN on non-catch trials
    catch_response = []  # v2: TTL 8 (catchResponse)
    i = 0
    while i < len(codes):
        if codes[i] != 10:
            i += 1
            continue
        # Try to collect the next 7 events matching trial_order
        collected = []
        j = i
        for expected_code in trial_order:
            while j < len(codes) and codes[j] != expected_code:
                print(f"  Warning: skipping spurious TTL {codes[j]} at index {j} (expected {expected_code})")
                j += 1
            if j >= len(codes):
                break
            collected.append(timestamps_sec[j])
            j += 1
        if len(collected) == 7:
            trial_times.append(collected)
            # v2 catch (optional): the response (6) may be followed by TTL 7 (catchOnset)
            # and then 8 (catchResponse), before the next fixation (10).
            c_on, c_resp = np.nan, np.nan
            if j < len(codes) and codes[j] == 7:
                c_on = timestamps_sec[j]
                j += 1
                if j < len(codes) and codes[j] == 8:
                    c_resp = timestamps_sec[j]
                    j += 1
            catch_onset.append(c_on)
            catch_response.append(c_resp)
        i = j

    times_matrix = np.array(trial_times)

    return pd.DataFrame({
        "timestamps_FixationCross":  times_matrix[:, 0],
        "timestamps_Encoding1":      times_matrix[:, 1],
        "timestamps_Encoding1_end":  times_matrix[:, 2],
        "timestamps_Encoding2":      times_matrix[:, 3],
        "timestamps_Encoding2_end":  times_matrix[:, 4],
        "timestamps_Maintenance":    times_matrix[:, 4],  # same as Encoding2_end
        "timestamps_Probe":          times_matrix[:, 5],
        "timestamps_Response":       times_matrix[:, 6],
        "timestamps_CatchOnset":     np.asarray(catch_onset, dtype=float),
        "timestamps_CatchResponse":  np.asarray(catch_response, dtype=float),
    })


class WMBindingBehaviorConverter:
    """
    Behavioral data converter for the Working Memory Binding task.

    Reads:
      - eventsRaw.mat  — Neuralynx TTL events (timestamp_us, ttl_code, on/off)
      - behavior CSV   — trial-by-trial behavioral data from task script

    Writes intervals/trials to the NWBFile, matching the Kyzar et al. 2024
    (DANDI #469) column structure.
    """

    def __init__(
        self,
        events_file: Union[str, Path],
        behavior_file: Union[str, Path],
    ) -> None:
        self.events_file = Path(events_file)
        self.behavior_file = Path(behavior_file)

        assert self.events_file.exists(), f"Events file not found: {self.events_file}"
        assert self.behavior_file.exists(), f"Behavior file not found: {self.behavior_file}"

    def add_to_nwbfile(self, nwbfile):
        """
        Align behavioral data with Neuralynx TTL timestamps and write trials table.
        """
        events = _load_events_mat(self.events_file)
        behavior = _load_behavior(self.behavior_file)
        timestamps = _extract_trial_timestamps(events)
        has_catch = "is_catch" in behavior.columns  # v2 datMat carries the catch columns

        if len(behavior) > len(timestamps):
            print(f"  Note: behavior has {len(behavior)} rows but only {len(timestamps)} trials found in events. Truncating.")
            behavior = behavior.iloc[:len(timestamps)].reset_index(drop=True)
        assert len(behavior) == len(timestamps), (
            f"Trial count mismatch: behavior has {len(behavior)} trials, "
            f"events have {len(timestamps)} trials."
        )

        # stop_time = next trial's fixation cross (last trial ends at response)
        start_times = timestamps["timestamps_FixationCross"].values
        stop_times = np.append(start_times[1:], timestamps["timestamps_Response"].values[-1])

        # Define columns — matching Kyzar et al. 2024 naming where applicable
        nwbfile.add_trial_column("loads",                  "Memory set size (always 2 for this task)")
        nwbfile.add_trial_column("loadsEnc1_PicIDs",       "Image ID of encoding stimulus 1")
        nwbfile.add_trial_column("loadsEnc2_PicIDs",       "Image ID of encoding stimulus 2")
        nwbfile.add_trial_column("loadsProbe_PicIDs",      "Image ID of the probe stimulus")
        nwbfile.add_trial_column("timestamps_FixationCross",  "Fixation cross onset (seconds)")
        nwbfile.add_trial_column("timestamps_Encoding1",      "Encoding stimulus 1 onset (seconds)")
        nwbfile.add_trial_column("timestamps_Encoding1_end",  "Encoding stimulus 1 offset (seconds)")
        nwbfile.add_trial_column("timestamps_Encoding2",      "Encoding stimulus 2 onset (seconds)")
        nwbfile.add_trial_column("timestamps_Encoding2_end",  "Encoding stimulus 2 offset (seconds)")
        nwbfile.add_trial_column("timestamps_Maintenance",    "Maintenance period onset (seconds)")
        nwbfile.add_trial_column("timestamps_Probe",          "Probe stimulus onset (seconds)")
        nwbfile.add_trial_column("timestamps_Response",       "Response onset (seconds)")
        nwbfile.add_trial_column("response_accuracy",  "1 = correct, 0 = incorrect")
        nwbfile.add_trial_column("response_key",       "Key pressed by subject (numeric code)")
        nwbfile.add_trial_column("correct_answer",     "Correct answer key for this trial (numeric code)")
        nwbfile.add_trial_column("rt",                 "Reaction time recorded by task script (seconds)")
        nwbfile.add_trial_column("rt_sliding_mean",    "Sliding mean of reaction time (seconds)")
        nwbfile.add_trial_column("probe_in_out",       "1 = probe was in memory set, 0 = not in set")
        nwbfile.add_trial_column("t_pre_stim",         "Pre-stimulus interval duration (seconds)")
        nwbfile.add_trial_column("t_delay1",           "Delay 1 duration (seconds)")
        nwbfile.add_trial_column("t_delay2",           "Delay 2 duration (seconds)")
        # Binding-specific columns
        nwbfile.add_trial_column("first_cat",    "Category of encoding stimulus 1")
        nwbfile.add_trial_column("second_cat",   "Category of encoding stimulus 2")
        nwbfile.add_trial_column("probe_cat",    "Category of the probe stimulus")
        nwbfile.add_trial_column("first_num",    "Stimulus index within category for encoding stimulus 1")
        nwbfile.add_trial_column("second_num",   "Stimulus index within category for encoding stimulus 2")
        nwbfile.add_trial_column("probe_num",    "Stimulus index within category for probe stimulus")
        # v2 catch recognition probe -- only present when the task ran the catch (v2 datMat)
        if has_catch:
            nwbfile.add_trial_column("is_catch",                 "1 = trial had a catch recognition probe (v2), 0 = not")
            nwbfile.add_trial_column("catch_PicID",              "Image ID shown at the catch probe (NaN if no catch)")
            nwbfile.add_trial_column("catch_correct_answer",     "Correct catch answer (1 = Yes/real item, 0 = No/foil)")
            nwbfile.add_trial_column("catch_response",           "Subject's catch response (1 = Yes, 0 = No; NaN if no catch)")
            nwbfile.add_trial_column("catch_accuracy",           "Catch accuracy (1 = correct, 0 = incorrect; NaN if no catch)")
            nwbfile.add_trial_column("catch_rt",                 "Catch reaction time in seconds (NaN if no catch)")
            nwbfile.add_trial_column("timestamps_CatchOnset",    "Catch probe onset, TTL 7 (seconds; NaN if no catch)")
            nwbfile.add_trial_column("timestamps_CatchResponse", "Catch response, TTL 8 (seconds; NaN if no catch)")

        for i, (beh_row, ts_row) in enumerate(zip(behavior.itertuples(), timestamps.itertuples())):
            trial_kwargs = dict(
                start_time=float(start_times[i]),
                stop_time=float(stop_times[i]),
                loads=2,
                loadsEnc1_PicIDs=int(beh_row.first_pic),
                loadsEnc2_PicIDs=int(beh_row.second_pic),
                loadsProbe_PicIDs=int(beh_row.probe_pic),
                timestamps_FixationCross=float(ts_row.timestamps_FixationCross),
                timestamps_Encoding1=float(ts_row.timestamps_Encoding1),
                timestamps_Encoding1_end=float(ts_row.timestamps_Encoding1_end),
                timestamps_Encoding2=float(ts_row.timestamps_Encoding2),
                timestamps_Encoding2_end=float(ts_row.timestamps_Encoding2_end),
                timestamps_Maintenance=float(ts_row.timestamps_Maintenance),
                timestamps_Probe=float(ts_row.timestamps_Probe),
                timestamps_Response=float(ts_row.timestamps_Response),
                response_accuracy=int(beh_row.acc),
                response_key=float(beh_row.key),
                correct_answer=float(beh_row.correct_answer),
                rt=float(beh_row.rt),
                rt_sliding_mean=float(beh_row.rt_sliding_mean),
                probe_in_out=int(beh_row.probe_validity),
                t_pre_stim=float(beh_row.t_pre_stim),
                t_delay1=float(beh_row.t_delay1),
                t_delay2=float(beh_row.t_delay2),
                first_cat=int(beh_row.first_cat),
                second_cat=int(beh_row.second_cat),
                probe_cat=int(beh_row.probe_cat),
                first_num=int(beh_row.first_num),
                second_num=int(beh_row.second_num),
                probe_num=float(beh_row.probe_num),
            )
            if has_catch:
                trial_kwargs.update(
                    is_catch=int(beh_row.is_catch),
                    catch_PicID=float(beh_row.catch_pic),
                    catch_correct_answer=float(beh_row.catch_correct),
                    catch_response=float(beh_row.catch_key),
                    catch_accuracy=float(beh_row.catch_acc),
                    catch_rt=float(beh_row.catch_rt),
                    timestamps_CatchOnset=float(ts_row.timestamps_CatchOnset),
                    timestamps_CatchResponse=float(ts_row.timestamps_CatchResponse),
                )
            nwbfile.add_trial(**trial_kwargs)

        return nwbfile

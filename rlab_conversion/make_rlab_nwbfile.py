from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from uuid import uuid4

import numpy as np
import scipy.io
import yaml
from dateutil.tz import tzutc
from pynwb import NWBFile, TimeSeries
from pynwb.file import Subject

from rlab_conversion.utils import SESSION_METADATA_FILENAME


def _load_metadata_file(metadata_file: Path):
    with metadata_file.open("r") as stream:
        return yaml.safe_load(stream)


def _load_events(events_raw_file: Path):
    """
    Load eventsRaw.mat and return (timestamps_sec, ttl_codes, session_start_datetime).

    events array columns:
      col 0 — Neuralynx timestamp in microseconds
      col 1 — TTL code
      col 2 — 1=rising edge, 0=falling edge
    """
    mat = scipy.io.loadmat(str(events_raw_file), simplify_cells=True)
    events = mat["events"]

    timestamps_us = events[:, 0]
    ttl_codes = events[:, 1].astype(np.int32)

    def us_to_sec(us):
        return (datetime.fromtimestamp(0, tzutc()) + timedelta(microseconds=us)).timestamp()

    timestamps_sec = np.array([us_to_sec(us) for us in timestamps_us])

    # Session start = timestamp of first rising edge of TTL 89 (experiment start)
    rising_mask = events[:, 2] == 1
    start_candidates = timestamps_us[(ttl_codes == 89) & rising_mask]
    if len(start_candidates) == 0:
        # Fall back to first event
        start_candidates = timestamps_us[rising_mask]
    start_us = start_candidates[0]
    session_start_datetime = datetime.fromtimestamp(0, tzutc()) + timedelta(microseconds=int(start_us))
    print("Session start time:", session_start_datetime)

    return timestamps_sec, ttl_codes, session_start_datetime


def make_rlab_nwbfile(
    events_raw_file: Path,
    metadata_path: Path,
) -> NWBFile:
    """
    Create an NWB file shell for a WM binding session.

    Populates:
      - Top-level metadata (identifier, session_start_time, etc.)
      - general/subject
      - acquisition/events  (raw TTL event stream)

    Parameters
    ----------
    events_raw_file : Path
        Path to eventsRaw.mat
    metadata_path : Path
        Path to metadata.yml
    """
    timestamps_sec, ttl_codes, session_start_time = _load_events(events_raw_file)
    metadata = _load_metadata_file(metadata_path)

    subject = Subject(
        subject_id=str(metadata["subject_id"]),
        age=metadata.get("age", "unknown"),
        sex=metadata.get("sex", "unknown"),
        species="Homo sapiens",
        description="Subject metadata",
    )

    nwbfile = NWBFile(
        session_description=metadata["session_description"],
        identifier=str(uuid4()),
        session_start_time=session_start_time,
        experimenter=metadata["experimenter"],
        lab=metadata["lab"],
        institution=metadata["institution"],
        session_id=str(metadata["session_id"]),
        subject=subject,
        notes=metadata.get("notes"),
        related_publications=metadata.get("related_publications") or None,
        keywords=metadata.get("keywords") or None,
        source_script="wm_binding_conversion.py",
        source_script_file_name="wm_binding_conversion",
    )

    # acquisition/events — raw TTL event stream
    nwbfile.add_acquisition(TimeSeries(
        name="events",
        description="TTL event codes recorded by the Neuralynx system.",
        data=ttl_codes,
        timestamps=timestamps_sec,
        unit="N/A",
    ))

    return nwbfile

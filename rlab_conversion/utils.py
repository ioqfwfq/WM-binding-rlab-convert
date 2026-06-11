from datetime import datetime, timedelta

from dateutil.tz import tzutc


def nlx_timestamp_to_float(timestamp: int) -> float:
    return (
        datetime.fromtimestamp(0, tzutc()) + timedelta(microseconds=timestamp)
    ).timestamp()


SESSION_METADATA_FILENAME = "metadata.yml"

# Global brain area code → name mapping (consistent across all patients/sessions)
BRAIN_AREA_CODES = {
    1:  "RH",      # Right Hippocampus
    2:  "LH",      # Left Hippocampus
    3:  "RA",      # Right Amygdala
    4:  "LA",      # Left Amygdala
    5:  "RAC",     # Right Anterior Cingulate
    6:  "LAC",     # Left Anterior Cingulate
    7:  "RSMA",    # Right Supplementary Motor Area
    8:  "LSMA",    # Left Supplementary Motor Area
    9:  "RPT",     # Right Posterior Temporal
    10: "LPT",     # Left Posterior Temporal
    11: "ROF",     # Right Orbitofrontal
    12: "LOF",     # Left Orbitofrontal
    20: "LAIFG",   # Left Anterior IFG
    22: "LMIFG",   # Left Middle IFG
    24: "LPIFG",   # Left Posterior IFG
    26: "LPSIFG",  # Left Posterior-Superior IFG
    28: "LMSIFG",  # Left Middle-Superior IFG
    30: "LHH",     # Left Hippocampal Head
    32: "LHB",     # Left Hippocampal Body
    34: "LHT",     # Left Hippocampal Tail
    29: "RHH",     # Right Hippocampal Head
    31: "RHB",     # Right Hippocampal Body
    33: "RHT",     # Right Hippocampal Tail
}

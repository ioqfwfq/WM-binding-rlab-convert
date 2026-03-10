import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Union

import numpy as np
import scipy.io
from dateutil.tz import tzutc
from pymatreader import read_mat

from rlab_conversion.utils import BRAIN_AREA_CODES


def _load_brain_area_mat(brain_area_file: Path) -> np.ndarray:
    """
    Load brainArea.mat.

    Returns array of shape (N_units, 4):
      col 0 — channel number
      col 1 — unit number within channel
      col 2 — clusterID_orig (original OSort cluster ID)
      col 3 — brain area code (see BRAIN_AREA_CODES in utils.py)
    """
    mat = scipy.io.loadmat(str(brain_area_file), simplify_cells=True)
    return mat["brainArea"].astype(int)


class OsortSortingInterface:
    """Data interface class for OSort sorting extractor."""

    def __init__(
        self,
        sort_folder: Union[str, Path],
        brain_area_file: Union[str, Path],
    ):
        """
        Parameters
        ----------
        sort_folder : str or Path
            Path to the folder containing A*_cells.mat OSort output files.
        brain_area_file : str or Path
            Path to brainArea.mat — maps (channel, unit) to (clusterID_orig, brain_area_code).
        """
        self.osort_folder = Path(sort_folder)
        self.brain_area_file = Path(brain_area_file)
        self._brain_area_table = _load_brain_area_mat(self.brain_area_file)

    def _collect_cell_file_paths(self):
        return list(self.osort_folder.glob("A*_cells.mat"))

    def _process_cell_file(self, cell_file: Path):
        search_result = re.search(r"\d+", cell_file.name)
        if search_result is None:
            raise ValueError(f"Could not extract channel number from {cell_file.name}")
        channel_num = int(search_result.group())

        channel_data = read_mat(cell_file)
        processing_timestamp = channel_data["processedOn"]
        spike_data = channel_data["spikes"]
        unit_nums = spike_data.T[0]
        spike_times_raw = spike_data.T[2]

        units = []
        for unit_num in np.unique(unit_nums):
            unit_mask = unit_nums == unit_num
            spike_times_unit = spike_times_raw[unit_mask]
            spike_times_sec = [
                (datetime.fromtimestamp(0, tzutc()) + timedelta(microseconds=st)).timestamp()
                for st in spike_times_unit
            ]
            units.append({
                "channel": channel_num,
                "unit_num": int(unit_num),
                "spike_times": spike_times_sec,
                "processing_timestamp": processing_timestamp,
            })
        return units

    def _extract_units(self):
        units = []
        for cell_file in self._collect_cell_file_paths():
            units.extend(self._process_cell_file(cell_file))
        return sorted(units, key=lambda x: (x["channel"], x["unit_num"]))

    def _lookup_brain_area(self, channel: int, unit_num: int):
        """
        Returns (clusterID_orig, brain_area_name) for a given (channel, unit_num).
        """
        table = self._brain_area_table
        mask = (table[:, 0] == channel) & (table[:, 1] == unit_num)
        matches = table[mask]
        if len(matches) == 0:
            raise ValueError(
                f"No brain area entry found for channel={channel}, unit={unit_num}. "
                f"Check brainArea.mat."
            )
        cluster_id_orig = int(matches[0, 2])
        area_code = int(matches[0, 3])
        area_name = BRAIN_AREA_CODES.get(area_code, f"unknown_{area_code}")
        return cluster_id_orig, area_name

    def _init_nwb_electrodes(self, nwbfile):
        """
        Set up NWB devices and electrodes table from brainArea.mat.
        One electrode per unique channel, one ElectrodeGroup per channel
        (named NLX-microwires-{channel}), matching Kyzar et al. 2024 convention.
        """
        table = self._brain_area_table
        unique_channels = np.unique(table[:, 0])

        nwbfile.add_electrode_column("origChannel", "Original Neuralynx channel number")

        for channel in unique_channels:
            area_code = int(table[table[:, 0] == channel][0, 3])
            area_name = BRAIN_AREA_CODES.get(area_code, f"unknown_{area_code}")

            device = nwbfile.create_device(
                name=f"NLX-microwires-{channel}",
                description=(
                    "Recordings were performed with Macro-Micro Hybrid Depth Electrodes "
                    "with Behnke Fried/Micro Inner Wire Bundle in which each individual "
                    "microwire has a diameter of 40 microns. Likewise, each Depth Electrode "
                    "has 8 microwires."
                ),
                manufacturer="Neuralynx",
            )
            electrode_group = nwbfile.create_electrode_group(
                name=f"NLX-microwires-{channel}",
                description="Microwire",
                device=device,
                location=area_name,
            )
            nwbfile.add_electrode(
                id=int(channel),
                x=float("nan"),
                y=float("nan"),
                z=float("nan"),
                imp=float("nan"),
                location=area_name,
                filtering="300-3000Hz",
                group=electrode_group,
                origChannel=int(channel),
            )

        return nwbfile

    def _add_units_to_nwbfile(self, nwbfile, units):
        electrodes_df = nwbfile.electrodes.to_dataframe()

        nwbfile.add_unit_column("clusterID_orig", "Original OSort cluster ID")

        for unit in units:
            channel = unit["channel"]
            unit_num = unit["unit_num"]
            cluster_id_orig, area_name = self._lookup_brain_area(channel, unit_num)
            electrode_idx = electrodes_df.index.get_loc(channel)

            nwbfile.add_unit(
                spike_times=unit["spike_times"],
                electrodes=[electrode_idx],
                clusterID_orig=cluster_id_orig,
            )

        return nwbfile

    def add_to_nwbfile(self, nwbfile):
        units = self._extract_units()
        nwbfile = self._init_nwb_electrodes(nwbfile)
        nwbfile = self._add_units_to_nwbfile(nwbfile, units)
        return nwbfile

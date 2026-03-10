"""
WM Binding → NWB conversion script.

Usage
-----
python examples/wm_binding_conversion.py --metadata-file D:/sandbox/P111CS/metadata.yml [--overwrite]

All session paths are defined inside the metadata YAML file.
See metadata_template.yml for the expected format.
"""

import argparse as ap
from pathlib import Path

import yaml
from pynwb import NWBHDF5IO

from rlab_conversion import (
    WMBindingBehaviorConverter,
    OsortSortingInterface,
    make_rlab_nwbfile,
)


def resolve_path(base_dir: Path, p: str) -> Path:
    """Resolve a path relative to the metadata file's directory."""
    path = Path(p)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def main():
    parser = ap.ArgumentParser(description="Convert WM binding session data to NWB format.")
    parser.add_argument("--metadata-file", type=Path, required=True,
                        help="Path to session metadata.yml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    metadata_file = args.metadata_file.resolve()
    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

    with metadata_file.open("r") as f:
        metadata = yaml.safe_load(f)

    base = metadata_file.parent
    behavior_file    = resolve_path(base, metadata["behavior_file"])
    events_raw_file  = resolve_path(base, metadata["events_raw_file"])
    brain_area_file  = resolve_path(base, metadata["brain_area_file"])
    sort_dir         = resolve_path(base, metadata["sort_dir"])

    for path in [behavior_file, events_raw_file, brain_area_file, sort_dir]:
        if not path.exists():
            raise FileNotFoundError(f"Not found: {path}")

    # 1. Create NWB file shell (session metadata + subject + acquisition/events)
    nwbfile = make_rlab_nwbfile(
        events_raw_file=events_raw_file,
        metadata_path=metadata_file,
    )

    # 2. Add behavioral trials table
    WMBindingBehaviorConverter(
        events_file=events_raw_file,
        behavior_file=behavior_file,
    ).add_to_nwbfile(nwbfile)

    # 3. Add spike sorting (electrodes + units)
    OsortSortingInterface(
        sort_folder=sort_dir,
        brain_area_file=brain_area_file,
    ).add_to_nwbfile(nwbfile)

    # 4. Write NWB file to output folder
    output_dir = Path(__file__).parent.parent / "output"
    output_dir.mkdir(exist_ok=True)
    subject_id = metadata["subject_id"]
    session_id = metadata["session_id"]
    nwbfile_path = output_dir / f"sub-{subject_id}_ses-{session_id}.nwb"

    if nwbfile_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"NWB file already exists: {nwbfile_path}. Use --overwrite to replace."
        )

    with NWBHDF5IO(path=nwbfile_path, mode="w") as io:
        io.write(container=nwbfile)

    print(f"NWB file written: {nwbfile_path}")


if __name__ == "__main__":
    main()

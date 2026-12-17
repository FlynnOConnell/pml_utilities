"""
filename metadata parser.

extracts experiment metadata from filenames and paths using pattern matching.
users can follow suggested naming conventions but deviations are handled gracefully.

naming convention (suggested):
    {animal}_{region}_{indicator}_{line}_{session}_{...}.tif

Examples
--------
    mouse_V1_GCaMP6f_Cux2_session01.tif
    zf_OB_Cal520_20240115.tif
    rat_S1_jGCaMP8m_CaMKII_run3.tif
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# each pattern is a tuple of (regex, canonical_value or None for direct match), matched
# case-sensitively as a whole token: "_" separates tokens, which \b would not
PATTERNS: dict[str, list[tuple[str, str | None]]] = {
    "calcium_indicator": [
        # GCaMP variants
        (r"(GCaMP\d[a-z]?)", None),
        (r"(jGCaMP\d[a-z]?)", None),
        (r"(gcamp\d[a-z]?)", None),
        # Cal-520 variants
        (r"Cal[-_]?520", "Cal-520"),
        (r"cal[-_]?520", "Cal-520"),
        # OGB-1
        (r"OGB[-_]?1", "OGB-1"),
        (r"ogb[-_]?1", "OGB-1"),
        # others
        (r"(Fluo-4)", None),
        (r"(RCaMP\d?[a-z]?)", None),
    ],
    "animal_model": [
        (r"mouse", "Mouse"),
        (r"Mouse", "Mouse"),
        (r"rat", "Rat"),
        (r"Rat", "Rat"),
        (r"zebrafish", "Zebrafish"),
        (r"Zebrafish", "Zebrafish"),
        (r"zf", "Zebrafish"),
        (r"ZF", "Zebrafish"),
    ],
    "brain_region": [
        # cortical areas
        (r"V1", "V1"),
        (r"S1", "S1"),
        (r"M1", "M1"),
        (r"A1", "A1"),
        # other regions
        (r"OB", "OB"),
        (r"PBN", "PBN"),
        (r"NTS", "NTS"),
        (r"ACC", "ACC"),
        (r"PFC", "PFC"),
        (r"HPC", "HPC"),
        (r"hippocampus", "HPC"),
        (r"Hippocampus", "HPC"),
    ],
    "transgenic_line": [
        (r"Cux2", "Cux2"),
        (r"cux2", "Cux2"),
        (r"[Ee]mx1", "Emx1"),
        (r"tetO[sS]?", "tetO"),
        (r"NeuroD", "NeuroD"),
        (r"CaMKII[αa]?", "CaMKII"),
        (r"camkii", "CaMKII"),
        (r"Thy1", "Thy1"),
        (r"thy1", "Thy1"),
        (r"PV", "PV"),
        (r"SST", "SST"),
        (r"VIP", "VIP"),
    ],
    "induction_method": [
        (r"AAV", "AAV"),
        (r"aav", "AAV"),
        (r"transgenic", "Transgenic"),
        (r"Transgenic", "Transgenic"),
        (r"Tg", "Transgenic"),
        (r"acute", "Acute injection"),
        (r"Acute", "Acute injection"),
    ],
}


@dataclass
class FilenameMetadata:
    """
    metadata extracted from filename.

    Attributes
    ----------
    calcium_indicator : str | None
        detected calcium indicator (e.g., "GCaMP6f", "Cal-520")
    animal_model : str | None
        detected animal model (e.g., "Mouse", "Zebrafish")
    brain_region : str | None
        detected brain region (e.g., "V1", "OB")
    transgenic_line : str | None
        detected transgenic line (e.g., "Cux2", "CaMKII")
    induction_method : str | None
        detected induction method (e.g., "AAV", "Transgenic")
    source_filename : str
        the filename that was parsed
    """

    calcium_indicator: str | None = None
    animal_model: str | None = None
    brain_region: str | None = None
    transgenic_line: str | None = None
    induction_method: str | None = None
    source_filename: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict, excluding None values."""
        result = {}
        if self.calcium_indicator:
            result["calcium_indicator"] = self.calcium_indicator
        if self.animal_model:
            result["animal_model"] = self.animal_model
        if self.brain_region:
            result["brain_region"] = self.brain_region
        if self.transgenic_line:
            result["transgenic_line"] = self.transgenic_line
        if self.induction_method:
            result["induction_method"] = self.induction_method
        return result

    def __bool__(self) -> bool:
        """True if any metadata was detected."""
        return bool(self.to_dict())

    def __len__(self) -> int:
        """Number of detected fields."""
        return len(self.to_dict())


def parse_filename_metadata(filename: str | Path) -> FilenameMetadata:
    """
    Extract metadata from filename using pattern matching.

    Parameters
    ----------
    filename : str | Path
        filename or full path to parse

    Returns
    -------
    FilenameMetadata
        detected metadata fields

    Examples
    --------
    >>> meta = parse_filename_metadata("mouse_V1_GCaMP6f_Cux2.tif")
    >>> meta.animal_model
    'Mouse'
    >>> meta.brain_region
    'V1'
    >>> meta.calcium_indicator
    'GCaMP6f'
    """
    # get just the filename stem (no extension, no path)
    if isinstance(filename, Path):
        name = filename.stem
    else:
        name = Path(filename).stem

    result = FilenameMetadata(source_filename=str(filename))

    for field_name, patterns in PATTERNS.items():
        for pattern, canonical in patterns:
            match = re.search(rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])", name)
            if match:
                # use canonical value if provided, else use the match
                value = (
                    canonical
                    if canonical
                    else match.group(1)
                    if match.lastindex
                    else match.group(0)
                )
                setattr(result, field_name, value)
                break  # first match wins for each field

    return result


def get_filename_suggestions() -> dict[str, dict]:
    """
    Get suggested metadata fields with their descriptions.

    returns dict of field definitions suitable for the metadata popup.
    """
    return {
        "calcium_indicator": {
            "canonical": "calcium_indicator",
            "label": "Indicator",
            "dtype": str,
            "description": "Calcium indicator (e.g., GCaMP6f, Cal-520, jGCaMP8m)",
            "examples": [
                "GCaMP6f",
                "GCaMP6s",
                "jGCaMP7f",
                "jGCaMP8m",
                "Cal-520",
                "OGB-1",
            ],
        },
        "animal_model": {
            "canonical": "animal_model",
            "label": "Animal",
            "dtype": str,
            "description": "Animal model (e.g., Mouse, Zebrafish, Rat)",
            "examples": ["Mouse", "Zebrafish", "Rat"],
        },
        "brain_region": {
            "canonical": "brain_region",
            "label": "Region",
            "dtype": str,
            "description": "Brain region (e.g., V1, S1, OB, HPC)",
            "examples": ["V1", "S1", "M1", "OB", "PBN", "NTS", "HPC"],
        },
        "transgenic_line": {
            "canonical": "transgenic_line",
            "label": "Line",
            "dtype": str,
            "description": "Transgenic line (e.g., Cux2, Emx1, CaMKII)",
            "examples": ["Cux2", "Emx1", "tetO", "CaMKII", "Thy1", "PV"],
        },
        "induction_method": {
            "canonical": "induction_method",
            "label": "Induction",
            "dtype": str,
            "description": "Expression method (e.g., AAV, Transgenic, Acute injection)",
            "examples": ["AAV", "Transgenic", "Acute injection"],
        },
    }

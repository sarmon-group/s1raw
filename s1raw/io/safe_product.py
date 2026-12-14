"""Resolves a RAW .SAFE product's manifest.safe into per-polarisation
(measurement .dat, index.dat, annot.dat) file triples."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

_POLARISATION_RE = re.compile(r"-s-(hh|hv|vv|vh)-", re.IGNORECASE)

# dataObject/@repID values used in the manifest for each role.
_MEASUREMENT_REP_ID = "measurementSchema"
_INDEX_REP_ID = "measurementIndexAnnotationSchema"
_ANNOT_REP_ID = "measurementAnnotationSchema"


@dataclass(slots=True, frozen=True)
class MeasurementFiles:
    polarisation: str
    dat_path: Path
    index_path: Path
    annot_path: Path


def _data_object_paths(manifest_root: ElementTree.Element, safe_dir: Path, rep_id: str) -> dict[str, Path]:
    """Map polarisation -> resolved file path for all dataObjects with the
    given repID."""
    result: dict[str, Path] = {}
    for data_object in manifest_root.iter("dataObject"):
        if data_object.get("repID") != rep_id:
            continue
        file_location = data_object.find("./byteStream/fileLocation")
        if file_location is None:
            continue
        href = file_location.get("href")
        if not href:
            continue
        match = _POLARISATION_RE.search(href)
        if not match:
            continue
        polarisation = match.group(1).lower()
        result[polarisation] = (safe_dir / href).resolve()
    return result


class SafeProduct:
    # Object that save Product files paths by their Polarizations 
    def __str__(self) -> str:
        return f"{self._measurements}"
    def __init__(self, safe_dir: str | Path):
        self.safe_dir = Path(safe_dir)
        manifest_path = self.safe_dir / "manifest.safe"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"no manifest.safe found in {self.safe_dir}")
        root = ElementTree.parse(manifest_path).getroot()
        # Get data, index, and annotations by Polarizations 
        dat_by_pol = _data_object_paths(root, self.safe_dir, _MEASUREMENT_REP_ID)
        index_by_pol = _data_object_paths(root, self.safe_dir, _INDEX_REP_ID)
        annot_by_pol = _data_object_paths(root, self.safe_dir, _ANNOT_REP_ID)

        polarisations = sorted(set(dat_by_pol) & set(index_by_pol) & set(annot_by_pol))
        if not polarisations:
            raise ValueError(f"could not resolve any complete measurement triple in {manifest_path}")

        self._measurements = {
            pol: MeasurementFiles(pol, dat_by_pol[pol], index_by_pol[pol], annot_by_pol[pol])
            for pol in polarisations
        }

    @property
    def polarisations(self) -> list[str]:
        return list(self._measurements)

    def measurement(self, polarisation: str) -> MeasurementFiles:
        try:
            return self._measurements[polarisation.lower()]
        except KeyError:
            raise KeyError(
                f"no measurement for polarisation {polarisation!r}; available: {self.polarisations}"
            ) from None

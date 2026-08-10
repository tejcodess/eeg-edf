from __future__ import annotations

import re
import shutil
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
import pyedflib


REQUIRED_BASENAMES = {
    "ElectrodeConfig.dat",
    "PtInfo.dat",
    "PtEvents.dat",
    "PtRecordSequence.dat",
    "PtImpfile.dat",
    "PtMarkedPages.dat",
    "TimeList.dat",
}

EEG_EXPORT_ORDER = [
    "Fp2",
    "F8",
    "T4",
    "T6",
    "O2",
    "Fp1",
    "F7",
    "T3",
    "T5",
    "O1",
    "F4",
    "C4",
    "P4",
    "F3",
    "C3",
    "P3",
    "Fz",
    "Cz",
    "Pz",
]

EXPECTED_ACQUISITION_CHANNELS = 40
EXPECTED_SAMPLE_RATE_HZ = 256
TIME_SPAN_TOLERANCE_SECONDS = 1.0
EDF_RECORD_DURATION_SECONDS = 1.0 / 32.0
RAW_SIGNAL_PHYSICAL_MIN = -32768.0
RAW_SIGNAL_PHYSICAL_MAX = 32767.0


@dataclass(slots=True)
class ConversionResult:
    temp_dir: Path
    edf_path: Path

    def cleanup_background(self, remover: Callable[..., object]):
        return lambda: remover(self.temp_dir, ignore_errors=True)


@dataclass(slots=True)
class PackageAnalysis:
    acquisition_labels: list[str]
    channel_count: int
    samples_per_channel: int
    inferred_sample_rate_hz: int
    observed_time_span_seconds: int
    duration_seconds: float
    exported_labels: list[str]
    exported_signals: list[np.ndarray]
    physical_units: list[str]
    scaling_note: str
    interleaved: bool


def _safe_extract_zip(archive: zipfile.ZipFile, destination: Path) -> None:
    for info in archive.infolist():
        if info.is_dir():
            continue

        member_path = Path(info.filename)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ValueError(f"ZIP entry escapes the extraction directory: {info.filename}")

        target_path = destination / member_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info, "r") as source, target_path.open("wb") as target:
            shutil.copyfileobj(source, target)


def _find_unique_file(root: Path, filename: str) -> Path:
    matches = [path for path in root.rglob("*") if path.is_file() and path.name.lower() == filename.lower()]
    if not matches:
        raise ValueError(f"Missing required file: {filename}")
    if len(matches) > 1:
        raise ValueError(f"Multiple files named {filename} were found in the uploaded package")
    return matches[0]


def _find_unique_eeg_file(root: Path) -> Path:
    matches = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".eeg"]
    if not matches:
        raise ValueError("Missing the proprietary .eeg file in the uploaded package")
    if len(matches) > 1:
        raise ValueError("The uploaded package must contain exactly one .eeg file")
    return matches[0]


def _parse_electrode_config(path: Path) -> list[str]:
    text = path.read_text(errors="replace").upper()
    tokens = re.findall(r"[A-Z0-9]{2,}", text)
    if "SPO2" not in tokens:
        raise ValueError("ElectrodeConfig.dat does not contain the expected acquisition-channel boundary marker SPO2")

    acquisition_labels = tokens[: tokens.index("SPO2")]
    if len(acquisition_labels) != EXPECTED_ACQUISITION_CHANNELS:
        raise ValueError(
            "ElectrodeConfig.dat does not match the expected 40-channel acquisition layout "
            f"(found {len(acquisition_labels)} channels before SPO2)"
        )
    return acquisition_labels


def _parse_time_list(path: Path) -> int:
    data = path.read_bytes()
    if len(data) != 16:
        raise ValueError(f"TimeList.dat has an unexpected size: {len(data)} bytes")

    start_seconds, end_seconds, _, duration_seconds = struct.unpack("<IIII", data)
    if end_seconds < start_seconds:
        raise ValueError("TimeList.dat contains an invalid time span")
    if duration_seconds == 0:
        raise ValueError("TimeList.dat does not contain a valid duration marker")
    return duration_seconds


def _validate_sample_rate(samples_per_channel: int, observed_time_span_seconds: int) -> int:
    inferred_duration = samples_per_channel / EXPECTED_SAMPLE_RATE_HZ
    if abs(inferred_duration - observed_time_span_seconds) > TIME_SPAN_TOLERANCE_SECONDS:
        raise ValueError(
            "The 40-channel / 256-Hz hypothesis does not fit this package: "
            f"raw duration is {inferred_duration:.5f}s but TimeList.dat reports {observed_time_span_seconds}s"
        )
    return EXPECTED_SAMPLE_RATE_HZ


def _reconstruct_signals(raw_samples: np.ndarray, channel_count: int) -> np.ndarray:
    if raw_samples.size % channel_count != 0:
        raise ValueError(
            f"The raw EEG stream size ({raw_samples.size} int16 values) is not divisible by {channel_count} channels"
        )
    return raw_samples.reshape(-1, channel_count).T


def _analyze_package(package_root: Path) -> PackageAnalysis:
    electrode_config = _find_unique_file(package_root, "ElectrodeConfig.dat")
    time_list = _find_unique_file(package_root, "TimeList.dat")
    eeg_path = _find_unique_eeg_file(package_root)

    for required_name in REQUIRED_BASENAMES:
        _find_unique_file(package_root, required_name)

    acquisition_labels = _parse_electrode_config(electrode_config)
    raw_samples = np.fromfile(eeg_path, dtype="<i2")
    channel_count = len(acquisition_labels)
    signals_by_channel = _reconstruct_signals(raw_samples, channel_count)
    samples_per_channel = signals_by_channel.shape[1]

    observed_time_span_seconds = _parse_time_list(time_list)
    inferred_sample_rate_hz = _validate_sample_rate(samples_per_channel, observed_time_span_seconds)
    duration_seconds = samples_per_channel / inferred_sample_rate_hz

    lookup = {label.upper(): index for index, label in enumerate(acquisition_labels)}
    exported_indices = []
    for label in EEG_EXPORT_ORDER:
        if label.upper() not in lookup:
            raise ValueError(f"The expected EEG channel {label} was not found in ElectrodeConfig.dat")
        exported_indices.append(lookup[label.upper()])

    exported_signals = [signals_by_channel[index].astype(np.float64) for index in exported_indices]

    return PackageAnalysis(
        acquisition_labels=acquisition_labels,
        channel_count=channel_count,
        samples_per_channel=samples_per_channel,
        inferred_sample_rate_hz=inferred_sample_rate_hz,
        observed_time_span_seconds=observed_time_span_seconds,
        duration_seconds=duration_seconds,
        exported_labels=EEG_EXPORT_ORDER.copy(),
        exported_signals=exported_signals,
        physical_units=["counts"] * len(EEG_EXPORT_ORDER),
        scaling_note=(
            "No calibration metadata was found in the supplied package, so the converter preserves raw int16 "
            "values as EDF physical values and labels them as counts."
        ),
        interleaved=True,
    )


def _build_header() -> dict[str, object]:
    return {
        "technician": "",
        "recording_additional": "converted from proprietary EEG package",
        "patientname": "",
        "patientcode": "",
        "patient_additional": "",
        "equipment": "pyedflib",
        "admincode": "",
        "sex": "unknown",
        "birthdate": "",
        "startdate": datetime(2000, 1, 1, 0, 0, 0),
    }


def _build_signal_headers(analysis: PackageAnalysis) -> list[dict[str, object]]:
    headers: list[dict[str, object]] = []
    for label, unit, _signal in zip(analysis.exported_labels, analysis.physical_units, analysis.exported_signals, strict=True):
        headers.append(
            {
                "label": label,
                "dimension": unit,
                "sample_frequency": analysis.inferred_sample_rate_hz,
                "physical_min": RAW_SIGNAL_PHYSICAL_MIN,
                "physical_max": RAW_SIGNAL_PHYSICAL_MAX,
                "digital_min": -32768,
                "digital_max": 32767,
                "transducer": "",
                "prefilter": "",
            }
        )

    return headers


def _write_edf(package_root: Path, analysis: PackageAnalysis) -> Path:
    edf_path = package_root / "converted.edf"
    writer = pyedflib.EdfWriter(str(edf_path), len(analysis.exported_signals), file_type=pyedflib.FILETYPE_EDFPLUS)
    try:
        writer.setHeader(_build_header())
        writer.setSignalHeaders(_build_signal_headers(analysis))
        writer.setDatarecordDuration(EDF_RECORD_DURATION_SECONDS)
        writer.writeSamples(analysis.exported_signals)
    finally:
        writer.close()

    return edf_path


def convert_package_zip(zip_stream: BinaryIO) -> ConversionResult:
    temp_dir = Path(tempfile.mkdtemp(prefix="eeg-conversion-"))
    try:
        with zipfile.ZipFile(zip_stream) as archive:
            _safe_extract_zip(archive, temp_dir)

        analysis = _analyze_package(temp_dir)
        edf_path = _write_edf(temp_dir, analysis)
        return ConversionResult(temp_dir=temp_dir, edf_path=edf_path)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

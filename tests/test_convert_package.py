from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pyedflib

from app.eeg_converter import EEG_EXPORT_ORDER, convert_package_zip


SOURCE_LABELS = [
    "X1",
    "FP1",
    "FP2",
    "X2",
    "F7",
    "F3",
    "FZ",
    "F4",
    "F8",
    "A1",
    "T3",
    "C3",
    "CZ",
    "C4",
    "T4",
    "A2",
    "T5",
    "P3",
    "PZ",
    "P4",
    "T6",
    "O1",
    "X3",
    "O2",
    "EKG",
    "EMG",
    "X4",
    "X5",
    "X6",
    "X7",
    "X8",
    "RESPDC",
    "REF",
    "AVG",
    "LEARX15",
    "X16",
    "X17",
    "X18",
    "EKG",
    "GND",
]

REAL_SAMPLE_PACKAGE = os.environ.get("EEG_REAL_SAMPLE_PACKAGE")
REAL_REFERENCE_EDF = os.environ.get("EEG_REAL_REFERENCE_EDF")


def _write_synthetic_package(root: Path, raw: np.ndarray) -> None:
    (root / "ElectrodeConfig.dat").write_text("\n".join(SOURCE_LABELS + ["SPO2", "OTHER"]))
    (root / "TimeList.dat").write_bytes((0).to_bytes(4, "little") + (727).to_bytes(4, "little") + (0).to_bytes(4, "little") + (727).to_bytes(4, "little"))
    for filename in ["PtInfo.dat", "PtEvents.dat", "PtRecordSequence.dat", "PtImpfile.dat", "PtMarkedPages.dat"]:
        (root / filename).write_bytes(b"")
    (root / "synthetic.eeg").write_bytes(raw.tobytes())


def _zip_directory(root: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in root.iterdir():
            if path.is_file():
                archive.write(path, arcname=path.name)


def _build_expected_export(raw: np.ndarray) -> np.ndarray:
    source_by_channel = raw.reshape(-1, 40).T
    index_map = {label.upper(): index for index, label in enumerate(SOURCE_LABELS)}
    return np.vstack([source_by_channel[index_map[label.upper()]] for label in EEG_EXPORT_ORDER])


class SyntheticPackageConversionTest(unittest.TestCase):
    def test_synthetic_package_converts_to_readable_edf(self) -> None:
        samples_per_channel = 186168
        raw = np.arange(40 * samples_per_channel, dtype=np.int16)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _write_synthetic_package(root, raw)
            zip_path = root / "package.zip"
            _zip_directory(root, zip_path)

            with zip_path.open("rb") as stream:
                result = convert_package_zip(stream)

            try:
                expected = _build_expected_export(raw)

                with pyedflib.EdfReader(str(result.edf_path)) as reader:
                    self.assertEqual(reader.signals_in_file, 19)
                    self.assertEqual([reader.getLabel(i) for i in range(reader.signals_in_file)], EEG_EXPORT_ORDER)
                    self.assertEqual([reader.getSampleFrequency(i) for i in range(reader.signals_in_file)], [256.0] * 19)
                    self.assertEqual([reader.getPhysicalDimension(i) for i in range(reader.signals_in_file)], ["counts"] * 19)
                    self.assertEqual(list(reader.getNSamples()), [samples_per_channel] * 19)
                    self.assertEqual(reader.file_duration, samples_per_channel / 256)

                    exported = np.vstack([reader.readSignal(i) for i in range(reader.signals_in_file)])
                    self.assertEqual(exported.shape, expected.shape)
                    np.testing.assert_array_equal(np.rint(exported).astype(np.int16), expected)
            finally:
                shutil.rmtree(result.temp_dir, ignore_errors=True)


class ContinuousSamplePreservationTest(unittest.TestCase):
    def test_exported_channels_preserve_continuous_raw_samples(self) -> None:
        samples_per_channel = 186168
        raw = np.arange(40 * samples_per_channel, dtype=np.int16)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            _write_synthetic_package(root, raw)
            zip_path = root / "package.zip"
            _zip_directory(root, zip_path)

            with zip_path.open("rb") as stream:
                result = convert_package_zip(stream)

            try:
                source_by_channel = raw.reshape(-1, 40).T
                index_map = {label.upper(): index for index, label in enumerate(SOURCE_LABELS)}
                expected = np.vstack([source_by_channel[index_map[label.upper()]] for label in EEG_EXPORT_ORDER])

                with pyedflib.EdfReader(str(result.edf_path)) as reader:
                    self.assertEqual(reader.signals_in_file, 19)
                    self.assertEqual([reader.getLabel(i) for i in range(reader.signals_in_file)], EEG_EXPORT_ORDER)
                    self.assertEqual([reader.getSampleFrequency(i) for i in range(reader.signals_in_file)], [256.0] * 19)

                    samples_in_file = list(reader.getNSamples())
                    self.assertEqual(samples_in_file, [samples_per_channel] * 19)
                    self.assertEqual(reader.file_duration, samples_per_channel / 256)

                    exported = np.vstack([reader.readSignal(i) for i in range(reader.signals_in_file)])
                    self.assertEqual(exported.shape, expected.shape)
                    np.testing.assert_array_equal(np.rint(exported).astype(np.int16), expected)
            finally:
                shutil.rmtree(result.temp_dir, ignore_errors=True)


@unittest.skipUnless(
    REAL_SAMPLE_PACKAGE
    and REAL_REFERENCE_EDF
    and Path(REAL_SAMPLE_PACKAGE).exists()
    and Path(REAL_REFERENCE_EDF).exists(),
    "Set EEG_REAL_SAMPLE_PACKAGE and EEG_REAL_REFERENCE_EDF to run manual real-sample validation",
)
class RealSampleValidationTest(unittest.TestCase):
    def test_real_126071503_sample_matches_reference_edf(self) -> None:
        sample_package = Path(REAL_SAMPLE_PACKAGE)
        reference_edf = Path(REAL_REFERENCE_EDF)

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_zip:
            zip_path = Path(tmp_zip.name)

        result = None
        try:
            with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in sample_package.iterdir():
                    if path.is_file():
                        archive.write(path, arcname=path.name)

            with zip_path.open("rb") as stream:
                result = convert_package_zip(stream)

            with pyedflib.EdfReader(str(result.edf_path)) as reader:
                self.assertEqual(reader.signals_in_file, 19)
                self.assertEqual([reader.getLabel(i) for i in range(reader.signals_in_file)], EEG_EXPORT_ORDER)
                self.assertEqual([reader.getSampleFrequency(i) for i in range(reader.signals_in_file)], [256.0] * 19)
                self.assertEqual([reader.getPhysicalDimension(i) for i in range(reader.signals_in_file)], ["counts"] * 19)

            with pyedflib.EdfReader(str(reference_edf)) as reference:
                self.assertEqual(reference.signals_in_file, 19)
                self.assertEqual([reference.getLabel(i) for i in range(reference.signals_in_file)], EEG_EXPORT_ORDER)

        finally:
            zip_path.unlink(missing_ok=True)
            if result is not None:
                shutil.rmtree(result.temp_dir, ignore_errors=True)

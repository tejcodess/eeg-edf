# EEG to EDF Microservice

Minimal FastAPI service that accepts a ZIP upload containing a proprietary EEG package and returns a generated EDF+ file.

## Input contract

`POST /convert-to-edf` accepts `multipart/form-data` with a single file field named `package`.

The ZIP must contain:

- one proprietary `.eeg` file
- `ElectrodeConfig.dat`
- `PtInfo.dat`
- `PtEvents.dat`
- `PtRecordSequence.dat`
- `PtImpfile.dat`
- `PtMarkedPages.dat`
- `TimeList.dat`

`PtComments.dat` and `PatientReport.rtf` may be present but are ignored.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/convert-to-edf \
  -F "package=@C:\path\to\your-package.zip"
```

## How the package is parsed

The converter extracts the ZIP into a temporary directory and never modifies the original upload.

- The `.eeg` file is read directly as little-endian signed int16 values.
- `ElectrodeConfig.dat` supplies the acquisition ordering.
- `TimeList.dat` provides a duration marker used to validate the 40-channel / 256-Hz hypothesis.
- The raw stream is interpreted as interleaved channel frames: each sample timepoint contains one value per acquisition channel.

## Exported channels

Only the 19 standard EEG channels are written to EDF, in the same order as the reference EDF:

`Fp2, F8, T4, T6, O2, Fp1, F7, T3, T5, O1, F4, C4, P4, F3, C3, P3, Fz, Cz, Pz`

Auxiliary channels such as EKG, EMG, RESPDC, REF, AVG, GND, and SPO2 are not exported.

## Scaling and units

No calibration metadata was found in the supplied package, so the converter preserves raw int16 values as EDF physical values and labels the signals as `counts`.

That is an explicit limitation, not a claim that the data are microvolts.

## Run locally

Use Python 3.11 on Windows for the first setup. PyEDFlib has a prebuilt wheel there, while Python 3.13 may try to compile from source.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
py -3.11 -m pip install -r requirements.txt
py -3.11 -m uvicorn app.main:app --reload
```

## Automated tests

The normal test suite is self-contained and uses synthetic EEG/package data. It does not require any local sample files.

Run it with:

```bash
py -3.11 -m unittest discover -s tests -p "test_*.py" -v
```

If you have the real 126071503 sample package and the reference EDF, you can run the manual validation path by setting:

- `EEG_REAL_SAMPLE_PACKAGE`
- `EEG_REAL_REFERENCE_EDF`

Then run:

```bash
py -3.11 -m unittest tests.test_convert_package.RealSampleValidationTest -v
```

The real sample data is not included in this repository.

## Test the service

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Convert a real EEG package you own:

```bash
curl -X POST http://127.0.0.1:8000/convert-to-edf \
  -F "package=@C:\path\to\your-package.zip" \
  --output converted.edf
```

The ZIP must contain the proprietary `.eeg` file and the required sidecar `.dat` files listed above.

If you want to reproduce the legacy 126071503 validation locally, keep the real files outside the repo and use the manual test path described above.

## Output format

The API returns an EDF+ download named `converted.edf`.

## Assumptions and limitations

- The exact vendor format is still not identified.
- The 40-channel / 256-Hz layout is validated from the package metadata, but the converter is still scoped to this package family.
- Exact microvolt calibration is not recoverable from the observed metadata, so the output preserves counts instead of inventing a scale.
- The export uses a neutral placeholder recording date because the exact calendar timestamp is not confidently recoverable from the supplied package.
- The service is intentionally disposable and does not include authentication, databases, queues, or a frontend.

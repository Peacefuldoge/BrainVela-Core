# Paired preprocessing QC and output metadata

Core 0.4.1 introduced paired QC and per-recording sidecars. The current preprocessing algorithm is `2.0.2`. Its version is part of the cache key, so a result from an earlier algorithm is recomputed on first use. The base Core installation supports these checks without a UI, LLM or LangGraph.

## Run and inspect a recording

Replace the example paths with a continuous recording and its data root. This example selects the current default window length of two seconds and disables ICA.

```python
from eeg_agent import EEGTools

tools = EEGTools(data_root='/mnt/d/EEG', output_root='./agent_runs')
result = tools.invoke('preprocess_eeg', {
    'source': '/mnt/d/EEG/sub-01.edf',
    'target_sfreq': 250,
    'window_seconds': 2,
    'use_ica': False,
})
print(result['quality_comparison_html'])
args = {'source': result['output_npz']}
qc = tools.invoke('compare_eeg_quality', args)
meta = tools.invoke('inspect_output_metadata', args)
print(qc['integrity'], meta['data']['shape'], meta['data'].get('channels_assumed'))
if qc['status'] == 'compared':
    print(qc['paired_windows'], qc['paired_channels'], qc['summary'])
else:
    print(qc['reason'])
```

`compare_eeg_quality` reads the report generated from this recording and its processed output. For comparisons across different recordings, use [the preview and comparison API](preview.zh-CN.md).

## Find the files

Each new computation writes its own directory. A cache hit returns the existing paths.

```text
agent_runs/processed/<uuid>/
├── sub-01_preprocessed.npz
├── sub-01_preprocessed.provenance.json
├── quality_comparison.json
├── quality_comparison.csv
├── quality_comparison.html
└── output_metadata.json
```

| Result field | Contents |
| --- | --- |
| `output_npz` | Retained EEG windows, sampling rate, units, channels, timing, connectivity and embedded processing metadata |
| `provenance_json` | Algorithm identifier, source bundle with companion files and SHA-256 digests, parameters, environment and output digest |
| `quality_comparison_json` | Full paired report including sample selection, window times when available, per-channel values, limits and rejection statistics |
| `quality_comparison_csv` | One row per matched channel and metric, with before, after, difference and unit |
| `quality_comparison_html` | Human-readable comparison and interpretation limits |
| `output_metadata_json` | Recording identity, processing settings, output layout, report locations and digests |

The preprocessing result includes `qc_snapshot` for later display. It captures the status, pairing, summary, per-channel measurements and relevant limitations. The full JSON report retains additional details such as the paired intervals and median absolute DC offsets.

A completed call to `batch_preprocess` returns both the working `manifest_json` and `batch_metadata_json`, plus separate copies in `archived_manifest_json` and `archived_batch_metadata_json`. The working manifest tracks file status and cache hits during retries. Use the archived pair for the counts and outcomes of a specific attempt. Each entry points to its recording files, which must be preserved separately. See [batch inputs, recovery and locking](batch-and-datasets.zh-CN.md).

## Interpret the paired comparison

- **Matched time intervals.** The algorithm samples up to 64 retained output windows deterministically across the recording and reads the corresponding source intervals. Each side uses its own sampling rate, so the sample counts may differ. Intervals that cannot be read in full are skipped. Check `paired_windows` and `window_rejection` together.
- **Channel identity.** Channels are matched to the original recording by name or explicit source mapping. Virtual channels, protected reference channels and channels with global or local repairs are excluded. If the original labels were generated, `data.channels_assumed` is true. A within-recording pair can still identify the same signal column. Such a label cannot establish electrode identity across recordings. Older metadata may lack this flag.
- **Measurements.** Each window and channel is centered separately on both sides. The report includes median RMS and peak-to-peak amplitude in µV, flat-window and excessive-amplitude fractions, and Welch-based 50/60 Hz line-to-background power ratios when the frequency range and resolution permit. Missing measurements are null. Each delta is the processed value minus the original value. Summary means use channels with measurements on both sides.
- **Units.** MNE returns volts. A continuous NPZ with `data_unit` uses its declared unit. For unlabelled numeric input, `mat_unit` defaults to `"uV"` and also accepts `"mV"` or `"V"`. Supply `input_sfreq` in Hz and verified `input_channels` in array order when needed.
- **No valid pairs.** If channel matching fails or no complete source interval is available, the status is `not_comparable`. Show the reason and omit improvement estimates.

Paired metrics describe the retained subset. Rejection can bias the comparison. Filtering, resampling, ICA, referencing and channel selection can all change amplitude or spectral estimates. Short windows limit the interpretation of low-frequency and line-noise measures. A smaller value alone cannot establish better signal quality. These checks support research review and carry no clinical interpretation.

## Verify the report set

The metadata schema ID remains `org.eeg-agent.preprocessed-recording/1.0`. The packaged [JSON Schema](../eeg_agent/resources/output_metadata.schema.json) describes the project format. `validate_output_metadata(payload, output_npz)` checks the metadata layout and unit, then verifies the NPZ path, SHA-256, dimensions, channel names and sampling rate. This function alone does not validate the three QC reports.

`compare_eeg_quality` and `inspect_output_metadata` both require the complete report set. They check the recorded paths against the expected filenames in the NPZ directory. Each sidecar must be a regular file of at most 64 MiB and must resolve to the expected path. They compare the JSON report's schema, status, window counts, processed channels, sampling rate and window rejection details against the metadata. For a completed comparison they also check the paired channel list against the per-channel rows.

| Returned `integrity` | What was verified |
| --- | --- |
| `sha256` | The three QC files match their individual SHA-256 digests in `output_metadata.json` under `quality.report_sha256`, in addition to the recording and structure checks |
| `legacy_structure_only` | Earlier compatible metadata supplies no report digests. The NPZ remains bound by SHA-256 and the report paths and structure are checked. Original QC report bytes cannot be verified against a saved digest |

The preprocessing result and both readers return `artifact_sha256` for the NPZ, metadata and three QC files. The preprocessing result also includes the digest of `provenance_json`. Keep the original result if you need to detect changes to the metadata itself. A fresh digest for a legacy file describes its current bytes. It cannot recover a missing historical digest. These local checks assume a trusted workspace and provide no digital signature.

## Recover missing or changed files

1. Use the processed NPZ path as `source` for both readers. Keep the original directory structure and paths. Copying a report from another run can fail the recording checks.
2. If a present metadata sidecar or its reports fail validation, `validate_eeg` returns `status="requires_review"` and `output_metadata_status="invalid"`. Without an `output_metadata.json`, generic NPZ validation can still pass. That result alone gives no assurance of paired QC availability.
3. For missing or mismatched reports, rerun `preprocess_eeg` on the original continuous recording. The cache checks the NPZ, provenance, metadata and three report files against stored digests. Missing or changed artifacts prevent a cache hit. Use `use_cache=False` to request a new computation explicitly. Earlier outputs without the sidecars need a fresh run for paired QC.

The metadata uses EEG-Agent's own schema. BIDS and NWB exports require separate conversion. Paths and subject identifiers can be present in reports, metadata and manifests. Review them before sharing.

## Test locally

```bash
python -m pytest -q tests/agent/test_v041_quality_metadata.py tests/test_batch.py tests/test_preview.py
```

# OOH Intelligence 2.0 implementation notes

## 2.1 optional Gemini review

A user can request a second opinion on a selected execution photo with
uncertain display orientation. Gemini proposes display corners. The app
validates the corners and measures the orientation locally. The user chooses
whether to apply the suggestion as a local orientation correction. The
correction affects orientation folders and preserves the prior campaign and
quality decisions.

The regular analysis uses the same local models. The optional review requires
internet access, a user-provided key, and an upload confirmation for each
photo. Version 2.1 uses Python's standard HTTPS client with the existing
image libraries. The 71-test Linux run included mocked API responses, consent,
file-integrity checks, and orientation approval. Live Google requests require
the user's API key.

## 2.0.3 display localization and export

The app omits the **Unclassified** format folder. It checks the visible
advertising display before routing a photo to Vertical or Horizontal. Color and boundary cues help locate digital displays, and the geometric measurement keeps width and height aligned on skewed surfaces. An
ambiguous display is routed to **Uncertain_Orientation**. Open a photo in
the gallery to review the chosen surface and set a local orientation
correction for export. Run a new analysis to refresh automatic results from
older sessions. HEIC continues to export as JPEG by default.

## 2.0.2 placement folders

Export groups use **Vertical** and **Horizontal** as the first folders.
Orientation follows the detected advertisement or its verified artwork
geometry. Plausible adjacent faces on a broad outdoor structure can be measured
together. Square or insufficient evidence goes into **Uncertain_Orientation**.
Choose **Orientation only** for the simplest layout. The JPEG default from
2.0.1 remains in place.

## Pipeline

1. Discover nested execution folders and supported files. Exclude app outputs, application data, and selected reference paths.
2. Prefetch content hashes using a small ordered work queue. Exclude byte and decoded-pixel duplicates. Reject only demonstrably unusable images during the lightweight screen.
3. Cache artwork fingerprints by content. Search a pooled local-feature index for larger reference collections. Verify plausible candidates using descriptor correspondence, projective alignment, layout agreement and localized creative differences. A shared color palette or brand logo alone cannot pass verification.
4. Use the verified surface as the execution region. **Deep Analysis** can retry at higher resolution and contrast. In general mode, use the existing surface proposal and CLIP verification flow.
5. Run CLIP and YOLOX only as needed. Use the same initialized ONNX sessions within a run. Reuse whole-image features across changed reference sets where compatible.
6. Store execution measurements independently from scoring preferences. Recompute the score and strict export eligibility when the quality threshold or weights change. Confirmed artwork evidence is a separate 0–100 index. It does not change execution quality or count as a calibrated probability.
7. Group perceptually similar frames. Keep distinct qualifying photographs by default. **Smart Diversity** can reduce close groups while considering framing, context, format and lighting.
8. Export into placement orientation folders with optional campaign, artwork and format groups. The HEIC preference controls Windows-compatible export copies. In 2.0.1, JPEG is the default. Generate the optional HTML report after copying photos.

The Qt worker runs the pipeline outside the interface thread. One process owns ONNX model state. Local SQLite writes are batched and completed work is flushed when a run is cancelled. Session migration preserves saved V04 results and settings. Incompatible V04 recognition measurements are recalculated. The 2.0.1 compatibility update changes legacy Original HEIC preferences to JPEG. PNG remains available, and Original can be explicitly selected after updating.

## Recognition and validation limits

- Exact campaign discrimination uses local feature and layout verification. Very small, heavily blurred, cropped or reflective displays can remain uncertain. Consent-cleared agency execution examples are needed to measure deployment recall.
- Matching uses indexed SIFT for shortlisting. CLIP supports execution and format evaluation, and its semantic similarity cannot confirm a campaign. PDF import and local OCR were left out. Reference inputs use the supported raster decoders.
- Visible lower-scene objects, proximity and obstruction support contextual scoring. Single images cannot establish vehicle motion, flow, reach, or advertising performance. Structure and size labels remain uncertain where geometric or metadata evidence is weak.
- The portable package bundles the CPU runtime. CUDA or DirectML requires a compatible local ONNX Runtime provider and platform installation. GPU behavior and Windows-side launch were not exercised by the Linux benchmark.
- Optional local corrections are applied by campaign and image content. They can block export and correct labels or clusters. They do not retrain any model or override strict verification.
- Useful next assessments include a labeled 1,000–5,000-image agency set, Windows hardware tests, multilingual text evidence for promotion edits, small-display recall, separately measured provider throughput, and Windows HEIC decode profiling on the actual photo mix.

## Files changed or added

| Area | Files |
|---|---|
| Analysis and recognition | `app/analysis.py`, `app/imaging.py`, `app/models.py`, `app/references.py` |
| Orchestration and settings | `app/pipeline.py`, `app/config.py`, `app/storage.py` |
| New duplicate, diagnostics and review modules | `app/duplicates.py`, `app/diagnostics.py`, `app/feedback.py`, `app/feedback_ui.py` |
| Interface and export | `app/ui.py`, `app/gallery.py`, `app/exporter.py`, `app/html_report.py` |
| Tests and measurement | Updated `tests/test_core.py`. Added `tests/test_analysis_v2.py`, `tests/test_campaign_export.py`, `tests/test_campaign_matching.py`, `tests/test_feedback.py`, `tests/test_pipeline_20.py`, `scripts/benchmark_20.py`, `AUDIT_2_0.md`. |
| Desktop screenshots | `screenshots/01-campaign-workspace.png`, `02-campaign-coverage.png`, `03-performance.png`, `04-artwork-comparison.png`. |
| Setup and deployment | `README.md`, `TROUBLESHOOTING.md`, `THIRD_PARTY_LICENSES.md`, `build_windows.bat`, portable `Launch_V2_0.bat` |


## Validation

The 2.0.3 automated suite completed 61 tests on Linux, including offline Qt startup,
the real public billboard and vehicle fixtures, export integrity, HEIC
conversion, strict match exclusion, SQLite migration, cache-only rescoring,
caching during cancellation, and example-derived display orientation geometry. A separate offscreen reference-mode run
confirmed and exported three distinct photos derived from a public roadside
photo, excluded an exact artwork and a duplicate, and rejected an unrelated
photo. The included screenshots use that sample. See AUDIT_2_0.md for measured
throughput and controlled matching results.

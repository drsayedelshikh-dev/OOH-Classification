# OOH Intelligence 2.1
**Smarter Outdoor Execution Selection**

OOH Intelligence is a Python desktop application for sorting agency campaign photography locally. Import a campaign folder, review the automated selections and their component scores, and export original files grouped by OOH format. The regular analysis and export workflow runs offline. An optional Gemini review can suggest orientation for a single uncertain photo.

## Portable launch on Windows

On 64-bit Windows 10 or 11, extract the complete portable ZIP. Double-click **App.exe** or **Launch_V2_1.bat**. Keep the **Files** folder beside both launchers. The portable package includes Python, its dependencies, and the AI models. It works offline after extraction.

To upgrade, extract the full 2.1 ZIP to a new folder and open its launcher. The app uses the existing Windows settings and analysis history. Start a new analysis to apply the revised advertising-display detection to photos processed with older versions.

## Install and launch from source on Windows

Use 64-bit Windows 10 or 11 and [64-bit Python 3.12](https://www.python.org/downloads/windows/) with the Python launcher. Extract the source ZIP to a writable local folder. Start with a short folder path, such as `C:\OOH`.

1. Run `install.bat` from Command Prompt to create the local environment and install the pinned app dependencies.
2. Run `setup_models.bat` while connected. It downloads about 152 MiB of model assets and verifies each file against a SHA-256 checksum.
3. Double-click `run.bat` to start the desktop app.

The source archive contains setup scripts. The model files and dependency wheels are downloaded separately.

### Install on an offline Windows PC

On a connected Windows x64 PC with Python 3.12, run `prepare_offline.bat`. It prepares two folders, `wheelhouse` and `ai_models`. Transfer the entire application source folder with those two folders to the offline PC. Install Python using its offline installer if needed, then run the following commands from Command Prompt.

```bat
install.bat --offline
run.bat
```

To prepare build dependencies as well, use `prepare_offline.bat --build` on the connected PC. Large Windows wheel sets and model files need additional free space for installation and packaging.

### Build a Windows executable

On a Windows x64 PC with the app installed and models ready, run `build_windows.bat`. For a prepared offline installation, run `build_windows.bat --offline`. Open `dist\OOH_Intelligence\OOH_Intelligence.exe`. Keep the executable, `_internal` folder, and `ai_models` folder together. No Python installation is required on a target machine running the bundled distribution. The Windows executable build and launch still require Windows-side verification. This delivery was developed on Linux.

## Analyze a campaign

1. Browse for a folder or drop it into **Import**. Images in nested folders are included. JPG, PNG, WebP, BMP, TIFF, and HEIC/HEIF are supported with the included decoders. For multi-frame files, the first frame is analyzed.
2. Use **Reference Artworks** to add one artwork, several files, or a folder. With references supplied, export requires confirmed verification of the specific creative and a separate qualifying execution score. Exact copies of the creative are identified as artwork. All qualifying distinct photos export by default. Close variants, heavy obstructions, and very small placements can remain uncertain.
3. Choose an output destination and select **Analyze & Select**. The default quality threshold is 75/100. Automatic export is enabled by default. Pause and cancel take effect at a checkpoint after the current operation.
4. Review **Overview**, **Coverage**, **Gallery**, **Performance**, and **Export**. Double-click a gallery card to compare the reference, original photograph, detected surface, and perspective-corrected preview. Use filters to review uncertain or unrelated photos. Change the quality threshold and rerun selection to reuse measurements. Advanced settings support local feedback, processing modes, export organization, optional reports, and cache management.
5. **Export** shows the chosen destination and group sizes. The first folders are **Vertical**, **Horizontal**, or **Uncertain_Orientation**, based on the advertising placement inside the photo. Exports omit the format subfolder when the format is Unclassified. Select **Orientation only** to skip all optional campaign, artwork, and format subfolders. To correct a photo, open it in the Gallery, choose **Set orientation**, and save the correction before exporting again. Outputs use `Best_OOH_Executions_YYYY-MM-DD_HH-MM-SS` with a collision suffix if needed. A requested analysis report sits beside the format folders. When zero photos qualify, an enabled HTML report can still summarize the campaign without copying any photos.

The score bands are Outstanding (90–100), Excellent (80 to below 90), Good (75 to below 80), Average (60 to below 75), and Poor (below 60). Settings weights are proportionally normalized across the available criteria. Traffic importance is a separate multiplier for context. Traffic is detected visual context in the photo. Context scoring recognizes roadside, pedestrian, and interior scenes. Similar photos are marked for review and retained if eligible. Identical bytes or identical oriented RGB pixels get one representative, selected deterministically by scan order. Input files stay in place. Selected HEIC and HEIF photos export as JPEG by default. Old 2.0 settings with the Original HEIC option switch to JPEG after installing 2.0.1. Existing PNG settings are preserved. You can explicitly choose PNG or Original in Settings. Other formats are exported as verified original-byte copies.

A clearly named folder or file containing a suffix such as `12x4m` can supply a physical group label. The app reports that value as supplied information. Proportions are estimated from an inferred region and only used when its geometry supports sizing. The exporter uses placement orientation for its primary folders. A tall mall display stays Vertical in a wide photo. A pair of adjacent faces on one broad advertising structure can be Horizontal even when each face is foreshortened. Run a new analysis to detect paired faces in earlier photos.

## Optional Gemini orientation review

1. Run the local analysis, then open an uncertain selected execution photo in the **Gallery**. You can mark an incorrectly sorted selection **Uncertain** using **Set orientation**.
2. Choose **Review with Gemini**. Enter your Gemini Developer API key and confirm the upload for that photo. Use a key from a free-tier project if you want to avoid API charges.
3. Review the suggestion. Apply it if the proposed orientation is right, or keep your current result. Export again to use the saved orientation.

Each review uses Gemini 3.5 Flash-Lite and sends one resized JPEG of the photo to Google. Normal analysis, campaign matching, and exporting stay on the computer. The API key is held for the app session. The free tier is subject to project quotas. A key from a paid project can incur charges, and the app cannot verify its billing tier. Google may use free-tier submissions for product improvement, so use only public or approved test photos without confidential or personal information. [Get a Gemini API key](https://ai.google.dev/gemini-api/docs/api-key) · [Pricing and quotas](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) · [Google data terms](https://aistudio.google.com/docs/terms#unpaid-services)

## Desktop screenshots

The included screenshots show an offscreen run using a public roadside photo and derived sample artwork.

- [Campaign workspace](screenshots/01-campaign-workspace.png)
- [Campaign coverage](screenshots/02-campaign-coverage.png)
- [Performance diagnostics](screenshots/03-performance.png)
- [Artwork comparison](screenshots/04-artwork-comparison.png)

## Technology and architecture

| Layer | Choice and rationale |
|---|---|
| Desktop | PySide6 Essentials supplies Qt drag and drop, a native window, a model/view gallery, and background worker threading. |
| Decode and measurements | Pillow, pillow-heif, OpenCV and NumPy handle orientation-aware decoding, small working images, sharpness/exposure measurements, perceptual hashes, and placement geometry. |
| Visual classification | Quantized CLIP ViT-B/32 ONNX encoders classify using text prompts for image type, scene, format and candidates. Text vectors are reused and crop inference is batched per image. |
| Visible objects | YOLOX-Nano ONNX uses COCO labels for visible vehicles, pedestrians and some street objects. The included provider is CPU. An existing compatible CUDA or DirectML runtime can be selected automatically; the app falls back to CPU if needed. |
| Persistence | SQLite contains a versioned analysis cache and up to 20 recent sessions. Preferences are written to JSON. Thumbnails are stored locally. |

The pipeline scans and hashes eligible input paths, checks for exact copies, reads or computes per-image measurements, finds similar frames, and decides eligibility. CLIP requires a sufficiently supported documentary execution class and a plausible localized surface before scoring. The classifier compares configurable format prompts with limited weighting for agency aliases. Numeric evidence indicates a relative model margin, expressed as a 0–100 index. Scores and format evidence gates are configurable decision rules.

Surface proposals come from contours and opposing edges. A perspective transform is used for crop scoring. See [the audit and benchmark](AUDIT_2_0.md) and [the 2.0 implementation notes](RELEASE_2_0.md). Sharpness emphasizes global detail, visibility uses placement detail and edge clipping, composition uses framing and perspective, and prominence measures placement footprint. Lighting uses placement exposure. Object overlap and presentation cues are used only when sufficient evidence is available. Contextual object detections contained almost entirely within the display region are removed to reduce false counts from printed or displayed content. The app verifies the SHA-256 of the bytes it copies and writes directly into a uniquely reserved output folder.

```text
OOH_Intelligence/
  main.py
  app/
    diagnostics.py      Local CPU and memory estimates
    duplicates.py       Indexed visual grouping and optional diversity
    feedback.py         Campaign-scoped correction database
    feedback_ui.py      Review and local import/export dialogs
    html_report.py      Standalone campaign report
    references.py       Indexed artwork retrieval and geometric verification
    analysis.py         Scoring, format classification and evidence gates
    config.py           Preferences, format definitions and file locations
    exporter.py         Export plan and verified copy workflow
    gallery.py          Lazy gallery rendering and detail preview
    imaging.py          Discovery, decoding, image hashes and placement geometry
    models.py           Offline CLIP and YOLOX inference
    pipeline.py         Batch analysis, cache use and duplicate decisions
    storage.py          SQLite and thumbnail storage
    theme.py            Light and dark styles
    ui.py               Native windows, reports, settings and processing worker
  ai_models/            Model setup instructions and local weights after setup
  assets/               Application icon
  scripts/              Model setup and local benchmark
  tests/                Policy, workflow and opt-in real-image tests
  requirements.txt
  requirements-build.txt
  install.bat
  run.bat
  setup_models.bat
  prepare_offline.bat
  build_windows.bat
  README.md
  TROUBLESHOOTING.md
  THIRD_PARTY_LICENSES.md
  VALIDATION.md
```

## Performance and validation

Run the test suite from the project directory after installation.

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe scripts\benchmark.py "C:\Campaigns\April"
```

The benchmark uses the chosen folder without exporting, and reports fresh and warm cache timings on the same files. See `VALIDATION.md` for measured results and public photo sources.

## Known limits

- CLIP and YOLOX use general-purpose pretrained models. Ambiguous execution photos may stay uncertain, and scored executions may remain **Unclassified**. Complex mockups can resemble photos. Specialized agency formats, close crops, frames with multiple billboards, and scenes with broken or occluded edges need representative validation.
- The surface is an estimate of one principal placement. Strong perspective and partial borders can skew its dimensions. Placement clarity is based on local image detail and estimated clipping. This release has no OCR-based readability check, verified branding alignment, dedicated wrinkle or LED defect detector, or complete vegetation and pole obstruction detection.
- The object detector misses small, low-light, occluded, or unusual objects and can return false detections. A visible vehicle count describes one image. It cannot establish traffic volume, impressions, reach, or actual exposure.
- HEIC decoding and other formats are limited to 65 megapixels per frame. The detail view uses an orientation-corrected preview of up to 2400 px. Export reads the original source file to copy or encode it.
- Missing CLIP weights leave type and eligibility undetermined, except for exact reference matches. Reduced mode can assess sharpness and identify duplicates. A missing YOLOX model omits object-based criteria while CLIP remains available. Settings shows detected files and the run overview reports the provider or reduced mode.
- CPU works with the supplied requirements. GPU preference selects an installed compatible ONNX Runtime execution provider and falls back to CPU when initialization fails. The GPU route needs a matching runtime and drivers, and was not verified here.
- Windows binary packaging, Windows shell integration, and classification on agency imagery require further verification.

## Improve accuracy with agency photographs

Label a representative dataset by image type, documented format, principal surface corners, visible obstructions, and reviewer quality preferences. Include lookalike mockups, artwork exports, unfamiliar formats, difficult angles, and matched day/night or busy/empty shots. Split by campaign and location so near-identical photos stay in one split. Measure false auto-exports and missed qualifying photos on held-out campaigns. Use the labels to train a dedicated placement detector, calibrate the uncertainty gate, expand agency aliases, and tune the ranking against reviewer preferences. Retain a separate group of unknown formats to test abstention. Integrations are localized in `app/models.py` and `app/analysis.py`.

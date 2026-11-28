# Troubleshooting

| Symptom | What to check |
|---|---|
| Installation cannot find Python | Run `py -3.12 --version` and check for the Windows Python launcher and x64 installation. Run `install.bat` from an existing Command Prompt so you can read the error. |
| Offline install cannot find a wheel | Run `prepare_offline.bat` on online Windows x64 with Python 3.12. Transfer the complete wheelhouse. Add `--build` when preparing for offline executable builds. |
| App closes before a window opens | Use `.venv\Scripts\python.exe main.py` from Command Prompt to see startup output. If ONNX Runtime reports missing MSVC DLLs, install the current Microsoft Visual C++ x64 redistributable from your organization's approved installer source. |
| Visual analysis reports reduced mode | Run `setup_models.bat` on a connected PC or copy the four verified files into `ai_models` next to `main.py` or the executable. Rerun the analysis after the files are in place. |
| GPU choice falls back to CPU | The pinned standard runtime is CPU. An advanced installation can replace it with a compatible GPU variant and its drivers. Avoid installing overlapping ONNX Runtime packages into one environment. The overview reports the active provider. |
| No execution photos were selected | Check **Gallery** for uncertain images, unlocalized placements and below-threshold scores. A different threshold can change decisions for scored photos. Uncertain eligibility requires better evidence. |
| Export failed | Confirm the destination is writable and has sufficient free space. Shorten the destination path if a Windows filesystem or host policy rejects long paths. If a source changed since analysis, rerun analysis. |
| Export was interrupted | The desktop worker cleans up staging when cancelled. After a forced process termination, a hidden-in-scan `.ooh-stage-*` directory can remain in the export destination. Check any timestamped output before relying on it if termination occurred during final publication. |
| Duplicate names or Arabic text | Legitimate Unicode names are retained. Output collisions add a numbered suffix. Windows device names and unsafe filename characters are sanitized. |
| Suspected bad cache | In **Settings**, clear the analysis cache and rerun. This clears preview thumbnails, so older session cards can lose their thumbnails. |
| Details for an error | See `%LOCALAPPDATA%\OOH Intelligence\application.log`. The app keeps two rotated backups. Source paths and campaign filenames can appear in the local logs, reports and cache. |

Models are never downloaded during normal use. A recent run can be reopened from **Import**. Existing run decisions stay associated with their saved results, and a renewed export verifies source hashes.


## Campaign matching and performance in 2.0

- If artwork matches remain low, verify that **Reference Artworks** contains the original creative versions in the photos. Try **Deep Analysis** on a smaller set when the display is distant, cropped, dark, or obstructed.
- A probable or uncertain match remains in the gallery for review. Changing the execution quality threshold only changes execution selection. Strict campaign verification still applies.
- **Performance** lists measured stages, file throughput and cache activity. A changed weight or quality threshold uses cached measurements where possible. The first 2.0 run needs a new verification pass for V04 measurements. Saved sessions remain accessible.
- Version 2.0.1 exports HEIC and HEIF as JPEG by default. Open a saved 2.0 analysis and export again to get compatible copies. **Original** retains exact source bytes. JPEG and PNG are encoded export copies.
- If export cannot create a directory, select a writable destination. Campaign and artwork organization settings can shorten deep output paths.
- The standard portable runtime supports CPU processing. The app can detect a compatible CUDA or DirectML provider from an appropriately configured source installation.

- **Uncertain_Orientation** means no clear vertical or horizontal placement was available. Rerun a saved analysis from an older version when a photo contains two angled faces. Variant folder names such as Landscape and Portrait are replaced by the display orientation folders.

- If a kiosk or banner was sorted using 2.0.2 or an earlier release, start a new analysis in 2.0.3. Open the photo in the gallery to review the detected surface and correct the export orientation when needed.


## Gemini review

- For the review button, open a selected execution from the gallery and use
  **Uncertain** if you need to mark an existing orientation as doubtful.
- A quota error means that the provider rejected the request for rate or usage
  limits. Check your current Google project limits. The app makes one request
  per confirmation.
- If a reviewed display is too small, blocked, or ambiguous, use **Set
  orientation** to make a local correction after inspecting the full photo.
- Create your key in a Gemini Developer API project and enter it only in the
  app's masked key field. The app uses its existing offline workflow whenever
  you run the normal analysis.

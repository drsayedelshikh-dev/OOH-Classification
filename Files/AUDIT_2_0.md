# OOH Intelligence 2.0 audit and validation

## V04 checkpoint

The previous Windows distribution is preserved under the `v04-windows-x64` Git tag. The benchmark used a separate snapshot of the corresponding Python source so development did not change the baseline.

The app uses PySide6, a background Qt worker, Pillow and OpenCV decoding, local ONNX CLIP and YOLOX sessions, and a SQLite cache. Windows settings and session history live under the current user's application data directory. The original distribution already supported local processing, pause and cancel, a gallery, EXIF orientation, strict reference verification, and source-file digest checks during export.

| Area | Baseline finding |
|---|---|
| Discovery | Recursive scan excludes existing export folders and links. Content hashing and decoding happen after discovery. |
| Decoding | The application orients and decodes one image at a time to measure an exact decoded pixel digest, then scales it down for analysis. This keeps analysis independent of filename or EXIF differences, with a full decode cost on cold runs. |
| Campaign matching | SIFT features are computed once per scene and compared against each indexed artwork using independent FLANN queries. Local correspondences and one RANSAC projective alignment per candidate establish a match. Aligned high-frequency agreement protects against logo-only matches. The baseline returns either one verified creative or no verified result. |
| Inference | CLIP and YOLOX are opened once per analysis. Opening them again is a fixed cost on subsequent runs. With supplied reference artwork, most rejected photos already avoid CLIP in V04. |
| Classification and scoring | CLIP text embeddings support format and scene classification. Current confidence describes model separation. Image sharpness, crop detail, illumination and geometric measurements are separate from the artwork gate. Scene appearance is independent of measured traffic flow. |
| Traffic and diversity | YOLOX counts visible road users and removes likely creative-content detections. Bounding-box evidence does not establish movement or real traffic volumes. Near-duplicate comparison walks prior entries. V04 preserves exact byte and pixel checks. |
| Cache | Cache writes commit per image. Threshold, weights and traffic settings were part of the analysis key, so changing a selection setting could redo feature matching and inference. Model signatures used local file properties. Past sessions were stored separately. |
| UI and export | Native work runs outside the interface thread. Some preview decoding and scaling happens while painting gallery entries. The existing exporter checks SHA-256 while copying and reserves an exclusive output directory. V04's HEIC conversion preference changed output bytes by design. |

The first pre-edit check used 24 existing unrelated roadside images and one reference. V04 processed them in **3.53 s cold** and **0.32 s warm**, with zero selected results. This small workload was used to confirm the runnable baseline before changes. The mixed benchmark below is the basis for comparison.

## Benchmark protocol

Run the same commands from a machine with the pinned dependencies and offline model assets already available. Use distinct baseline and enhanced source folders. The fixture generator takes a local copy of the public billboard photograph and builds identical labeled inputs for both versions. It varies perspective, scale, lighting, LED-like artifacts, obstruction, compression and campaign lookalikes. The footage includes digitally composited fixtures and re-encoded versions of one genuine photograph. It supports controlled comparison. Deployment accuracy requires a labeled agency dataset.

```text
python scripts/benchmark_20.py generate benchmark-input --photograph /path/to/Billboard_on_the_highway.jpg --images 100 --references 8
python scripts/benchmark_20.py run --project /path/to/V04 --fixture benchmark-input
python scripts/benchmark_20.py run --project /path/to/OOH_Intelligence --fixture benchmark-input
```

Both versions used Python 3.12, CPU ONNX inference, the same scoring weights and thresholds, and the same local model files in an x86-64 Linux container. The host advertised an AMD EPYC 9V74 and three visible logical CPUs, with a cgroup quota equivalent to two CPUs and an 8 GiB memory limit. Cold starts use an empty application cache, with the operating system file cache left enabled. Warm runs keep the same store and process. The threshold-only rerun changes 75 to 80. Peak resident memory is process high-water RSS, measured on Linux, and includes native libraries and ONNX sessions. Timed stages may overlap, so stage measurements should not be added to obtain elapsed time.

Fixture source. [Billboard on the highway, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Billboard_on_the_highway.jpg)

## Benchmark results

### Baseline stage profile

The 100-image mixed workload used eight reference artworks. Campaign matching accounted for 18.245 s of the 27.126 s cold run (67%). Vision inference accounted for 3.841 s. Matching is the primary cold optimization target. Warm performance was already fast when all inputs were unchanged. Changing only the quality threshold invalidated V04's cached analysis and consumed 24.475 s.

| V04 instrumented stage | Cold seconds | Calls |
|---|---:|---:|
| Folder discovery | 0.003 | 2 |
| Input/reference file hashing | 0.032 | 108 |
| Image decoding and pixel hashing | 0.532 | 108 |
| Reference feature extraction | 0.102 | 8 |
| Artwork matching | 18.245 | 100 |
| Model initialization | 1.030 | 1 |
| CLIP vision inference and preprocessing | 3.841 | 79 |
| CLIP text embedding, mostly memory lookups | 0.178 | 366 |
| OOH classification | 0.037 | 10 |
| YOLOX traffic/object detection | 0.487 | 10 |
| Sharpness analysis | 0.870 | 79 |
| Exposure analysis | 0.011 | 10 |
| Near-duplicate grouping | 0.011 | 79 |
| Thumbnail encoding | 0.067 | 100 |
| SQLite reads | 0.004 | 208 |
| SQLite writes | 0.332 | 108 |
| Export | 0.002 | 1 |

With 500 photos and 20 references, V04 spent 149.226 s matching artwork during the 192.175 s cold run (78%). CLIP image embeddings accounted for 22.803 s.

The V04 initial run returned 69 correct confirmed labels over 70 positive images, with 10 false confirmations over 30 negatives. All 10 false confirmations came from the altered-promotion fixture, which retained much of the layout but replaced the promotion region. The application did not export any of those images because it also applies a separate execution eligibility gate. For this diagnostic, a wrong creative label remains a recognition error even if export is subsequently blocked.

### Before and after on 100 photos and eight references

| Metric | V04 | 2.0 Balanced | Change |
|---|---:|---:|---:|
| Cold elapsed | 27.126 s | 24.928 s | 8.1% less time |
| Cold average per image | 271.3 ms | 249.3 ms | 8.1% less time |
| Cold throughput | 3.687 photos/s | 4.012 photos/s | 8.8% more throughput |
| Warm elapsed | 0.403 s | 0.099 s | 4.1× faster |
| Quality-threshold-only rerun | 24.475 s | 0.098 s | about 250× faster |
| Cold process peak RSS | 547.0 MiB | 562.8 MiB | 2.9% higher |
| Correct reference confirmations | 69 / 70 positives | 69 / 70 positives | unchanged |
| Precision of confirmed results | 87.3% (69 / 79) | 100% (69 / 69) | 12.7 points higher |
| Recall of known references | 98.6% | 98.6% | unchanged |
| False confirmations on negatives | 10 / 30 | 0 / 30 | 10 fewer |
| Unrelated photos exported | 0 | 0 | unchanged |

On this workload, the combined artwork stage took 18.245 s in V04 and 18.364 s in 2.0. The other measured savings came from fewer unnecessary quality and object operations, lower cache-write overhead, and lazy model setup. The enhancement's strict geometry and layout protection corrected all ten altered-promotion confirmations on this set. Both versions missed one small reference placement. The unchanged positive recall is based on these controlled examples only.

With the same inputs, changing the threshold produced 100 analysis-cache hits in 2.0 and needed no model initialization or inference. V04 reopened models and analyzed the set again. The new release exported eight qualifying inputs with distinct bytes and decoded pixels versus V04's one-per-artwork policy. Neither released an unrelated image. A 3–5× cold speedup was not demonstrated on this fixture.

### Before and after on 500 photos and 20 references

| Metric | V04 | 2.0 Balanced | Change |
|---|---:|---:|---:|
| Cold elapsed | 192.175 s | 135.057 s | 29.7% less time |
| Cold average per image | 384.4 ms | 270.1 ms | 29.7% less time |
| Cold throughput | 2.602 photos/s | 3.702 photos/s | 42.3% more throughput |
| Cold artwork matching | 149.226 s | 105.509 s | 29.3% less time |
| Warm elapsed | 1.170 s | 0.403 s | 2.9× faster |
| Quality-threshold-only rerun | 183.122 s | 0.400 s | about 458× faster |
| Cold process peak RSS | 592.2 MiB | 604.7 MiB | 2.1% higher |
| Correct reference confirmations | 347 / 350 positives | 350 / 350 positives | 3 more |
| Precision of confirmed results | 87.6% (347 / 396) | 100% (350 / 350) | 12.4 points higher |
| Recall of known references | 99.1% | 100% | 0.9 points higher |
| False confirmations on negatives | 49 / 150 | 0 / 150 | 49 fewer |
| Unrelated photos exported | 0 | 0 | unchanged |

The 20-reference workload benefited more from retrieval and shortlisting. In addition to matching, measured cold vision work fell from 22.803 s to 18.563 s, traffic detection from 2.439 s to 1.052 s, and cache writes from 1.676 s to 0.232 s. A warm threshold change reused all 500 analyses. The 500-image cache occupied 29.8 MB in 2.0 after the initial run. The 3–5× cold target was not demonstrated. No 1,000- or 5,000-image paired runs were run for this release.

### Qt event-loop responsiveness

The real application window ran offscreen, with normal signal delivery and progress handling while processing the same first 24 fixtures. The benchmark recorded visible-process timer intervals against a 20 ms heartbeat. The 95th-percentile interval moved from **23.75 ms to 21.62 ms**. The longest single interval moved from **457.43 ms to 113.82 ms**. These are one run per version on the test host and are distinct from physical Windows screen and input latency.

```text
python scripts/benchmark_20.py ui --project /path/to/OOH_Intelligence --fixture benchmark-input --images 24
```

## Evidence and practical limits

- Match scores summarize measured feature and alignment evidence. They are not probability estimates. A score above the verification threshold can still have a diagnostic-only result when a required check fails. Artwork identity and execution quality remain separate.
- Shortlisting avoids checking every artwork in Balanced and Fast modes when an evidence-backed shortlist is available. Deep Analysis checks additional references and performs a higher-resolution retry. Small surfaces, severe obstruction, sparse artwork, glare, and closely related promotions can still be uncertain. Recovering those cases without increasing false confirmations requires a labeled corpus.
- The current matcher focuses on local visual evidence and geometric verification. It does not depend on OCR for Arabic or English content. PDF rasterization and optional local OCR are future integrations.
- Traffic is a still-image observation using relevant detections near a projected road zone. Apparent roadside parking or density is not measured motion, flow, impression, reach or ROI. Inferred outdoor structure and display technology are approximate classifications. Physical dimensions appear only when backed by recognized file or folder labels.
- The synthetic benchmark has one genuine public photo lineage and composited variants. It does not measure deployment accuracy, agreement with human execution judgments, genuine mobile camera motion, or field-specific OOH format accuracy. It does not validate a physical Windows or GPU installation.
- Candidate retrieval, decode and reusable input feature caches could be improved further for high-megapixel HEIC inputs and multi-thousand-image folders. The next useful performance measurement uses a permanently local, anonymized agency test set with independent capture sessions and an explicit mix of JPG, HEIC and TIFF files.

# Third-party software and models

The source archive does not vendor the dependency wheels or model files. Review the original license notices supplied with the installed wheels and upstream releases when preparing a redistributed Windows bundle.

| Component | License and source |
|---|---|
| Python 3.12 | Python Software Foundation License. [Python license](https://docs.python.org/3/license.html) |
| PySide6 Essentials and Shiboken6 | LGPL-3.0-only, GPL-2.0-only or GPL-3.0-only, with individual Qt modules having their own terms. [Qt for Python licensing](https://doc.qt.io/qtforpython-6/licenses.html) |
| Pillow | MIT-CMU. [License](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| pillow-heif | BSD-3-Clause, plus bundled HEIF codec notices. [Project](https://github.com/bigcat88/pillow_heif) |
| NumPy | BSD-3-Clause and bundled library notices. [License](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| OpenCV headless wheel | Apache-2.0 for OpenCV and separate notices for wheel-bundled components. [OpenCV license](https://github.com/opencv/opencv/blob/4.11.0/LICENSE), [Wheel source](https://github.com/opencv/opencv-python) |
| ONNX Runtime | MIT and third-party notices. [License](https://github.com/microsoft/onnxruntime/blob/main/LICENSE), [Third-party notices](https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt) |
| Hugging Face Tokenizers | Apache-2.0. [License](https://github.com/huggingface/tokenizers/blob/main/LICENSE) |
| PyInstaller | GPL-2.0 with a bootloader distribution exception. [License](https://pyinstaller.org/en/stable/license.html) |
| SQLite | Public domain. [Copyright information](https://www.sqlite.org/copyright.html) |
| CLIP ViT-B/32 weights and tokenizer | The OpenAI project and Xenova conversion identify MIT terms. The setup uses the Xenova repository at revision `6b7c523703ae26e39be4b03774966f8571c7f523`. [CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE), [ONNX conversion](https://huggingface.co/Xenova/clip-vit-base-patch32) |
| YOLOX-Nano checkpoint | YOLOX release 0.1.1rc0. The project uses Apache-2.0. [Project license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE), [Checkpoint release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) |

Before distributing a binary under LGPL terms, preserve notices, provide applicable license texts and corresponding source access, and allow recipients to replace or relink LGPL components as required. The Windows builder keeps the dependency libraries separate in a one-directory bundle. The applicable upstream model cards also describe scope and limitations of use.


2.0 reuses the pinned offline CLIP and YOLOX-Nano weights listed above. SIFT, FLANN,
RANSAC and the image alignment code use the existing OpenCV wheel. The desktop,
feedback storage, HTML reports and profiling add no dependencies. The public
benchmark photo is documented in AUDIT_2_0.md. Benchmark fixtures are generated locally.

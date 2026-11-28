"""Local ONNX inference. No network client is used by the application."""
import logging
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .config import MODELS

TYPE_GROUPS = [
    ["a photo of a roadside advertising billboard", "a photograph of an outdoor advertising billboard",
     "a photo of an installed ad in a real street", "a photo of an installed advertisement in a public building",
     "a photo of an advertisement on a digital screen in a real public place"],
    ["a graphic design poster with no photographic background", "an advertising artwork file"],
    ["a digital rendering of a billboard mock-up", "a digitally inserted fake billboard"],
    ["a photo without an advertisement", "an ordinary street photo", "a photo of the back of an empty billboard"],
]
TYPE_PROMPTS = [prompt for group in TYPE_GROUPS for prompt in group]
REGION_PROMPTS = [
    "a billboard showing an advertisement with text or product imagery",
    "a crop without an ad, showing background, a window, bare wall or the back of a billboard",
]
SCENE_PROMPTS = [
    "a roadside or highway scene with roadway visible",
    "a pedestrian streetscape or public plaza",
    "an indoor shopping mall airport or transit concourse",
    "a close-up with no visible surrounding context",
]
LIGHT_PROMPTS = ["an outdoor photograph taken in daylight", "an outdoor photograph taken at night",
                 "an indoor photograph under artificial lighting"]
LABELS = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
          9: "traffic light", 11: "stop sign"}
VEHICLES = {"car", "motorcycle", "bus", "truck"}
CLIP_MEAN = np.float32([.48145466, .4578275, .40821073])
CLIP_STD = np.float32([.26862954, .26130258, .27577711])


@lru_cache(maxsize=4)
def detector_grid(width, height):
    grids, strides = [], []
    for step in (8, 16, 32):
        x, y = np.meshgrid(np.arange(width//step), np.arange(height//step))
        grids.append(np.stack((x, y), -1).reshape(-1, 2))
        strides.extend([step] * x.size)
    return np.asarray(np.concatenate(grids), dtype=np.float32), np.asarray(strides, dtype=np.float32)[:, None]


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def evidence(values, threshold, gap=.012):
    """A policy gate over raw cosine ranking, never a probability."""
    order = np.argsort(values)
    best = int(order[-1])
    separation = float(values[best] - values[order[-2]]) if len(order) > 1 else 1.
    strength = round(100 * float(np.clip(separation / .075, 0, 1)))
    return best, strength, bool(separation >= gap and values[best] >= threshold)


class Models:
    def __init__(self, gpu=False, folder=MODELS, *, workers=0, memory="Auto"):
        self.notes = []
        self.provider = None
        self.available_accelerators = []
        self.vision = self.text = self.detector = self.tokenizer = None
        self.vectors = {}
        try:
            import onnxruntime as ort
        except ImportError:
            self.notes.append("ONNX Runtime is unavailable. Reduced mode.")
            return
        providers = ["CPUExecutionProvider"]
        self.available_accelerators = [name for name in ort.get_available_providers()
                                       if name in ("CUDAExecutionProvider", "DmlExecutionProvider")]
        if gpu:
            for provider in ("CUDAExecutionProvider", "DmlExecutionProvider"):
                if provider in self.available_accelerators:
                    providers.insert(0, provider)
                    break
            else:
                self.notes.append("Requested GPU provider unavailable. Using CPU.")
        options = ort.SessionOptions()
        cores = os.cpu_count() or 1
        options.intra_op_num_threads = min(8, cores, workers or 4)
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.enable_cpu_mem_arena = memory != "Low"
        if "DmlExecutionProvider" in providers:
            options.enable_mem_pattern = False

        def session(path):
            if not path.is_file():
                raise FileNotFoundError(path.name)
            obj = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            if obj.get_providers()[0] != providers[0] and "GPU initialization failed. Using CPU." not in self.notes:
                self.notes.append("GPU initialization failed. Using CPU.")
            return obj

        try:
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            self.tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
            self.tokenizer.enable_truncation(max_length=77)
            self.text = session(folder / "text_model.onnx")
            self.vision = session(folder / "vision_model.onnx")
            self.provider = self.vision.get_providers()[0]
            self.text_inputs = tuple(p.name for p in self.text.get_inputs())
            self.notes.append("CLIP visual analysis on " + self.provider)
        except Exception:
            self.vision = self.text = None
            logging.info("CLIP unavailable", exc_info=True)
            self.notes.append("CLIP unavailable. Reduced mode measures image quality and finds duplicates. Eligibility is undetermined.")
        try:
            self.detector = session(folder / "yolox_nano.onnx")
            input_node = self.detector.get_inputs()[0]
            self.detector_input = input_node.name
            self.detector_h, self.detector_w = input_node.shape[-2:]
            self.notes.append("YOLOX context detection on " + self.detector.get_providers()[0])
        except Exception:
            self.detector = None
            logging.info("YOLOX unavailable", exc_info=True)
            self.notes.append("YOLOX unavailable. Object-based criteria will be omitted.")

    def texts(self, prompts):
        key = tuple(prompts)
        if key not in self.vectors:
            tokens = self.tokenizer.encode_batch(prompts)
            fields = {"input_ids": [t.ids for t in tokens],
                      "attention_mask": [t.attention_mask for t in tokens],
                      "position_ids": [list(range(len(t.ids))) for t in tokens]}
            inputs = {name: np.asarray(fields[name], dtype=np.int64) for name in self.text_inputs}
            self.vectors[key] = unit(self.text.run(["text_embeds"], inputs)[0])
        return self.vectors[key]

    def images(self, images):
        # Letterbox instead of center cropping, preserving off-center placements.
        pixels = np.empty((len(images), 3, 224, 224), dtype=np.float32)
        for i, image in enumerate(images):
            tile = Image.new("RGB", (224, 224), (123, 117, 104))
            scale = min(1., 224/max(image.size))
            size = tuple(max(1, round(dimension*scale)) for dimension in image.size)
            contained = image if size == image.size else image.resize(size, Image.Resampling.BICUBIC, reducing_gap=2.)
            tile.paste(contained, ((224-contained.width)//2, (224-contained.height)//2))
            values = (np.asarray(tile, dtype=np.float32) / 255 - CLIP_MEAN) / CLIP_STD
            pixels[i] = values.transpose(2, 0, 1)
        return unit(self.vision.run(["image_embeds"], {"pixel_values": pixels})[0])

    def objects(self, image):
        if self.detector is None:
            return None
        source = np.asarray(image)[:, :, ::-1]
        h, w = source.shape[:2]
        ih, iw = self.detector_h, self.detector_w
        scale = min(ih/h, iw/w)
        canvas = np.full((ih, iw, 3), 114, np.uint8)
        scaled_w, scaled_h = max(1, int(w*scale)), max(1, int(h*scale))
        canvas[:scaled_h, :scaled_w] = cv2.resize(source, (scaled_w, scaled_h))
        predictions = self.detector.run(None, {
            self.detector_input: np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        })[0][0].copy()
        grid, stride = detector_grid(iw, ih)
        predictions[:, :2] = (predictions[:, :2] + grid) * stride
        predictions[:, 2:4] = np.exp(np.clip(predictions[:, 2:4], -12, 12)) * stride
        boxes = np.column_stack((predictions[:, :2] - predictions[:, 2:4]/2, predictions[:, 2:4])) / scale
        scores = predictions[:, 4:5] * predictions[:, 5:]
        classes = scores.argmax(axis=1)
        detected = []
        for label, name in LABELS.items():
            ids = np.flatnonzero((classes == label) & (scores[:, label] >= .35))
            if not len(ids):
                continue
            selected = cv2.dnn.NMSBoxes(boxes[ids].tolist(), scores[ids, label].tolist(), .35, .45)
            for index in np.asarray(selected).ravel():
                i = ids[index]
                x, y, bw, bh = boxes[i]
                box = np.clip([x/w, y/h, (x+bw)/w, (y+bh)/h], 0, 1).tolist()
                if box[2] > box[0] and box[3] > box[1]:
                    detected.append({"name": name, "strength": round(float(scores[i, label]), 3), "box": box})
        return detected

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "indian_number_plate_recognition.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(text).strip() + "\n",
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(text).strip() + "\n",
    }


def split_code_source(source: str, markers: list[str]) -> list[dict]:
    source = source if source.endswith("\n") else source + "\n"
    boundaries = []
    for marker in markers:
        idx = source.find(marker)
        if idx > 0:
            boundaries.append(idx)
    boundaries = sorted(set(boundaries))
    if not boundaries:
        return [code(source)]
    chunks = []
    starts = [0] + boundaries
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(source)
        chunk = source[start:end].strip("\n")
        if chunk:
            chunks.append(code(chunk))
    return chunks


def expand_large_cells(cells: list[dict]) -> list[dict]:
    split_specs = [
        (
            "import json",
            [
                "def query_nvidia_smi",
                "gpu_report = query_nvidia_smi",
            ],
        ),
        (
            "import hashlib",
            [
                "RAW_DATASET_DIR = PROJECT_ROOT / \"dataset\"",
                "def clean_plate_text",
                "def levenshtein_distance",
                "class ImagePreprocessor",
                "class CVPreprocessor",
                "class MetricsCalculator",
            ],
        ),
        (
            "def parse_real_annotations",
            [
                "def collect_background_images",
                "def generate_indian_plate_text",
                "def build_master_dataframe",
                "master_df = build_master_dataframe",
            ],
        ),
        (
            "def generate_indian_plate_text",
            [
                "def resolve_font",
                "def create_plate_patch",
                "def compose_synthetic_scene",
            ],
        ),
        (
            "class PositionalEncoding",
            [
                "class PlateTransformerDecoder",
                "class NumberPlateRecognizer",
                "model = NumberPlateRecognizer",
            ],
        ),
        (
            "class CharacterAccuracyMetric",
            [
                "def run_epoch",
                "def maybe_unfreeze_backbone",
                "MAX_EPOCHS = 100",
                "for epoch in range(1, MAX_EPOCHS + 1):",
            ],
        ),
        (
            "class RealTimeInferencePipeline",
            [
                "class SimpleVehicleTracker",
                "inference_pipeline = RealTimeInferencePipeline",
            ],
        ),
        (
            "def detect_duplicate_plates",
            [
                "def hash_duplicate_plates",
                "def map_plate_to_zone",
                "duplicate_df = detect_duplicate_plates",
            ],
        ),
        (
            "def save_model_h5",
            [
                "def load_model_h5",
                "h5_model_path = MODELS_DIR / \"number_plate_recognizer.h5\"",
                "reloaded_model = NumberPlateRecognizer",
            ],
        ),
        (
            "def profile_inference",
            [
                "inference_profile = profile_inference",
                "final_report = {",
                "print(json.dumps(final_report, indent=2, default=str))",
            ],
        ),
    ]

    expanded = []
    for cell in cells:
        if cell["cell_type"] != "code":
            expanded.append(cell)
            continue
        source = cell["source"]
        split_done = False
        for needle, markers in split_specs:
            if needle in source:
                expanded.extend(split_code_source(source, markers))
                split_done = True
                break
        if not split_done:
            expanded.append(cell)
    if len(expanded) != len(cells):
        return expand_large_cells(expanded)
    return expanded


cells = [
    md(
        """
        # Indian Number Plate Recognition System

        This notebook implements the full FA-2 case study pipeline in the requested order:

        1. GPU setup and verification
        2. Dependency verification
        3. Project utilities
        4. Data handling and loading
        5. CV preprocessing
        6. CNN + Transformer model definition
        7. Training
        8. Evaluation
        9. Post-processing and analytics
        10. Real-time inference and tracking
        11. Export and serialization
        12. Final report and profiling

        ## Important runtime note

        This project is designed for the local `.venv-gpu` environment created in this workspace.

        On **native Windows**, TensorFlow **2.11 and later** do **not** support CUDA GPU execution. In this machine, TensorFlow is installed and verified, but the training backend uses **PyTorch CUDA** so the RTX 4050 is still used for training and inference.

        Official references:

        - [TensorFlow Windows GPU note](https://www.tensorflow.org/install/gpu)
        - [TensorFlow source build guide for Windows](https://www.tensorflow.org/install/source_windows)
        - [PyTorch local install guide](https://pytorch.org/get-started/locally/)
        """
    ),
    md(
        """
        ## 1. GPU Setup & Verification

        This cell is intentionally first. It verifies CUDA visibility, sets memory-friendly defaults, reports device specs, and fails fast if PyTorch cannot see the NVIDIA GPU.
        """
    ),
    code(
        r'''
        import json
        import os
        import platform
        import re
        import subprocess
        import sys
        from pathlib import Path

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

        import tensorflow as tf
        import torch

        PROJECT_ROOT = Path.cwd()
        ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
        OUTPUTS_DIR = PROJECT_ROOT / "outputs"
        MODELS_DIR = PROJECT_ROOT / "models"
        LOGS_DIR = PROJECT_ROOT / "logs"

        for folder in [ARTIFACTS_DIR, OUTPUTS_DIR, MODELS_DIR, LOGS_DIR]:
            folder.mkdir(parents=True, exist_ok=True)

        def query_nvidia_smi() -> dict:
            """Return GPU details from nvidia-smi when available."""
            try:
                command = [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ]
                raw = subprocess.check_output(command, text=True).strip().splitlines()[0]
                name, memory_mb, driver = [part.strip() for part in raw.split(",")]
                version_block = subprocess.check_output(["nvidia-smi"], text=True)
                cuda_match = re.search(r"CUDA Version:\s*([0-9.]+)", version_block)
                return {
                    "gpu_name": name,
                    "vram_mb": int(float(memory_mb)),
                    "driver_version": driver,
                    "cuda_version": cuda_match.group(1) if cuda_match else "unknown",
                }
            except Exception as exc:
                return {
                    "gpu_name": "unknown",
                    "vram_mb": -1,
                    "driver_version": f"unavailable ({exc})",
                    "cuda_version": "unknown",
                }

        gpu_report = query_nvidia_smi()
        TF_GPU_DEVICES = tf.config.list_physical_devices("GPU")
        TF_GPU_AVAILABLE = bool(TF_GPU_DEVICES)

        if TF_GPU_AVAILABLE:
            for gpu in TF_GPU_DEVICES:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except Exception as exc:
                    print(f"[TensorFlow] Memory growth warning for {gpu}: {exc}")

        TORCH_GPU_AVAILABLE = torch.cuda.is_available()
        if not TORCH_GPU_AVAILABLE:
            raise RuntimeError(
                "No CUDA GPU detected by PyTorch. "
                "Install the CUDA-enabled torch wheel and verify `nvidia-smi`. "
                "On native Windows, TensorFlow>=2.11 is CPU-only, so PyTorch CUDA is the required GPU path here."
            )

        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision("high")
        DEVICE = torch.device("cuda")
        AMP_ENABLED = True
        TORCH_GPU_NAME = torch.cuda.get_device_name(0)
        TORCH_VRAM_GB = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        TORCH_CUDA_VERSION = torch.version.cuda
        CUDNN_VERSION = torch.backends.cudnn.version()
        WINDOWS_NATIVE_TF_GPU_NOTE = (
            platform.system() == "Windows"
            and not TF_GPU_AVAILABLE
            and not tf.test.is_built_with_cuda()
        )

        gpu_summary = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "gpu_name": TORCH_GPU_NAME,
            "gpu_vram_gb": TORCH_VRAM_GB,
            "driver_cuda": gpu_report["cuda_version"],
            "torch_cuda": TORCH_CUDA_VERSION,
            "torch_cudnn": CUDNN_VERSION,
            "tensorflow_version": tf.__version__,
            "tensorflow_gpu_devices": [str(device) for device in TF_GPU_DEVICES],
            "torch_device_count": torch.cuda.device_count(),
            "mixed_precision": "torch.cuda.amp + float32 high matmul",
            "tf_native_windows_gpu_unavailable": WINDOWS_NATIVE_TF_GPU_NOTE,
        }

        print(json.dumps(gpu_summary, indent=2))
        if WINDOWS_NATIVE_TF_GPU_NOTE:
            print(
                "[Info] TensorFlow is installed but GPU support is unavailable on native Windows for TF>=2.11. "
                "Training in this notebook uses PyTorch CUDA on the RTX 4050."
            )
        print(f"GPU Ready for Training | {TORCH_GPU_NAME} | {TORCH_VRAM_GB} GB VRAM | CUDA {TORCH_CUDA_VERSION}")
        '''
    ),
    md(
        """
        ## 2. Install Dependencies & Import All Libraries

        The environment for this project should already be prepared. This cell verifies every required package, prints the imported version, and installs only if something is missing.
        """
    ),
    code(
        r'''
        import importlib
        import subprocess
        from packaging import version

        REQUIRED_PACKAGES = [
            ("tensorflow", "tensorflow>=2.13"),
            ("torch", "torch>=2.0"),
            ("torchvision", "torchvision"),
            ("pytorch_lightning", "pytorch-lightning"),
            ("cv2", "opencv-python==4.8.0.76"),
            ("skimage", "scikit-image>=0.21"),
            ("PIL", "pillow>=10.0"),
            ("scipy", "scipy>=1.10"),
            ("numpy", "numpy>=1.24"),
            ("pandas", "pandas>=2.0"),
            ("sklearn", "scikit-learn>=1.3"),
            ("albumentations", "albumentations>=1.3"),
            ("einops", "einops>=0.7"),
            ("timm", "timm>=0.9"),
            ("matplotlib", "matplotlib>=3.8"),
            ("seaborn", "seaborn>=0.13"),
            ("tqdm", "tqdm"),
            ("wandb", "wandb"),
            ("requests", "requests"),
            ("fastapi", "fastapi>=0.104"),
            ("uvicorn", "uvicorn"),
            ("pydantic", "pydantic"),
            ("ipywidgets", "ipywidgets"),
            ("jupyter", "jupyter"),
        ]

        def ensure_import(module_name: str, pip_spec: str):
            """Import a module or install it if missing."""
            try:
                module = importlib.import_module(module_name)
            except Exception:
                print(f"[Install] {pip_spec}")
                subprocess.check_call([sys.executable, "-m", "pip", "install", pip_spec])
                module = importlib.import_module(module_name)
            return module

        imported_versions = {}
        for module_name, pip_spec in REQUIRED_PACKAGES:
            module = ensure_import(module_name, pip_spec)
            imported_versions[pip_spec] = getattr(module, "__version__", "unknown")
            print(f"{module_name}: {imported_versions[pip_spec]}")

        print("[Dependency Check] All required imports succeeded.")
        '''
    ),
    md(
        """
        ## 3. Project Structure & Utilities

        These utilities cover:

        - image preprocessing and augmentation
        - classical CV plate localization
        - dataset encoding
        - metrics
        - visualization helpers
        """
    ),
    code(
        r'''
        import hashlib
        import math
        import random
        import shutil
        import string
        import time
        import warnings
        import xml.etree.ElementTree as ET
        from collections import Counter, OrderedDict
        from dataclasses import dataclass
        from datetime import datetime
        from typing import Dict, Iterable, List, Optional, Tuple

        import albumentations as A
        import cv2
        import h5py
        import imageio.v2 as imageio
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from PIL import Image, ImageDraw, ImageFilter, ImageFont
        from sklearn.model_selection import train_test_split
        from torch import nn
        from torch.cuda.amp import GradScaler, autocast
        from torch.utils.data import DataLoader, Dataset
        from torch.utils.tensorboard import SummaryWriter
        from torchvision import models
        from torchvision.models import EfficientNet_B2_Weights
        from tqdm.auto import tqdm

        warnings.filterwarnings("ignore")
        sns.set_theme(style="whitegrid")

        RANDOM_SEED = 42
        random.seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        torch.manual_seed(RANDOM_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(RANDOM_SEED)

        RAW_DATASET_DIR = PROJECT_ROOT / "dataset"
        GENERATED_DATA_DIR = ARTIFACTS_DIR / "generated"
        SPLIT_DATA_DIR = ARTIFACTS_DIR / "splits"
        METADATA_DIR = ARTIFACTS_DIR / "metadata"
        GENERATED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        SPLIT_DATA_DIR.mkdir(parents=True, exist_ok=True)
        METADATA_DIR.mkdir(parents=True, exist_ok=True)

        PLATE_MAX_LENGTH = 10
        IMAGE_SIZE = 224
        BATCH_SIZE = 32
        SYNTHETIC_TARGET_COUNT = 700

        VOCAB = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ ")
        assert len(VOCAB) == 37
        CHAR_TO_IDX = {char: idx for idx, char in enumerate(VOCAB)}
        IDX_TO_CHAR = {idx: char for char, idx in CHAR_TO_IDX.items()}
        PAD_CHAR = " "
        PAD_IDX = CHAR_TO_IDX[PAD_CHAR]
        IMGNET_MEAN = [0.485, 0.456, 0.406]
        IMGNET_STD = [0.229, 0.224, 0.225]
        INDIAN_STATES = [
            "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DL", "DN", "GA", "GJ",
            "HP", "HR", "JH", "JK", "KA", "KL", "LA", "MH", "ML", "MN", "MP", "MZ",
            "NL", "OD", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB",
        ]

        def clean_plate_text(text: str) -> str:
            """Normalize plate strings to uppercase alphanumeric format with max length 10."""
            cleaned = "".join(ch for ch in text.upper() if ch.isalnum())
            return cleaned[:PLATE_MAX_LENGTH]

        def encode_plate_text(text: str) -> Tuple[List[int], List[int]]:
            """Create teacher-forcing decoder input and target token arrays."""
            cleaned = clean_plate_text(text)
            tokens = [CHAR_TO_IDX.get(ch, PAD_IDX) for ch in cleaned]
            tokens = tokens[:PLATE_MAX_LENGTH]
            targets = tokens + [PAD_IDX] * (PLATE_MAX_LENGTH - len(tokens))
            decoder_input = [PAD_IDX] + targets[:-1]
            return decoder_input, targets

        def decode_plate_tokens(tokens: Iterable[int]) -> str:
            """Decode fixed-length token ids into a stripped plate string."""
            decoded = "".join(IDX_TO_CHAR.get(int(token), PAD_CHAR) for token in tokens)
            return decoded.replace(PAD_CHAR, "").strip()

        def levenshtein_distance(a: str, b: str) -> int:
            """Compute Levenshtein edit distance between two plate strings."""
            if a == b:
                return 0
            if not a:
                return len(b)
            if not b:
                return len(a)
            previous = list(range(len(b) + 1))
            for i, ca in enumerate(a, start=1):
                current = [i]
                for j, cb in enumerate(b, start=1):
                    insert_cost = current[j - 1] + 1
                    delete_cost = previous[j] + 1
                    replace_cost = previous[j - 1] + (ca != cb)
                    current.append(min(insert_cost, delete_cost, replace_cost))
                previous = current
            return previous[-1]

        @dataclass
        class PlateSample:
            """Container for dataset samples."""
            image_path: str
            plate_text: str
            source: str
            bbox_xmin: Optional[int] = None
            bbox_ymin: Optional[int] = None
            bbox_xmax: Optional[int] = None
            bbox_ymax: Optional[int] = None

        class ImagePreprocessor:
            """Resize, normalize, and augment plate images."""

            def __init__(self, image_size: int = 224):
                self.image_size = image_size
                self.train_aug = A.Compose(
                    [
                        A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.7),
                        A.GaussianBlur(blur_limit=(3, 5), p=0.35),
                        A.RandomBrightnessContrast(
                            brightness_limit=0.2,
                            contrast_limit=0.15,
                            p=0.6,
                        ),
                        A.Perspective(scale=(0.05, 0.1), keep_size=True, p=0.5),
                        A.HorizontalFlip(p=0.3),
                    ]
                )

            def resize_with_padding(self, image: np.ndarray) -> np.ndarray:
                """Resize image while preserving aspect ratio using zero padding."""
                h, w = image.shape[:2]
                scale = min(self.image_size / max(h, 1), self.image_size / max(w, 1))
                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))
                resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                canvas = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
                y_offset = (self.image_size - new_h) // 2
                x_offset = (self.image_size - new_w) // 2
                canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
                return canvas

            def normalize(self, image: np.ndarray) -> np.ndarray:
                """Normalize image using ImageNet statistics."""
                image = image.astype(np.float32) / 255.0
                image = (image - np.array(IMGNET_MEAN, dtype=np.float32)) / np.array(IMGNET_STD, dtype=np.float32)
                return image

            def denormalize(self, image: np.ndarray) -> np.ndarray:
                """Convert normalized tensor-like image back to uint8 RGB."""
                image = image * np.array(IMGNET_STD, dtype=np.float32) + np.array(IMGNET_MEAN, dtype=np.float32)
                image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
                return image

            def __call__(self, image: np.ndarray, training: bool = False) -> np.ndarray:
                """Apply resize, optional augmentation, and normalization."""
                image = self.resize_with_padding(image)
                if training:
                    image = self.train_aug(image=image)["image"]
                return self.normalize(image)

        class CVPreprocessor:
            """Classical CV-based plate localization using segmentation and corners."""

            def __init__(self):
                self.min_area = 400
                self.max_regions = 10

            def otsu_segmentation(self, image: np.ndarray) -> np.ndarray:
                """Segment bright plate-like areas using Otsu thresholding."""
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                _, thresh = cv2.threshold(
                    blur,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                )
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
                morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
                morphed = cv2.morphologyEx(morphed, cv2.MORPH_OPEN, kernel, iterations=1)
                return morphed

            def region_growing(self, gray: np.ndarray, seed_point: Tuple[int, int]) -> np.ndarray:
                """Grow a region from a seed point using flood fill."""
                flood = gray.copy()
                mask = np.zeros((gray.shape[0] + 2, gray.shape[1] + 2), dtype=np.uint8)
                cv2.floodFill(flood, mask, seedPoint=seed_point, newVal=255, loDiff=20, upDiff=20)
                region = (flood == 255).astype(np.uint8) * 255
                return region

            def canny_edges(self, image: np.ndarray) -> np.ndarray:
                """Compute the edge map for contour extraction."""
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                return cv2.Canny(gray, 80, 180)

            def contour_candidates(self, mask: np.ndarray) -> List[np.ndarray]:
                """Return filtered external contours."""
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                filtered = []
                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    area = w * h
                    aspect_ratio = w / max(h, 1)
                    if area < self.min_area:
                        continue
                    if 1.8 <= aspect_ratio <= 6.5:
                        filtered.append(contour)
                filtered = sorted(filtered, key=cv2.contourArea, reverse=True)[: self.max_regions]
                return filtered

            def harris_corners(self, image: np.ndarray) -> np.ndarray:
                """Compute Harris corner response map."""
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
                return cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)

            def extract_roi(self, image: np.ndarray, contour: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                """Crop a plate candidate and return the crop with contour box."""
                rect = cv2.minAreaRect(contour)
                box = cv2.boxPoints(rect).astype(np.int32)
                x, y, w, h = cv2.boundingRect(box)
                x = max(x, 0)
                y = max(y, 0)
                roi = image[y:y + h, x:x + w]
                return roi, box

            def approximate_quadrilateral(self, contour: np.ndarray) -> np.ndarray:
                """Approximate a contour to a quadrilateral when possible."""
                peri = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
                if len(approx) >= 4:
                    return approx.reshape(-1, 2)
                rect = cv2.boxPoints(cv2.minAreaRect(contour))
                return rect.astype(np.int32)

            def perspective_correct(self, image: np.ndarray, quad: np.ndarray) -> np.ndarray:
                """Apply perspective correction using a quadrilateral plate boundary."""
                quad = quad.astype(np.float32)
                rect = np.zeros((4, 2), dtype=np.float32)
                s = quad.sum(axis=1)
                diff = np.diff(quad, axis=1)
                rect[0] = quad[np.argmin(s)]
                rect[2] = quad[np.argmax(s)]
                rect[1] = quad[np.argmin(diff)]
                rect[3] = quad[np.argmax(diff)]
                width_a = np.linalg.norm(rect[2] - rect[3])
                width_b = np.linalg.norm(rect[1] - rect[0])
                height_a = np.linalg.norm(rect[1] - rect[2])
                height_b = np.linalg.norm(rect[0] - rect[3])
                max_w = max(int(width_a), int(width_b), 1)
                max_h = max(int(height_a), int(height_b), 1)
                dst = np.array(
                    [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
                    dtype=np.float32,
                )
                matrix = cv2.getPerspectiveTransform(rect, dst)
                return cv2.warpPerspective(image, matrix, (max_w, max_h))

            def find_plate_region(self, image: np.ndarray) -> Dict[str, np.ndarray]:
                """Return intermediate maps and the best plate region if found."""
                binary = self.otsu_segmentation(image)
                edges = self.canny_edges(image)
                combined = cv2.bitwise_or(binary, edges)
                contours = self.contour_candidates(combined)
                harris = self.harris_corners(image)
                best_roi = None
                best_box = None
                best_score = -1.0

                for contour in contours:
                    quad = self.approximate_quadrilateral(contour)
                    roi, box = self.extract_roi(image, contour)
                    if roi.size == 0:
                        continue
                    roi_harris = cv2.normalize(
                        harris[
                            max(0, np.min(box[:, 1])): min(image.shape[0], np.max(box[:, 1])),
                            max(0, np.min(box[:, 0])): min(image.shape[1], np.max(box[:, 0])),
                        ],
                        None,
                        0,
                        1,
                        cv2.NORM_MINMAX,
                    )
                    corner_score = float(roi_harris.mean()) if roi_harris.size else 0.0
                    aspect_ratio = roi.shape[1] / max(roi.shape[0], 1)
                    score = corner_score + min(aspect_ratio, 6.0)
                    if score > best_score:
                        best_score = score
                        best_roi = self.perspective_correct(image, quad)
                        best_box = box

                return {
                    "binary": binary,
                    "edges": edges,
                    "corners": harris,
                    "box": best_box,
                    "roi": best_roi,
                }

        class MetricsCalculator:
            """Utility class for sequence-level evaluation metrics."""

            @staticmethod
            def character_accuracy(predicted: str, target: str) -> float:
                """Return character-wise accuracy with padding-aware alignment."""
                max_len = max(len(predicted), len(target), 1)
                predicted = predicted.ljust(max_len)
                target = target.ljust(max_len)
                matches = sum(p == t for p, t in zip(predicted, target))
                return matches / max_len

            @staticmethod
            def plate_accuracy(predicted: str, target: str) -> float:
                """Return 1.0 when the full plate matches, else 0.0."""
                return float(predicted == target)

            @staticmethod
            def edit_distance(predicted: str, target: str) -> int:
                """Return Levenshtein distance."""
                return levenshtein_distance(predicted, target)

        class VisualizationUtils:
            """Plot helper methods for samples, augmentations, CV steps, and predictions."""

            @staticmethod
            def show_images(images: List[np.ndarray], titles: List[str], cols: int = 3, figsize=(16, 10)):
                """Display a list of images with titles."""
                rows = math.ceil(len(images) / cols)
                plt.figure(figsize=figsize)
                for idx, (image, title) in enumerate(zip(images, titles), start=1):
                    plt.subplot(rows, cols, idx)
                    if image.ndim == 2:
                        plt.imshow(image, cmap="gray")
                    else:
                        plt.imshow(image)
                    plt.title(title)
                    plt.axis("off")
                plt.tight_layout()
                plt.show()
        '''
    ),
    code(
        r'''
        class PlateDataset(Dataset):
            """PyTorch dataset that applies CV plate extraction before augmentation."""

            def __init__(
                self,
                dataframe: pd.DataFrame,
                image_preprocessor: ImagePreprocessor,
                cv_preprocessor: CVPreprocessor,
                training: bool = False,
            ):
                self.dataframe = dataframe.reset_index(drop=True)
                self.image_preprocessor = image_preprocessor
                self.cv_preprocessor = cv_preprocessor
                self.training = training

            def _fallback_bbox_crop(self, image: np.ndarray, row: pd.Series) -> np.ndarray:
                """Use annotation box as a fallback when CV localization fails."""
                coords = [row.get("bbox_xmin"), row.get("bbox_ymin"), row.get("bbox_xmax"), row.get("bbox_ymax")]
                if any(pd.isna(value) for value in coords):
                    return image
                xmin, ymin, xmax, ymax = map(int, coords)
                xmin = max(0, xmin)
                ymin = max(0, ymin)
                xmax = min(image.shape[1], xmax)
                ymax = min(image.shape[0], ymax)
                crop = image[ymin:ymax, xmin:xmax]
                return crop if crop.size else image

            def __len__(self) -> int:
                """Return dataset size."""
                return len(self.dataframe)

            def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
                """Load an image, extract ROI, normalize it, and encode the target text."""
                row = self.dataframe.iloc[index]
                image = np.array(Image.open(row["image_path"]).convert("RGB"))
                cv_result = self.cv_preprocessor.find_plate_region(image)
                roi = cv_result["roi"]
                if roi is None or roi.size == 0:
                    roi = self._fallback_bbox_crop(image, row)
                normalized = self.image_preprocessor(roi, training=self.training)
                decoder_input, targets = encode_plate_text(row["plate_text"])
                return {
                    "image": torch.tensor(normalized.transpose(2, 0, 1), dtype=torch.float32),
                    "decoder_input": torch.tensor(decoder_input, dtype=torch.long),
                    "targets": torch.tensor(targets, dtype=torch.long),
                    "plate_text": row["plate_text"],
                    "image_path": row["image_path"],
                }
        '''
    ),
    md(
        """
        ## 4. Data Handling & Loading

        We use the local real dataset first, then generate synthetic Indian plate scenes until the dataset reaches the target size.
        """
    ),
    code(
        r'''
        def parse_real_annotations(dataset_dir: Path) -> pd.DataFrame:
            """Parse XML annotations into a clean dataframe of real labeled samples."""
            records = []
            for xml_path in sorted(dataset_dir.rglob("*.xml")):
                try:
                    tree = ET.parse(xml_path)
                    root = tree.getroot()
                    filename = root.findtext("filename", default="").strip()
                    plate_text = clean_plate_text(root.findtext("./object/name", default=""))
                    image_path = xml_path.with_name(filename)
                    bbox_node = root.find("./object/bndbox")
                    if not image_path.exists() or not plate_text:
                        continue
                    bbox = {
                        "bbox_xmin": int(float(bbox_node.findtext("xmin", default="0"))) if bbox_node is not None else np.nan,
                        "bbox_ymin": int(float(bbox_node.findtext("ymin", default="0"))) if bbox_node is not None else np.nan,
                        "bbox_xmax": int(float(bbox_node.findtext("xmax", default="0"))) if bbox_node is not None else np.nan,
                        "bbox_ymax": int(float(bbox_node.findtext("ymax", default="0"))) if bbox_node is not None else np.nan,
                    }
                    records.append(
                        {
                            "image_path": str(image_path),
                            "plate_text": plate_text,
                            "source": "real",
                            **bbox,
                        }
                    )
                except Exception as exc:
                    print(f"[XML Skip] {xml_path.name}: {exc}")
            real_df = pd.DataFrame(records).drop_duplicates(subset=["image_path", "plate_text"])
            print(f"[Data] Real labeled samples: {len(real_df)}")
            return real_df

        def collect_background_images(dataset_dir: Path, real_df: pd.DataFrame) -> List[Path]:
            """Collect unlabeled images that can be used as synthetic backgrounds."""
            real_paths = {Path(path).resolve() for path in real_df["image_path"].tolist()}
            all_images = [
                path for path in dataset_dir.rglob("*")
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
            backgrounds = [path for path in all_images if path.resolve() not in real_paths]
            print(f"[Data] Background image pool: {len(backgrounds)}")
            return backgrounds

        def generate_indian_plate_text() -> str:
            """Generate a synthetic Indian vehicle registration string."""
            state = random.choice(INDIAN_STATES)
            district = f"{random.randint(1, 99):02d}"
            series_len = random.choice([1, 2])
            series = "".join(random.choices(string.ascii_uppercase, k=series_len))
            suffix = f"{random.randint(0, 9999):04d}"
            plate = f"{state}{district}{series}{suffix}"
            return clean_plate_text(plate)

        def resolve_font(font_size: int) -> ImageFont.FreeTypeFont:
            """Load a bold Windows font when possible, otherwise fall back to the default PIL font."""
            font_candidates = [
                Path(r"C:\Windows\Fonts\arialbd.ttf"),
                Path(r"C:\Windows\Fonts\bahnschrift.ttf"),
                Path(r"C:\Windows\Fonts\segoeuib.ttf"),
            ]
            for candidate in font_candidates:
                if candidate.exists():
                    return ImageFont.truetype(str(candidate), size=font_size)
            return ImageFont.load_default()

        def create_plate_patch(plate_text: str, width: int = 320, height: int = 96) -> np.ndarray:
            """Render a synthetic Indian plate patch with mild appearance variation."""
            base_color = random.choice([(245, 245, 245), (250, 250, 240), (244, 244, 220)])
            image = Image.new("RGB", (width, height), color=base_color)
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle(
                [(4, 4), (width - 4, height - 4)],
                radius=10,
                outline=(20, 20, 20),
                width=3,
            )
            font = resolve_font(42)
            text = f"{plate_text[:2]} {plate_text[2:4]} {plate_text[4:-4]} {plate_text[-4:]}"
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            x = (width - text_w) // 2
            y = (height - text_h) // 2 - 4
            draw.text((x, y), text, fill=(15, 15, 15), font=font)
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0, 0.8)))
            return np.array(image)

        def compose_synthetic_scene(
            plate_text: str,
            output_path: Path,
            background_pool: List[Path],
        ) -> Dict[str, object]:
            """Create a synthetic full-scene vehicle image by overlaying a generated plate on a background."""
            if background_pool and random.random() < 0.8:
                background_path = random.choice(background_pool)
                background = np.array(Image.open(background_path).convert("RGB"))
            else:
                background = np.full((480, 640, 3), random.randint(30, 80), dtype=np.uint8)
                noise = np.random.randint(0, 30, size=background.shape, dtype=np.uint8)
                background = np.clip(background + noise, 0, 255)

            scene = cv2.resize(background, (640, 480))
            plate = create_plate_patch(plate_text)
            plate_h, plate_w = plate.shape[:2]
            x = random.randint(80, 640 - plate_w - 40)
            y = random.randint(120, 480 - plate_h - 40)

            src = np.array([[0, 0], [plate_w - 1, 0], [plate_w - 1, plate_h - 1], [0, plate_h - 1]], dtype=np.float32)
            delta = random.uniform(6, 22)
            dst = src + np.random.uniform(-delta, delta, size=src.shape).astype(np.float32)
            dst[:, 0] += x
            dst[:, 1] += y

            matrix = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(plate, matrix, (640, 480))
            mask = cv2.warpPerspective(np.full((plate_h, plate_w), 255, dtype=np.uint8), matrix, (640, 480))

            mask_3c = np.repeat((mask > 0)[:, :, None], 3, axis=2)
            scene = np.where(mask_3c, warped, scene)
            scene = cv2.GaussianBlur(scene, (3, 3), 0)
            scene = cv2.convertScaleAbs(scene, alpha=random.uniform(0.9, 1.1), beta=random.randint(-12, 12))
            imageio.imwrite(output_path, scene)

            xmin, ymin = dst.min(axis=0).astype(int)
            xmax, ymax = dst.max(axis=0).astype(int)
            return {
                "image_path": str(output_path),
                "plate_text": plate_text,
                "source": "synthetic",
                "bbox_xmin": int(max(0, xmin)),
                "bbox_ymin": int(max(0, ymin)),
                "bbox_xmax": int(min(639, xmax)),
                "bbox_ymax": int(min(479, ymax)),
            }

        def build_master_dataframe(dataset_dir: Path, synthetic_target_count: int = SYNTHETIC_TARGET_COUNT) -> pd.DataFrame:
            """Create the unified dataset with real labeled samples and synthetic expansions."""
            synthetic_dir = GENERATED_DATA_DIR / "synthetic_images"
            synthetic_dir.mkdir(parents=True, exist_ok=True)

            real_df = parse_real_annotations(dataset_dir)
            background_pool = collect_background_images(dataset_dir, real_df)

            synthetic_records = []
            for idx in tqdm(range(synthetic_target_count), desc="Generating synthetic samples"):
                plate_text = generate_indian_plate_text()
                output_path = synthetic_dir / f"synthetic_{idx:04d}.png"
                record = compose_synthetic_scene(plate_text, output_path, background_pool)
                synthetic_records.append(record)

            synthetic_df = pd.DataFrame(synthetic_records)
            full_df = pd.concat([real_df, synthetic_df], ignore_index=True)
            full_df["plate_text"] = full_df["plate_text"].map(clean_plate_text)
            full_df = full_df[full_df["plate_text"].str.len().between(4, PLATE_MAX_LENGTH)].reset_index(drop=True)
            full_df.to_csv(METADATA_DIR / "master_annotations.csv", index=False)
            print(f"[Data] Total dataset size: {len(full_df)}")
            return full_df

        master_df = build_master_dataframe(RAW_DATASET_DIR)
        master_df.head()
        '''
    ),
    code(
        r'''
        def stage_split_images(dataframe: pd.DataFrame) -> pd.DataFrame:
            """Split data, copy images into train/val/test folders, and save CSV + JSON metadata."""
            train_df, temp_df = train_test_split(
                dataframe,
                test_size=0.30,
                random_state=RANDOM_SEED,
                stratify=dataframe["source"],
            )
            val_df, test_df = train_test_split(
                temp_df,
                test_size=0.50,
                random_state=RANDOM_SEED,
                stratify=temp_df["source"],
            )
            split_frames = {"train": train_df.copy(), "val": val_df.copy(), "test": test_df.copy()}
            staged_records = []

            for split_name, split_df in split_frames.items():
                split_folder = SPLIT_DATA_DIR / f"{split_name}_images"
                split_folder.mkdir(parents=True, exist_ok=True)
                for idx, row in split_df.reset_index(drop=True).iterrows():
                    source_path = Path(row["image_path"])
                    suffix = source_path.suffix.lower() if source_path.suffix else ".png"
                    target_name = f"{split_name}_{idx:05d}{suffix}"
                    target_path = split_folder / target_name
                    shutil.copy2(source_path, target_path)
                    record = row.to_dict()
                    record.update({"split": split_name, "image_name": target_name, "image_path": str(target_path)})
                    staged_records.append(record)

            staged_df = pd.DataFrame(staged_records)
            staged_df = staged_df[["image_name", "image_path", "plate_text", "split", "source", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]]
            staged_df.to_csv(METADATA_DIR / "split_manifest.csv", index=False)
            with open(METADATA_DIR / "annotations.json", "w", encoding="utf-8") as file:
                json.dump(dict(zip(staged_df["image_name"], staged_df["plate_text"])), file, indent=2)

            print(staged_df["split"].value_counts().to_dict())
            print(staged_df.head())
            return staged_df

        staged_df = stage_split_images(master_df)
        train_df = staged_df[staged_df["split"] == "train"].reset_index(drop=True)
        val_df = staged_df[staged_df["split"] == "val"].reset_index(drop=True)
        test_df = staged_df[staged_df["split"] == "test"].reset_index(drop=True)
        '''
    ),
    md(
        """
        ## 4.3 Image Preprocessing & Augmentation
        """
    ),
    code(
        r'''
        image_preprocessor = ImagePreprocessor(image_size=IMAGE_SIZE)
        cv_preprocessor = CVPreprocessor()

        def visualize_augmentations(dataframe: pd.DataFrame, sample_index: int = 0):
            """Show one original crop and multiple training-time augmentations."""
            row = dataframe.iloc[sample_index]
            image = np.array(Image.open(row["image_path"]).convert("RGB"))
            roi = cv_preprocessor.find_plate_region(image)["roi"]
            if roi is None or roi.size == 0:
                roi = image
            images = [image_preprocessor.resize_with_padding(roi)]
            titles = [f"Original ROI | {row['plate_text']}"]
            for idx in range(5):
                aug = image_preprocessor(roi, training=True)
                images.append(image_preprocessor.denormalize(aug))
                titles.append(f"Augmented {idx + 1}")
            VisualizationUtils.show_images(images, titles, cols=3, figsize=(15, 8))

        visualize_augmentations(train_df, sample_index=0)
        '''
    ),
    md(
        """
        ## 5. Computer Vision Preprocessing (Critical)

        We test the full classical CV stack on raw vehicle images:

        - Otsu thresholding
        - morphological cleanup
        - Canny edge detection
        - contour filtering
        - Harris corner detection
        - perspective-aware ROI extraction
        """
    ),
    code(
        r'''
        def visualize_cv_pipeline(dataframe: pd.DataFrame, sample_count: int = 5):
            """Visualize raw image to extracted ROI for a handful of examples."""
            sample_df = dataframe.sample(n=min(sample_count, len(dataframe)), random_state=RANDOM_SEED)
            for _, row in sample_df.iterrows():
                image = np.array(Image.open(row["image_path"]).convert("RGB"))
                result = cv_preprocessor.find_plate_region(image)
                overlay = image.copy()
                if result["box"] is not None:
                    cv2.polylines(overlay, [result["box"]], True, (0, 255, 0), 2)
                corners = cv2.normalize(result["corners"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                roi = result["roi"] if result["roi"] is not None and result["roi"].size else image
                images = [image, result["binary"], result["edges"], corners, overlay, image_preprocessor.resize_with_padding(roi)]
                titles = [
                    f"Original | {row['plate_text']}",
                    "Binary Segmentation",
                    "Canny Edges",
                    "Harris Corners",
                    "Contours / Plate Box",
                    "Final ROI 224x224",
                ]
                VisualizationUtils.show_images(images, titles, cols=3, figsize=(16, 8))

        visualize_cv_pipeline(train_df, sample_count=5)
        '''
    ),
    md(
        """
        ## 4.4 Create DataLoaders
        """
    ),
    code(
        r'''
        train_dataset = PlateDataset(train_df, image_preprocessor, cv_preprocessor, training=True)
        val_dataset = PlateDataset(val_df, image_preprocessor, cv_preprocessor, training=False)
        test_dataset = PlateDataset(test_df, image_preprocessor, cv_preprocessor, training=False)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=torch.cuda.is_available(),
        )

        sample_batch = next(iter(train_loader))
        print("Image batch shape:", tuple(sample_batch["image"].shape))
        print("Decoder batch shape:", tuple(sample_batch["decoder_input"].shape))
        print("Target batch shape:", tuple(sample_batch["targets"].shape))
        '''
    ),
    md(
        """
        ## 6. Model Architecture Definition

        The primary training model uses:

        - **EfficientNetB2** backbone
        - feature projection to **256-dim**
        - **4 decoder transformer blocks**
        - **8 heads**
        - **FFN dim 512**
        - fixed max output length **10**
        """
    ),
    code(
        r'''
        class PositionalEncoding(nn.Module):
            """Learned positional embeddings for decoder tokens."""

            def __init__(self, max_length: int, embed_dim: int):
                super().__init__()
                self.embedding = nn.Embedding(max_length, embed_dim)

            def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
                positions = torch.arange(token_embeddings.size(1), device=token_embeddings.device)
                return token_embeddings + self.embedding(positions)[None, :, :]

        class TransformerBlock(nn.Module):
            """Decoder block with causal self-attention, cross-attention, and feed-forward layers."""

            def __init__(self, embed_dim: int = 256, num_heads: int = 8, ff_dim: int = 512, dropout: float = 0.1):
                super().__init__()
                self.self_attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
                self.cross_attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
                self.ffn = nn.Sequential(
                    nn.Linear(embed_dim, ff_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(ff_dim, embed_dim),
                )
                self.norm1 = nn.LayerNorm(embed_dim)
                self.norm2 = nn.LayerNorm(embed_dim)
                self.norm3 = nn.LayerNorm(embed_dim)
                self.dropout = nn.Dropout(dropout)

            def forward(
                self,
                targets: torch.Tensor,
                memory: torch.Tensor,
                target_mask: Optional[torch.Tensor] = None,
            ) -> torch.Tensor:
                attn_output, _ = self.self_attention(targets, targets, targets, attn_mask=target_mask)
                targets = self.norm1(targets + self.dropout(attn_output))
                cross_output, _ = self.cross_attention(targets, memory, memory)
                targets = self.norm2(targets + self.dropout(cross_output))
                ff_output = self.ffn(targets)
                targets = self.norm3(targets + self.dropout(ff_output))
                return targets

        class PlateTransformerDecoder(nn.Module):
            """Autoregressive decoder for character sequence generation."""

            def __init__(
                self,
                vocab_size: int = len(VOCAB),
                embed_dim: int = 256,
                num_heads: int = 8,
                ff_dim: int = 512,
                num_layers: int = 4,
                max_plate_length: int = PLATE_MAX_LENGTH,
                dropout: float = 0.1,
            ):
                super().__init__()
                self.token_embedding = nn.Embedding(vocab_size, embed_dim)
                self.position_encoding = PositionalEncoding(max_plate_length, embed_dim)
                self.blocks = nn.ModuleList(
                    [TransformerBlock(embed_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)]
                )
                self.classifier = nn.Linear(embed_dim, vocab_size)
                self.max_plate_length = max_plate_length

            def causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
                """Build an upper-triangular causal mask for autoregressive decoding."""
                mask = torch.triu(torch.full((length, length), float("-inf"), device=device), diagonal=1)
                return mask

            def forward(self, decoder_inputs: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
                tokens = self.token_embedding(decoder_inputs)
                tokens = self.position_encoding(tokens)
                mask = self.causal_mask(tokens.size(1), tokens.device)
                for block in self.blocks:
                    tokens = block(tokens, memory, mask)
                return self.classifier(tokens)

        class NumberPlateRecognizer(nn.Module):
            """EfficientNetB2 encoder + Transformer decoder recognizer."""

            def __init__(self, vocab_size: int = len(VOCAB), embed_dim: int = 256):
                super().__init__()
                try:
                    backbone = models.efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)
                except Exception as exc:
                    print(f"[Backbone] Falling back to random init because pretrained weights were unavailable: {exc}")
                    backbone = models.efficientnet_b2(weights=None)
                self.backbone = backbone.features
                for parameter in self.backbone.parameters():
                    parameter.requires_grad = False
                self.projection = nn.Linear(1408, embed_dim)
                self.decoder = PlateTransformerDecoder(vocab_size=vocab_size, embed_dim=embed_dim)

            def encode(self, images: torch.Tensor) -> torch.Tensor:
                features = self.backbone(images)
                batch_size, channels, height, width = features.shape
                sequence = features.permute(0, 2, 3, 1).contiguous().view(batch_size, height * width, channels)
                return self.projection(sequence)

            def forward(self, images: torch.Tensor, decoder_inputs: torch.Tensor) -> torch.Tensor:
                memory = self.encode(images)
                return self.decoder(decoder_inputs, memory)

            @torch.no_grad()
            def greedy_decode(self, images: torch.Tensor, max_length: int = PLATE_MAX_LENGTH) -> torch.Tensor:
                memory = self.encode(images)
                batch_size = images.size(0)
                tokens = torch.full((batch_size, max_length), PAD_IDX, dtype=torch.long, device=images.device)
                for step in range(max_length):
                    logits = self.decoder(tokens, memory)
                    next_token = logits[:, step, :].argmax(dim=-1)
                    tokens[:, step] = next_token
                return tokens

        model = NumberPlateRecognizer(vocab_size=len(VOCAB)).to(DEVICE)
        dummy_images = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
        dummy_tokens = torch.full((2, PLATE_MAX_LENGTH), PAD_IDX, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            dummy_features = model.encode(dummy_images)
            dummy_logits = model(dummy_images, dummy_tokens)
        print("Encoder feature shape:", tuple(dummy_features.shape))
        print("Output logits shape:", tuple(dummy_logits.shape))
        print("Vocabulary size:", len(VOCAB))
        '''
    ),
    md(
        """
        ## 6.4 Character Vocabulary Mapping
        """
    ),
    code(
        r'''
        print("char_to_idx:", CHAR_TO_IDX)
        print("idx_to_char sample:", {idx: IDX_TO_CHAR[idx] for idx in range(12)})
        '''
    ),
    md(
        """
        ## 6.5 Build and Compile Model

        This is the PyTorch equivalent of `compile()` for this Windows-native setup.
        """
    ),
    code(
        r'''
        class SparseCategoricalCrossEntropyLoss(nn.Module):
            """Sparse categorical cross-entropy equivalent for sequence logits."""

            def __init__(self, ignore_index: int = PAD_IDX):
                super().__init__()
                self.loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)

            def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return self.loss_fn(logits.view(-1, logits.size(-1)), targets.view(-1))

        criterion = SparseCategoricalCrossEntropyLoss(ignore_index=PAD_IDX)
        optimizer = torch.optim.Adam(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=1e-3,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

        total_params = sum(parameter.numel() for parameter in model.parameters())
        trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        print(model)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        '''
    ),
    md(
        """
        ## 7. Training with Callbacks
        """
    ),
    code(
        r'''
        class CharacterAccuracyMetric:
            """Track average character-level accuracy across batches."""

            def __init__(self):
                self.reset()

            def reset(self):
                self.correct = 0
                self.total = 0

            def update(self, logits: torch.Tensor, targets: torch.Tensor):
                predictions = logits.argmax(dim=-1)
                mask = targets != PAD_IDX
                self.correct += ((predictions == targets) & mask).sum().item()
                self.total += mask.sum().item()

            def compute(self) -> float:
                return self.correct / max(self.total, 1)

        class PlateAccuracyMetric:
            """Track full-plate exact match accuracy."""

            def __init__(self):
                self.reset()

            def reset(self):
                self.correct = 0
                self.total = 0

            def update(self, predicted_tokens: torch.Tensor, targets: torch.Tensor):
                for pred_row, target_row in zip(predicted_tokens, targets):
                    predicted_plate = decode_plate_tokens(pred_row.detach().cpu().tolist())
                    target_plate = decode_plate_tokens(target_row.detach().cpu().tolist())
                    self.correct += int(predicted_plate == target_plate)
                    self.total += 1

            def compute(self) -> float:
                return self.correct / max(self.total, 1)

        def run_epoch(
            model: NumberPlateRecognizer,
            loader: DataLoader,
            optimizer: Optional[torch.optim.Optimizer],
            criterion: nn.Module,
            scaler: GradScaler,
            training: bool,
        ) -> Dict[str, float]:
            """Run one training or validation epoch."""
            model.train(training)
            char_metric = CharacterAccuracyMetric()
            plate_metric = PlateAccuracyMetric()
            running_loss = 0.0

            for batch in tqdm(loader, leave=False):
                images = batch["image"].to(DEVICE, non_blocking=True)
                decoder_input = batch["decoder_input"].to(DEVICE, non_blocking=True)
                targets = batch["targets"].to(DEVICE, non_blocking=True)

                if training:
                    optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=AMP_ENABLED):
                    logits = model(images, decoder_input)
                    loss = criterion(logits, targets)

                if training:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                running_loss += loss.item()
                char_metric.update(logits.detach(), targets.detach())
                plate_metric.update(logits.argmax(dim=-1).detach(), targets.detach())

            return {
                "loss": running_loss / max(len(loader), 1),
                "char_accuracy": char_metric.compute(),
                "plate_accuracy": plate_metric.compute(),
            }

        def maybe_unfreeze_backbone(model: NumberPlateRecognizer, epoch: int, unfreeze_epoch: int = 5):
            """Unfreeze the last two EfficientNet blocks after warm-up training."""
            if epoch != unfreeze_epoch:
                return
            for parameter in model.backbone[-2:].parameters():
                parameter.requires_grad = True
            print("[Training] Unfroze the final EfficientNet blocks.")

        MAX_EPOCHS = 100
        EARLY_STOP_PATIENCE = 10
        BEST_CHECKPOINT_PATH = MODELS_DIR / "best_number_plate_recognizer.pt"
        writer = SummaryWriter(log_dir=str(LOGS_DIR / "tensorboard"))
        scaler = GradScaler(enabled=AMP_ENABLED)
        history = []
        best_val_loss = float("inf")
        best_val_char_acc = 0.0
        patience_counter = 0

        for epoch in range(1, MAX_EPOCHS + 1):
            maybe_unfreeze_backbone(model, epoch)
            train_metrics = run_epoch(model, train_loader, optimizer, criterion, scaler, training=True)
            val_metrics = run_epoch(model, val_loader, optimizer, criterion, scaler, training=False)
            scheduler.step(val_metrics["loss"])

            epoch_record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_char_accuracy": train_metrics["char_accuracy"],
                "val_char_accuracy": val_metrics["char_accuracy"],
                "train_plate_accuracy": train_metrics["plate_accuracy"],
                "val_plate_accuracy": val_metrics["plate_accuracy"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(epoch_record)

            for key, value in epoch_record.items():
                if key != "epoch":
                    writer.add_scalar(key, value, epoch)

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_metrics['loss']:.4f} | val_loss={val_metrics['loss']:.4f} | "
                f"train_char_acc={train_metrics['char_accuracy']:.4f} | val_char_acc={val_metrics['char_accuracy']:.4f}"
            )

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_val_char_acc = max(best_val_char_acc, val_metrics["char_accuracy"])
                patience_counter = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "history": history,
                    },
                    BEST_CHECKPOINT_PATH,
                )
                print(f"[Checkpoint] Saved best model to {BEST_CHECKPOINT_PATH}")
            else:
                patience_counter += 1
                if patience_counter >= EARLY_STOP_PATIENCE:
                    print("[EarlyStopping] Validation loss stopped improving.")
                    break

        writer.close()
        with open(METADATA_DIR / "training_history.json", "w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)
        print(f"Best validation character accuracy: {best_val_char_acc:.4f}")
        '''
    ),
    md(
        """
        ## 8. Model Evaluation on Test Set
        """
    ),
    code(
        r'''
        checkpoint = torch.load(BEST_CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        @torch.no_grad()
        def predict_loader(model: NumberPlateRecognizer, loader: DataLoader) -> pd.DataFrame:
            """Run greedy decoding on a loader and return a per-sample dataframe."""
            rows = []
            for batch_idx, batch in enumerate(tqdm(loader, desc="Testing")):
                images = batch["image"].to(DEVICE, non_blocking=True)
                targets = batch["targets"].to(DEVICE, non_blocking=True)
                predicted_tokens = model.greedy_decode(images)
                for item_idx in range(images.size(0)):
                    true_plate = decode_plate_tokens(targets[item_idx].cpu().tolist())
                    predicted_plate = decode_plate_tokens(predicted_tokens[item_idx].cpu().tolist())
                    char_acc = MetricsCalculator.character_accuracy(predicted_plate, true_plate)
                    rows.append(
                        {
                            "image_idx": len(rows),
                            "image_path": batch["image_path"][item_idx],
                            "true_plate": true_plate,
                            "predicted_plate": predicted_plate,
                            "char_accuracy": char_acc,
                            "edit_distance": MetricsCalculator.edit_distance(predicted_plate, true_plate),
                            "correct": predicted_plate == true_plate,
                        }
                    )
            return pd.DataFrame(rows)

        test_results_df = predict_loader(model, test_loader)
        test_results_df.to_csv(OUTPUTS_DIR / "test_predictions.csv", index=False)

        test_character_accuracy = float(test_results_df["char_accuracy"].mean())
        test_plate_accuracy = float(test_results_df["correct"].mean())
        correct_plates = int(test_results_df["correct"].sum())

        print(f"Character Accuracy: {test_character_accuracy:.4f}")
        print(f"Full Plate Accuracy: {test_plate_accuracy:.4f}")
        print(f"Correct Plates Count: {correct_plates}")
        test_results_df.head()
        '''
    ),
    md(
        """
        ## 8.2 Visualization of Results
        """
    ),
    code(
        r'''
        def render_prediction_samples(results_df: pd.DataFrame, sample_count: int = 10):
            """Render a vertical grid of test predictions and save it to disk."""
            sample_df = results_df.sample(n=min(sample_count, len(results_df)), random_state=RANDOM_SEED).reset_index(drop=True)
            fig, axes = plt.subplots(len(sample_df), 1, figsize=(12, 3 * len(sample_df)))
            if len(sample_df) == 1:
                axes = [axes]
            for axis, (_, row) in zip(axes, sample_df.iterrows()):
                image = np.array(Image.open(row["image_path"]).convert("RGB"))
                axis.imshow(image)
                axis.axis("off")
                color = "green" if row["correct"] else "red"
                axis.set_title(
                    f"True: {row['true_plate']} | Pred: {row['predicted_plate']} | Char Acc: {row['char_accuracy']:.2f}",
                    color=color,
                )
            plt.tight_layout()
            output_path = OUTPUTS_DIR / "prediction_results.png"
            plt.savefig(output_path, dpi=180, bbox_inches="tight")
            plt.show()
            print(f"Saved: {output_path}")

        render_prediction_samples(test_results_df, sample_count=10)
        '''
    ),
    md(
        """
        ## 8.3 Performance Metrics & Confusion Analysis
        """
    ),
    code(
        r'''
        mean_edit_distance = float(test_results_df["edit_distance"].mean())
        median_edit_distance = float(test_results_df["edit_distance"].median())
        incorrect_predictions_df = test_results_df[~test_results_df["correct"]].copy()

        print(f"Mean edit distance: {mean_edit_distance:.4f}")
        print(f"Median edit distance: {median_edit_distance:.4f}")
        display(incorrect_predictions_df.head(20))

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(test_results_df["char_accuracy"], bins=20, kde=True, ax=axes[0], color="#0f766e")
        axes[0].set_title("Character Accuracy Distribution")
        sns.histplot(test_results_df["edit_distance"], bins=20, kde=True, ax=axes[1], color="#b91c1c")
        axes[1].set_title("Edit Distance Distribution")
        plt.tight_layout()
        output_path = OUTPUTS_DIR / "performance_distribution.png"
        plt.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.show()
        print(f"Saved: {output_path}")
        '''
    ),
    md(
        """
        ## 9. Post-processing & Analytics
        """
    ),
    code(
        r'''
        def detect_duplicate_plates(plates: Iterable[str], threshold: int = 2) -> pd.DataFrame:
            """Detect near-duplicate plates using Levenshtein distance."""
            unique_plates = sorted(set(plates))
            pairs = []
            for index, plate_a in enumerate(unique_plates):
                for plate_b in unique_plates[index + 1:]:
                    distance = levenshtein_distance(plate_a, plate_b)
                    if distance <= threshold:
                        max_len = max(len(plate_a), len(plate_b), 1)
                        similarity = 1.0 - (distance / max_len)
                        pairs.append(
                            {
                                "plate_a": plate_a,
                                "plate_b": plate_b,
                                "edit_distance": distance,
                                "similarity_score": round(similarity, 4),
                            }
                        )
            return pd.DataFrame(pairs)

        def hash_duplicate_plates(plates: Iterable[str]) -> Dict[str, List[str]]:
            """Group exact duplicates using MD5 hashes of cleaned plates."""
            grouped: Dict[str, List[str]] = {}
            for plate in plates:
                cleaned = clean_plate_text(plate)
                digest = hashlib.md5(cleaned.encode("utf-8")).hexdigest()
                grouped.setdefault(digest, []).append(cleaned)
            return {digest: group for digest, group in grouped.items() if len(group) > 1}

        def map_plate_to_zone(plate: str) -> str:
            """Map a plate to a parking zone using a deterministic fallback."""
            zone_mapping = {"A": "North Wing", "B": "South Wing", "C": "East Wing", "D": "West Wing"}
            alpha = next((char for char in clean_plate_text(plate) if char.isalpha()), "A")
            if alpha not in zone_mapping:
                alpha = ["A", "B", "C", "D"][sum(ord(ch) for ch in clean_plate_text(plate)) % 4]
            return zone_mapping[alpha]

        duplicate_df = detect_duplicate_plates(test_results_df["predicted_plate"].tolist(), threshold=2)
        duplicate_df.to_csv(OUTPUTS_DIR / "duplicate_plate_pairs.csv", index=False)
        exact_duplicate_groups = hash_duplicate_plates(test_results_df["predicted_plate"].tolist())
        with open(OUTPUTS_DIR / "exact_duplicate_groups.json", "w", encoding="utf-8") as file:
            json.dump(exact_duplicate_groups, file, indent=2)

        parking_df = test_results_df[["predicted_plate"]].rename(columns={"predicted_plate": "plate"}).copy()
        parking_df["zone"] = parking_df["plate"].map(map_plate_to_zone)
        parking_df["timestamp"] = pd.date_range(datetime.now(), periods=len(parking_df), freq="min")
        parking_df["entry_time"] = parking_df["timestamp"]
        parking_df.to_csv(OUTPUTS_DIR / "parking_log.csv", index=False)
        parking_df.to_json(OUTPUTS_DIR / "parking_log.json", orient="records", indent=2, date_format="iso")

        print("Near-duplicate pairs:", len(duplicate_df))
        print("Exact duplicate groups:", len(exact_duplicate_groups))
        parking_df.head()
        '''
    ),
    md(
        """
        ## 10. Real-time Inference & Vehicle Tracking
        """
    ),
    code(
        r'''
        class RealTimeInferencePipeline:
            """Serve single-image and batched plate inference."""

            def __init__(self, model: NumberPlateRecognizer, image_preprocessor: ImagePreprocessor, cv_preprocessor: CVPreprocessor):
                self.model = model
                self.image_preprocessor = image_preprocessor
                self.cv_preprocessor = cv_preprocessor

            @torch.no_grad()
            def predict_single_image(self, image_path: str) -> Dict[str, object]:
                """Predict a single image and return the plate plus confidence."""
                image = np.array(Image.open(image_path).convert("RGB"))
                result = self.cv_preprocessor.find_plate_region(image)
                roi = result["roi"] if result["roi"] is not None and result["roi"].size else image
                processed = self.image_preprocessor(roi, training=False)
                tensor = torch.tensor(processed.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0).to(DEVICE)
                predicted_tokens = self.model.greedy_decode(tensor)
                decoder_input = torch.full((1, PLATE_MAX_LENGTH), PAD_IDX, dtype=torch.long, device=DEVICE)
                logits = self.model(tensor, decoder_input)
                probabilities = torch.softmax(logits, dim=-1).max(dim=-1).values.mean().item()
                return {
                    "image_path": image_path,
                    "predicted_plate": decode_plate_tokens(predicted_tokens[0].cpu().tolist()),
                    "confidence": round(probabilities, 4),
                }

            @torch.no_grad()
            def batch_inference(self, image_paths: List[str], batch_size: int = 32) -> pd.DataFrame:
                """Run batched inference over many images."""
                records = []
                for start in tqdm(range(0, len(image_paths), batch_size), desc="Batch inference"):
                    batch_paths = image_paths[start:start + batch_size]
                    batch_images = []
                    for image_path in batch_paths:
                        image = np.array(Image.open(image_path).convert("RGB"))
                        result = self.cv_preprocessor.find_plate_region(image)
                        roi = result["roi"] if result["roi"] is not None and result["roi"].size else image
                        batch_images.append(self.image_preprocessor(roi, training=False))
                    tensor = torch.tensor(np.stack(batch_images).transpose(0, 3, 1, 2), dtype=torch.float32).to(DEVICE)
                    predicted_tokens = self.model.greedy_decode(tensor)
                    decoder_input = torch.full((tensor.size(0), PLATE_MAX_LENGTH), PAD_IDX, dtype=torch.long, device=DEVICE)
                    logits = self.model(tensor, decoder_input)
                    confidences = torch.softmax(logits, dim=-1).max(dim=-1).values.mean(dim=-1).cpu().tolist()
                    for image_path, tokens, confidence in zip(batch_paths, predicted_tokens.cpu().tolist(), confidences):
                        records.append(
                            {
                                "image_path": image_path,
                                "predicted_plate": decode_plate_tokens(tokens),
                                "confidence": round(float(confidence), 4),
                            }
                        )
                return pd.DataFrame(records)

        class SimpleVehicleTracker:
            """Centroid-based vehicle tracker for frame sequences."""

            def __init__(self, max_distance: float = 50.0, max_disappear: int = 30):
                self.max_distance = max_distance
                self.max_disappear = max_disappear
                self.next_object_id = 0
                self.objects: OrderedDict[int, Tuple[int, int]] = OrderedDict()
                self.disappeared: OrderedDict[int, int] = OrderedDict()

            def register(self, centroid: Tuple[int, int]):
                """Register a new tracked object."""
                self.objects[self.next_object_id] = centroid
                self.disappeared[self.next_object_id] = 0
                self.next_object_id += 1

            def deregister(self, object_id: int):
                """Remove an object that has disappeared for too long."""
                del self.objects[object_id]
                del self.disappeared[object_id]

            def update(self, detections: List[Tuple[int, int, int, int]]) -> OrderedDict[int, Tuple[int, int]]:
                """Update tracker state from a list of bounding boxes."""
                if len(detections) == 0:
                    for object_id in list(self.disappeared.keys()):
                        self.disappeared[object_id] += 1
                        if self.disappeared[object_id] > self.max_disappear:
                            self.deregister(object_id)
                    return self.objects

                input_centroids = np.zeros((len(detections), 2), dtype=int)
                for idx, (xmin, ymin, xmax, ymax) in enumerate(detections):
                    input_centroids[idx] = ((xmin + xmax) // 2, (ymin + ymax) // 2)

                if len(self.objects) == 0:
                    for centroid in input_centroids:
                        self.register(tuple(centroid))
                    return self.objects

                object_ids = list(self.objects.keys())
                object_centroids = np.array(list(self.objects.values()))
                distance_matrix = np.linalg.norm(object_centroids[:, None, :] - input_centroids[None, :, :], axis=-1)

                rows = distance_matrix.min(axis=1).argsort()
                cols = distance_matrix.argmin(axis=1)[rows]
                used_rows, used_cols = set(), set()

                for row, col in zip(rows, cols):
                    if row in used_rows or col in used_cols:
                        continue
                    if distance_matrix[row, col] > self.max_distance:
                        continue
                    object_id = object_ids[row]
                    self.objects[object_id] = tuple(input_centroids[col])
                    self.disappeared[object_id] = 0
                    used_rows.add(row)
                    used_cols.add(col)

                unused_rows = set(range(distance_matrix.shape[0])) - used_rows
                unused_cols = set(range(distance_matrix.shape[1])) - used_cols

                for row in unused_rows:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    if self.disappeared[object_id] > self.max_disappear:
                        self.deregister(object_id)

                for col in unused_cols:
                    self.register(tuple(input_centroids[col]))

                return self.objects

        inference_pipeline = RealTimeInferencePipeline(model, image_preprocessor, cv_preprocessor)
        demo_result = inference_pipeline.predict_single_image(test_df.iloc[0]["image_path"])
        print(demo_result)
        '''
    ),
    md(
        """
        ## 10.3 Parking Occupancy Estimation
        """
    ),
    code(
        r'''
        def calculate_parking_occupancy(parking_df: pd.DataFrame, max_capacity: int = 100) -> Dict[str, object]:
            """Estimate parking occupancy percentage and time-based trend."""
            occupancy_per_zone = parking_df.groupby("zone")["plate"].nunique().to_dict()
            occupancy_percentage = {
                zone: round((count / max_capacity) * 100.0, 2)
                for zone, count in occupancy_per_zone.items()
            }
            trend = (
                parking_df.set_index("timestamp")
                .groupby("zone")["plate"]
                .resample("15min")
                .nunique()
                .reset_index(name="unique_vehicles")
            )
            return {
                "occupancy_percentage": occupancy_percentage,
                "occupancy_trend": trend,
            }

        occupancy_report = calculate_parking_occupancy(parking_df)
        print("Occupancy percentage:", occupancy_report["occupancy_percentage"])
        display(occupancy_report["occupancy_trend"].head())
        '''
    ),
    md(
        """
        ## 11. Model Export & Serialization
        """
    ),
    code(
        r'''
        def save_model_h5(model: NumberPlateRecognizer, h5_path: Path, metadata: Dict[str, object]):
            """Save a PyTorch model state dict to HDF5 for portable checkpointing."""
            state_dict = model.state_dict()
            with h5py.File(h5_path, "w") as file:
                file.attrs["metadata"] = json.dumps(metadata)
                weights_group = file.create_group("state_dict")
                for name, tensor in state_dict.items():
                    weights_group.create_dataset(name, data=tensor.detach().cpu().numpy())

        def load_model_h5(model: NumberPlateRecognizer, h5_path: Path) -> Dict[str, object]:
            """Load model weights from the custom HDF5 checkpoint format."""
            with h5py.File(h5_path, "r") as file:
                metadata = json.loads(file.attrs["metadata"])
                state_dict = {
                    name: torch.tensor(file["state_dict"][name][()], dtype=model.state_dict()[name].dtype)
                    for name in file["state_dict"].keys()
                }
            model.load_state_dict(state_dict)
            return metadata

        h5_model_path = MODELS_DIR / "number_plate_recognizer.h5"
        saved_model_dir = MODELS_DIR / "number_plate_recognizer_saved_model"
        saved_model_dir.mkdir(parents=True, exist_ok=True)
        torch_model_path = MODELS_DIR / "number_plate_recognizer.pt"

        export_metadata = {
            "vocab": VOCAB,
            "max_plate_length": PLATE_MAX_LENGTH,
            "image_size": IMAGE_SIZE,
            "device": str(DEVICE),
            "timestamp": datetime.now().isoformat(),
        }

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "metadata": export_metadata,
            },
            torch_model_path,
        )
        save_model_h5(model, h5_model_path, export_metadata)

        scripted_model = torch.jit.script(model.cpu())
        scripted_model.save(str(saved_model_dir / "model.ts"))
        model = model.to(DEVICE)

        with open(MODELS_DIR / "model_config.json", "w", encoding="utf-8") as file:
            json.dump(export_metadata, file, indent=2)
        with open(MODELS_DIR / "char_mappings.json", "w", encoding="utf-8") as file:
            json.dump({"char_to_idx": CHAR_TO_IDX, "idx_to_char": IDX_TO_CHAR}, file, indent=2)
        with open(METADATA_DIR / "training_history.json", "w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)

        reloaded_model = NumberPlateRecognizer(vocab_size=len(VOCAB)).to(DEVICE)
        h5_metadata = load_model_h5(reloaded_model, h5_model_path)
        reloaded_model.eval()
        print("Reload metadata:", h5_metadata)
        print("Saved:", h5_model_path)
        print("Saved:", saved_model_dir)
        '''
    ),
    md(
        """
        ## 12. Final System Summary & Report
        """
    ),
    code(
        r'''
        def profile_inference(model: NumberPlateRecognizer, loader: DataLoader, warmup: int = 2, runs: int = 10) -> Dict[str, float]:
            """Profile batched inference throughput and latency."""
            batch = next(iter(loader))
            images = batch["image"][: min(32, batch["image"].size(0))].to(DEVICE)
            for _ in range(warmup):
                _ = model.greedy_decode(images)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(runs):
                _ = model.greedy_decode(images)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            total_time = time.perf_counter() - start
            batch_size = images.size(0)
            avg_batch_time = total_time / runs
            return {
                "batch_size": batch_size,
                "avg_batch_time_sec": avg_batch_time,
                "time_per_image_ms": (avg_batch_time / batch_size) * 1000.0,
                "throughput_images_per_sec": batch_size / avg_batch_time,
                "max_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0,
            }

        inference_profile = profile_inference(model, test_loader)
        training_history_df = pd.DataFrame(history)

        final_report = {
            "DATASET SUMMARY": {
                "train_samples": int(len(train_df)),
                "validation_samples": int(len(val_df)),
                "test_samples": int(len(test_df)),
                "vocabulary_size": len(VOCAB),
                "max_plate_length": PLATE_MAX_LENGTH,
            },
            "MODEL ARCHITECTURE": {
                "cnn_backbone": "EfficientNetB2",
                "feature_dimensions": "7 x 7 x 1408 -> 49 x 256",
                "transformer_blocks": 4,
                "attention_heads": 8,
                "total_parameters": int(total_params),
            },
            "COMPUTER VISION PREPROCESSING": {
                "segmentation": "Otsu thresholding + morphology + contour filtering + region growing",
                "feature_detection": "Harris corner detector",
                "perspective_correction": "Enabled for best quadrilateral candidate",
            },
            "TRAINING RESULTS": {
                "best_training_loss": float(training_history_df["train_loss"].min()) if not training_history_df.empty else None,
                "best_validation_loss": float(training_history_df["val_loss"].min()) if not training_history_df.empty else None,
                "final_character_accuracy": float(training_history_df["train_char_accuracy"].iloc[-1]) if not training_history_df.empty else None,
                "final_validation_character_accuracy": float(training_history_df["val_char_accuracy"].iloc[-1]) if not training_history_df.empty else None,
            },
            "TEST SET PERFORMANCE": {
                "character_accuracy": test_character_accuracy,
                "full_plate_accuracy": test_plate_accuracy,
                "mean_edit_distance": mean_edit_distance,
                "correct_plate_count": correct_plates,
            },
            "SYSTEM CAPABILITIES": [
                "Real-time single-image inference",
                "Batch inference",
                "Vehicle tracking",
                "Duplicate detection",
                "Parking occupancy estimation",
                "Location intelligence",
                "Model export to PT / H5 / TorchScript",
            ],
            "DELIVERABLES": [
                str(BEST_CHECKPOINT_PATH),
                str(MODELS_DIR / "number_plate_recognizer.pt"),
                str(MODELS_DIR / "number_plate_recognizer.h5"),
                str(saved_model_dir / "model.ts"),
                str(METADATA_DIR / "training_history.json"),
                str(METADATA_DIR / "split_manifest.csv"),
                str(METADATA_DIR / "annotations.json"),
                str(OUTPUTS_DIR / "prediction_results.png"),
                str(OUTPUTS_DIR / "performance_distribution.png"),
                str(OUTPUTS_DIR / "parking_log.csv"),
                str(OUTPUTS_DIR / "parking_log.json"),
            ],
            "INFERENCE STATISTICS": inference_profile,
            "GPU STATUS": gpu_summary,
        }

        print(json.dumps(final_report, indent=2, default=str))
        with open(OUTPUTS_DIR / "final_report_summary.json", "w", encoding="utf-8") as file:
            json.dump(final_report, file, indent=2, default=str)
        '''
    ),
]


notebook = {
    "cells": expand_large_cells(cells),
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Created notebook: {NOTEBOOK_PATH}")

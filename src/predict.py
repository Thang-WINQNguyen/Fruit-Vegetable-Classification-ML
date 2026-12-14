from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import models, transforms

try:
    from src.config import CNN_IMAGE_SIZE
except ImportError:
    CNN_IMAGE_SIZE = (224, 224)

try:
    import src.features as _feat_mod
except ImportError:
    _feat_mod = None


def normalize_rgb_image(image: Image.Image) -> Image.Image:
    if _feat_mod is not None and hasattr(_feat_mod, "normalize_rgb_image"):
        return _feat_mod.normalize_rgb_image(image)
    return ImageOps.exif_transpose(image).convert("RGB")


def _fallback_extract_features(image: Image.Image) -> np.ndarray:
    import cv2
    from skimage.feature import graycomatrix, graycoprops, hog

    rgb_img = normalize_rgb_image(image).resize((48, 48), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    rgb_hists = []
    for ch in range(3):
        h = cv2.calcHist([rgb], [ch], None, [8], [0, 256]).flatten()
        rgb_hists.append(h / (h.sum() + 1e-8))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv_hists = []
    for ch, bins, ranges in [(0, 16, [0, 180]), (1, 8, [0, 256]), (2, 8, [0, 256])]:
        h = cv2.calcHist([hsv], [ch], None, [bins], ranges).flatten()
        hsv_hists.append(h / (h.sum() + 1e-8))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog_feat = hog(
        gray, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True,
    )
    gray_q = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32, symmetric=True, normed=True,
    )
    glcm_feats = [
        graycoprops(glcm, prop).flatten()
        for prop in ("contrast", "dissimilarity", "homogeneity", "energy")
    ]
    return np.concatenate([*rgb_hists, *hsv_hists, hog_feat, *glcm_feats]).astype(np.float32)


def extract_single_features(image: Image.Image) -> np.ndarray:
    if _feat_mod is not None:
        if hasattr(_feat_mod, "extract_single_features"):
            return _feat_mod.extract_single_features(image)
        if hasattr(_feat_mod, "extract_features"):
            return _feat_mod.extract_features(image)
    return _fallback_extract_features(image)


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float32)
    return np.asarray(arr, dtype=np.float32)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)


def _pad_to_square(image: Image.Image, fill: tuple[int, int, int] = (124, 116, 104)) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


class Predictor:
    def __init__(
        self,
        model_path: str | Path,
        expected_signature: str | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        self.path = Path(model_path).resolve()
        self.threshold: float | None = None
        self.recipe: dict[str, Any] = {}
        self._is_torch = self.path.suffix.lower() == ".pt"
        self._v3_extractor: torch.nn.Module | None = None
        self._v3_coef: np.ndarray | None = None
        self._v3_intercept: np.ndarray | None = None

        if self._is_torch:
            payload = torch.load(self.path, map_location="cpu", weights_only=False)
            self._verify_signature(payload.get("dataset_signature_sha256"), expected_signature)
            self.classes: list[str] = list(payload.get("class_names") or class_names or [])

            raw_recipe = payload.get("recipe")
            if isinstance(raw_recipe, dict):
                self.recipe = raw_recipe

            self.threshold = (
                payload.get("threshold")
                or self.recipe.get("threshold")
                or self.recipe.get("review_threshold")
                or self.recipe.get("min_confidence")
            )
            if self.threshold is not None:
                self.threshold = float(self.threshold)

            state = payload.get("model_state") or payload.get("state_dict")
            if state is None:
                raise KeyError("Checkpoint PyTorch không chứa 'model_state' hoặc 'state_dict'.")

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = models.mobilenet_v2(weights=None)
            self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, len(self.classes))
            self.model.load_state_dict(state)
            self.model.to(self.device).eval()

            self.transform = transforms.Compose([
                transforms.Resize(CNN_IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            self.flip_transform = transforms.Compose([
                transforms.Resize(CNN_IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

            if payload.get("v3_coef") is not None and payload.get("v3_intercept") is not None:
                self._v3_coef = _to_numpy(payload["v3_coef"])
                self._v3_intercept = _to_numpy(payload["v3_intercept"]).reshape(-1)
                self._init_v3_extractor(self._v3_coef.shape[1])
        else:
            payload = joblib.load(self.path)
            self._verify_signature(payload.get("dataset_signature_sha256"), expected_signature)
            self.classes = list(payload.get("class_names") or class_names or [])
            self.threshold = payload.get("threshold")
            self.pipeline = payload.get("pipeline") or payload.get("model")

    def _init_v3_extractor(self, feat_dim: int) -> None:
        try:
            if feat_dim == 960:
                v3 = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
            elif feat_dim == 576:
                v3 = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            else:
                return
            v3.classifier = torch.nn.Identity()
            self._v3_extractor = v3.to(self.device).eval()
        except Exception:
            self._v3_extractor = None

    @staticmethod
    def _verify_signature(actual: str | None, expected: str | None) -> None:
        if expected and actual and actual != expected:
            raise ValueError("Chữ ký mô hình không khớp với bộ dữ liệu hiện tại.")

    @staticmethod
    def normalize_image(image: Image.Image) -> Image.Image:
        return normalize_rgb_image(image)

    def _to_pil(self, source: str | Path | bytes | Image.Image) -> Image.Image:
        if isinstance(source, Image.Image):
            return normalize_rgb_image(source)
        if isinstance(source, (bytes, bytearray)):
            with Image.open(io.BytesIO(source)) as im:
                return normalize_rgb_image(im)
        with Image.open(source) as im:
            return normalize_rgb_image(im)

    def probabilities(self, source: str | Path | bytes | Image.Image) -> np.ndarray:
        img = self._to_pil(source)
        if self._is_torch:
            keep_aspect = bool(
                self.recipe.get("keep_aspect")
                or self.recipe.get("pad")
                or self.recipe.get("square_pad")
            )
            use_flip = bool(
                self.recipe.get("flip")
                or self.recipe.get("tta")
                or self.recipe.get("use_tta")
                or bool(self.recipe)
            )
            temperature = float(self.recipe.get("temperature") or self.recipe.get("temp") or 1.0)
            proc_img = _pad_to_square(img) if keep_aspect else img

            with torch.no_grad():
                t1 = self.transform(proc_img).unsqueeze(0).to(self.device)
                logits = self.model(t1)
                if use_flip:
                    t2 = self.flip_transform(proc_img).unsqueeze(0).to(self.device)
                    p1 = torch.softmax(logits / temperature, dim=1)
                    p2 = torch.softmax(self.model(t2) / temperature, dim=1)
                    probs_v2 = ((p1 + p2) * 0.5).squeeze(0).cpu().numpy()
                else:
                    probs_v2 = torch.softmax(logits / temperature, dim=1).squeeze(0).cpu().numpy()

                if self._v3_extractor is not None and self._v3_coef is not None and self._v3_intercept is not None:
                    f1 = self._v3_extractor(t1)
                    if use_flip:
                        f2 = self._v3_extractor(t2)
                        feat_v3 = ((f1 + f2) * 0.5).squeeze(0).cpu().numpy()
                    else:
                        feat_v3 = f1.squeeze(0).cpu().numpy()
                    logits_v3 = feat_v3 @ self._v3_coef.T + self._v3_intercept
                    probs_v3 = _softmax_np(logits_v3 / temperature)
                    w_v3 = float(self.recipe.get("v3_weight") or self.recipe.get("alpha") or 0.35)
                    return (1.0 - w_v3) * probs_v2 + w_v3 * probs_v3

                return probs_v2

        feat = extract_single_features(img).reshape(1, -1)
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(feat)[0]
        scores = self.pipeline.decision_function(feat)[0]
        return _softmax_np(scores)

    def topk(self, source: str | Path | bytes | Image.Image, k: int = 3) -> list[dict[str, Any]]:
        probs = self.probabilities(source)
        order = np.argsort(-probs, kind="stable")[:k]
        return [
            {
                "label": str(self.classes[idx]),
                "confidence": float(probs[idx]),
                "percentage": round(float(probs[idx] * 100.0), 2),
            }
            for idx in order
        ]


def auto_predictor(project_dir: str | Path = ".") -> Predictor:
    root = Path(project_dir).resolve()
    info = json.loads((root / "data" / "data_info.json").read_text(encoding="utf-8"))
    best = json.loads((root / "models" / "best_model.json").read_text(encoding="utf-8"))
    return Predictor(root / best["checkpoint"], info["data_signature_sha256"], info["class_names"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--project-dir", default=".")
    args = parser.parse_args()
    print(json.dumps(auto_predictor(args.project_dir).topk(args.image, k=3), ensure_ascii=False, indent=2))

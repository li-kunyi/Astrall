from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


SIGLIP_MODEL = str(Path(__file__).resolve().parents[1] / "ckpt" / "siglip2-so400m-patch16-512")


def _pooled_features(output):
    if isinstance(output, torch.Tensor):
        return output
    pooled = getattr(output, "pooler_output", None)
    if pooled is None:
        raise ValueError("SigLIP model output does not contain pooled features")
    return pooled


class SigLIPNetwork(nn.Module):
    def __init__(self, model_path=SIGLIP_MODEL, device="cuda"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        if model_path == SIGLIP_MODEL and not Path(model_path).is_dir():
            raise FileNotFoundError(f"SigLIP model directory not found: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).eval().to(device)
        self.device = torch.device(device)
        self.model_path = model_path
        self.image_processor = None

    def tokenize(self, texts):
        return self.tokenizer(
            texts, padding="max_length", max_length=self.model.config.text_config.max_position_embeddings,
            truncation=True, return_tensors="pt"
        ).to(self.device)

    def encode_text(self, tokens):
        with torch.inference_mode():
            features = _pooled_features(self.model.get_text_features(**tokens))
            return F.normalize(features.float(), dim=-1)

    def encode_image(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] == 0:
            raise ValueError("Expected a non-empty batch of RGB images with shape (N, 3, H, W)")
        if self.image_processor is None:
            from transformers import AutoImageProcessor

            self.image_processor = AutoImageProcessor.from_pretrained(self.model_path, use_fast=False)
        features = []
        with torch.inference_mode():
            for batch in images.split(8):
                inputs = self.image_processor(
                    images=batch.detach().cpu(), do_rescale=False, return_tensors="pt"
                ).to(self.device)
                output = self.model.get_image_features(**inputs)
                features.append(_pooled_features(output).float())
        return torch.cat(features, dim=0)

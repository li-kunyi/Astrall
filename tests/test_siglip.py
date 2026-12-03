import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from preprocessor.SigLIP import SigLIPNetwork


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers is not installed")
class SigLIPTests(unittest.TestCase):
    def test_default_and_explicit_model_paths(self):
        expected = Path(__file__).resolve().parents[1] / "ckpt" / "siglip2-so400m-patch16-512"
        with patch("preprocessor.SigLIP.Path.is_dir", return_value=True), \
                patch("transformers.AutoModel.from_pretrained") as model, \
                patch("transformers.AutoTokenizer.from_pretrained") as tokenizer:
            SigLIPNetwork(device="cpu")
            model.assert_called_with(str(expected))
            tokenizer.assert_called_with(str(expected))
            SigLIPNetwork("custom-model", device="cpu")
            model.assert_called_with("custom-model")
            tokenizer.assert_called_with("custom-model")

        with patch("preprocessor.SigLIP.Path.is_dir", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "SigLIP model directory not found"):
                SigLIPNetwork(device="cpu")

    def test_text_features_match_transformers_siglip2(self):
        from transformers import BatchEncoding, Siglip2Config, Siglip2Model

        config = Siglip2Config(
            text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=8),
            vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                               num_attention_heads=4, num_patches=4, patch_size=2),
        )
        model = Siglip2Model(config).eval()
        token_data = BatchEncoding({
            "input_ids": torch.tensor([[2, 3, 1, 1, 1, 1, 1, 1]]),
            "attention_mask": torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0]]),
        })
        with patch("transformers.AutoModel.from_pretrained", return_value=model), \
                patch("transformers.AutoTokenizer.from_pretrained") as factory:
            factory.return_value.return_value = token_data
            encoder = SigLIPNetwork("fake", device="cpu")
            tokens = encoder.tokenize(["chair"])
            actual = encoder.encode_text(tokens)
            with torch.no_grad():
                expected = model.get_text_features(**tokens)
                if not isinstance(expected, torch.Tensor):
                    expected = expected.pooler_output
                expected = torch.nn.functional.normalize(expected.float(), dim=-1)
            torch.testing.assert_close(actual, expected)
            factory.return_value.assert_called_once_with(
                ["chair"], padding="max_length", max_length=8, truncation=True, return_tensors="pt"
            )

    def test_image_features_match_transformers_processor_and_model(self):
        from transformers import Siglip2Config, Siglip2ImageProcessor, Siglip2Model

        config = Siglip2Config(
            text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=8),
            vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                               num_attention_heads=4, num_patches=4, patch_size=2),
        )
        model = Siglip2Model(config).eval()
        processor = Siglip2ImageProcessor(patch_size=2, max_num_patches=4)
        images = torch.linspace(0, 1, 9 * 3 * 4 * 4).reshape(9, 3, 4, 4)
        with patch("transformers.AutoModel.from_pretrained", return_value=model), \
                patch("transformers.AutoTokenizer.from_pretrained"), \
                patch("transformers.AutoImageProcessor.from_pretrained", return_value=processor):
            encoder = SigLIPNetwork("fake", device="cpu")
            actual = encoder.encode_image(images)
            processed = processor(images=images, do_rescale=False, return_tensors="pt")
            with torch.no_grad():
                expected = model.get_image_features(**processed)
                if not isinstance(expected, torch.Tensor):
                    expected = expected.pooler_output
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            self.assertEqual(actual.shape, (9, 16))
            with self.assertRaisesRegex(ValueError, "non-empty"):
                encoder.encode_image(images[:0])

    def test_fixed_size_image_features_match_transformers(self):
        from transformers import SiglipConfig, SiglipImageProcessor, SiglipModel

        config = SiglipConfig(
            text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=8),
            vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                               num_attention_heads=4, image_size=4, patch_size=2),
        )
        model = SiglipModel(config).eval()
        processor = SiglipImageProcessor(size={"height": 4, "width": 4})
        images = torch.linspace(0, 1, 9 * 3 * 4 * 4).reshape(9, 3, 4, 4)
        with patch("transformers.AutoModel.from_pretrained", return_value=model), \
                patch("transformers.AutoTokenizer.from_pretrained"), \
                patch("transformers.AutoImageProcessor.from_pretrained", return_value=processor):
            encoder = SigLIPNetwork("fake", device="cpu")
            actual = encoder.encode_image(images)
            processed = processor(images=images, do_rescale=False, return_tensors="pt")
            with torch.no_grad():
                expected = model.get_image_features(**processed)
                if not isinstance(expected, torch.Tensor):
                    expected = expected.pooler_output
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            self.assertEqual(actual.shape, (9, 16))

    @unittest.skipUnless(torch.cuda.is_available(), "FeatureExtractor requires CUDA")
    def test_feature_extractor_writes_siglip_features_and_segmentation(self):
        from transformers import Siglip2Config, Siglip2ImageProcessor, Siglip2Model
        from preprocessor.feature_extractor import FeatureExtractor

        config = Siglip2Config(
            text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=8),
            vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                               num_attention_heads=4, num_patches=4, patch_size=2),
        )
        images = np.random.default_rng(42).random((2, 3, 4, 4), dtype=np.float32)
        seg_map = np.array([[0, 1], [1, -1]], dtype=np.int32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "SAM").mkdir()
            np.save(path / "SAM" / "frame.npy",
                    {"seg_images": {"l": images}, "seg_maps": {"l": seg_map}})
            with patch("transformers.AutoModel.from_pretrained", return_value=Siglip2Model(config)), \
                    patch("transformers.AutoTokenizer.from_pretrained"), \
                    patch("transformers.AutoImageProcessor.from_pretrained",
                          return_value=Siglip2ImageProcessor(patch_size=2, max_num_patches=4)):
                encoder = SigLIPNetwork("fake")
                FeatureExtractor(directory, encoder).create_features("frame", method="siglip")
            folder = path / "features" / "l" / "siglip"
            features = np.load(folder / "frame_feats.npy")
            self.assertEqual(features.shape, (2, 16))
            self.assertEqual(features.dtype, np.float16)
            np.testing.assert_array_equal(np.load(folder / "frame_seg_map.npy", allow_pickle=True).item()["l"], seg_map)


if __name__ == "__main__":
    unittest.main()

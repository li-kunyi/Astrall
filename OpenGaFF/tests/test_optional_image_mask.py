import ast
import unittest
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from arguments import ModelParams


ROOT = Path(__file__).resolve().parents[1]


def function_node(filename, name):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def run_statements(statements, namespace):
    module = ast.fix_missing_locations(ast.Module(body=statements, type_ignores=[]))
    exec(compile(module, "<training statements>", "exec"), namespace)


def find_assignment(node, name):
    return next(
        item for item in ast.walk(node)
        if isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in item.targets)
    )


def is_not_none_test(test, name):
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == name
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and isinstance(test.comparators[0], ast.NameConstant)
        and test.comparators[0].value is None
    )


class FakeImage:
    device = "cpu"

    def __init__(self, selection=None):
        self.selection = selection

    def __getitem__(self, key):
        return FakeImage(selection=key)


class FakeMask:
    def __init__(self, valid=True):
        self.valid = valid

    def to(self, device):
        return self

    def cuda(self):
        return self

    def __getitem__(self, key):
        return self

    def any(self):
        return self.valid


class OptionalImageMaskTests(unittest.TestCase):
    def test_argument_defaults_to_false_and_can_be_enabled(self):
        parser = ArgumentParser()
        params = ModelParams(parser)
        for arguments, expected in (([], False), (["--image_mask"], True)):
            args = parser.parse_args(arguments)
            self.assertEqual(args.image_mask, expected)
            self.assertEqual(params.extract(args).image_mask, expected)

    def test_training_modes_load_only_when_enabled(self):
        for filename in ("train.py", "train_light.py"):
            for name in ("training", "training_semantic"):
                assignment = find_assignment(function_node(filename, name), "image_mask")
                for enabled in (False, True):
                    with self.subTest(filename=filename, training=name, enabled=enabled):
                        mask = FakeMask()
                        loader = Mock(return_value=mask)
                        namespace = {
                            "dataset": SimpleNamespace(image_mask=enabled),
                            "viewpoint_cam": object(),
                            "image": FakeImage(),
                            "load_image_mask": loader,
                        }
                        run_statements([assignment], namespace)
                        self.assertIs(namespace["image_mask"], mask if enabled else None)
                        self.assertEqual(loader.call_count, int(enabled))

    def test_appearance_loss_uses_full_image_or_masked_pixels(self):
        for filename in ("train.py", "train_light.py"):
            training = function_node(filename, "training")
            loop = next(node for node in training.body if isinstance(node, ast.For))
            crop_start = next(
                index for index, node in enumerate(loop.body)
                if isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Attribute)
                and isinstance(node.test.left.value, ast.Name)
                and node.test.left.value.id == "opt"
                and node.test.left.attr == "margin"
                and isinstance(node.test.ops[0], ast.Gt)
            )
            ssim_end = next(
                index for index, node in enumerate(loop.body)
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "ssim_value" for target in node.targets)
            )
            for margin in (0, 1):
                for enabled in (False, True):
                    with self.subTest(filename=filename, margin=margin, enabled=enabled):
                        image = FakeImage()
                        gt_image = FakeImage()
                        mask = FakeMask() if enabled else None
                        l1 = Mock(return_value=1)
                        ssim = Mock(return_value=1)
                        namespace = {
                            "image": image,
                            "gt_image": gt_image,
                            "image_mask": mask,
                            "opt": SimpleNamespace(margin=margin),
                            "viewpoint_cam": SimpleNamespace(image_name="test.png"),
                            "l1_loss": l1,
                            "ssim": ssim,
                        }
                        run_statements(loop.body[crop_start:ssim_end + 1], namespace)
                        self.assertIs(ssim.call_args[1]["mask"], mask)
                        if enabled:
                            self.assertIs(l1.call_args[0][0].selection[1], mask)
                        else:
                            self.assertIs(l1.call_args[0][0], namespace["image_crop"])
                            self.assertIs(l1.call_args[0][1], namespace["gt_image_crop"])

    def test_empty_enabled_mask_after_cropping_raises(self):
        for filename in ("train.py", "train_light.py"):
            training = function_node(filename, "training")
            guard = next(
                node for node in ast.walk(training)
                if isinstance(node, ast.If)
                and is_not_none_test(node.test, "image_mask_crop")
                and any(isinstance(child, ast.Raise) for child in ast.walk(node))
            )
            with self.subTest(filename=filename):
                with self.assertRaisesRegex(ValueError, "no valid pixels"):
                    run_statements([guard], {
                        "image_mask_crop": FakeMask(valid=False),
                        "viewpoint_cam": SimpleNamespace(image_name="test.png"),
                    })

    def test_feature_validity_without_and_with_image_mask(self):
        for filename in ("train.py", "train_light.py"):
            training = function_node(filename, "training")
            assignment = find_assignment(training, "feature_valid_mask")
            for image_mask, expected in ((None, {1, 2}), ({2, 3}, {2})):
                with self.subTest(filename=filename, image_mask=image_mask):
                    namespace = {"valid_mask": {1, 2}, "feature_image_mask": image_mask}
                    run_statements([assignment], namespace)
                    self.assertEqual(namespace["feature_valid_mask"], expected)

    def test_semantic_validity_without_and_with_image_mask(self):
        for filename in ("train.py", "train_light.py"):
            semantic = function_node(filename, "training_semantic")
            guard = next(
                node for node in ast.walk(semantic)
                if isinstance(node, ast.If)
                and is_not_none_test(node.test, "image_mask")
                and any(
                    isinstance(child, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "valid_mask" for target in child.targets)
                    for child in node.body
                )
            )
            for image_mask, expected in ((None, {1, 2}), ({2, 3}, {2})):
                with self.subTest(filename=filename, image_mask=image_mask):
                    namespace = {"valid_mask": {1, 2}, "image_mask": image_mask}
                    run_statements([guard], namespace)
                    self.assertEqual(namespace["valid_mask"], expected)


if __name__ == "__main__":
    unittest.main()

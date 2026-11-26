#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, ArgumentTypeError, Namespace
import sys
import os


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise ArgumentTypeError(f"Expected a boolean value, got {value!r}.")


class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = _parse_bool if isinstance(value, bool) else type(value)
            value = value if not fill_none else None 
            if shorthand:
                group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 0
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._depths = ""
        self._resolution = -1
        self._white_background = False
        self.train_test_exp = False
        self.data_device = "cuda"
        self.eval = False
        
        self._language_features_name = "language_features"
        self._feature_level = 2
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        g.im_path = os.path.join(g.source_path, "preprocess/features")
        g.lf_path = os.path.join(g.source_path, "preprocess/features")
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 10_000
        self.stage1_resolution = 8
        self.stage2_resolution = 1
        self.stage3_resolution = 1
        self.num_blocks = 32
        self.block_strategy = "opacity"  # or "divide"
        self.block_overlap = 0
        self.block_iterations = 30_000  # each block training
        self.finetune_iterations = 45_000
        self.visibility_batch_size = 100_000
        self.merge_voxel_size = 0.1
        self.position_lr_init =  0.000005
        self.position_lr_final = 0.0000005
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 10_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.cam_rotation_lr = 0.0005
        self.cam_translation_lr = 0.001

        self.ins_feature_lr = 0.005
        self.mlp_lr = 0.001

        self.percent_dense = 0.001
        self.lambda_dssim = 0.2
        self.denoise_gt_image = False
        self.lambda_wavelet_detail = 0.
        self.wavelet_noise_multiplier = 3.0
        self.wavelet_noise_floor = 0.01
        self.lambda_normal = 0.02
        self.lambda_alpha = 0.5
        
        self.depth_normal_from_iter = 2000  # each block training
        self.densification_interval = 100  # each block training
        self.opacity_reset_interval = 30_000  # each block training
        self.densify_from_iter = 3000  # each block training
        self.densify_until_iter = 30_000  # each block training
        self.finetune_densify_from_iter = 15_000
        self.finetune_densify_until_iter = 30_000
        self.densify_grad_threshold = 0.0008  # 0.0002 if abs_grad = False

        self.abs_grad = True
        self.random_background = True
        self.optimizer_type = "default"
        self.densify = True

        self.use_preprocessed_feature = True
        self.use_mlp = True
        self.pe_type = "fourier"
        
        self.use_light_refinement = True
        self.light_refine_lr_init_1 = 0.005
        self.light_refine_lr_final_1 = 0.0005
        self.light_refine_lr_init_2 = 0.0005
        self.light_refine_lr_final_2 = 0.00005
        self.light_refine_lr_init_3 = 0.00005
        self.light_refine_lr_final_3 = 0.0000005

        self.lambda_ins = 0.01
        self.lambda_cons = 0.1
        self.lambda_scaling = 10.0

        self.gt_depth = True
        self.lambda_gt_depth = 1.0
        self.lambda_gt_depth_normal = 0.05
        self.gt_depth_lr = 0.05

        # Stage 2: Semantic Training
        self.use_rgb = False
        self.use_geometry = False
        self.random_init = True  # slots init

        self.attn_lr = 1e-3

        self.semantic_iterations = 10000

        self.lambda_ent = 0.001

        self.ins_feature_dim = 16
        self.vl_feature_dim = 512
        self.slot_num = 128  # only used if random_init is True
        self.hidden_dim = 64
        self.vl_slot_dim = 512

        self.verbose = True
        self.image_mask = False

        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)

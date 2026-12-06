import pathlib, datetime, zoneinfo, argparse
import math

from libraries.utilities import ExLog


class BaseConfig:
    # https://stackoverflow.com/a/52403318/14298786
    def StrToBool(value: str):
        if isinstance(value, bool):
            return value
        if value.lower() in {"false", "f", "0", "no", "n"}:
            return False
        elif value.lower() in {"true", "t", "1", "yes", "y"}:
            return True
        raise ValueError(f"{value} is not a valid boolean value")

    def __init__(self, parser: argparse.ArgumentParser):
        ExLog(f"default config: {vars(self)}")
        for key, default_value in vars(self).items():
            if type(default_value) == bool:
                parser.add_argument(
                    "--" + key,
                    type=BaseConfig.StrToBool,
                    default=default_value,
                )
            else:
                parser.add_argument(
                    "--" + key,
                    type=type(default_value),
                    default=default_value,
                )

    def extract(self, args: argparse.Namespace):
        for key, new_value in vars(args).items():
            if key in vars(self):
                old_value = getattr(self, key)
                if old_value != new_value:
                    ExLog(f"modified argument: {key} ({old_value} -> {new_value})")
                setattr(self, key, new_value)
        ExLog(f"modified config: {vars(self)}")


class TracerConfig(BaseConfig):
    def __init__(self, parser: argparse.ArgumentParser = None):

        # [NVS Dataset]

        self.NVS_DATASET_PATH: pathlib.Path = pathlib.Path(
            f"./ENTER_YOUR_NVS_DATASET_PATH"
        )
        self.NVS_CAMERA_SPLIT: str = ""
        self.NVS_EVAL_SPLIT: str = "test"

        # [real datasets / scenes]

        self.DATASET_IS_SYNTHETIC: bool = False

        # [PBR material recovery]
        self.PBR_ENABLED: bool = False
        self.PBR_USE_LEGACY_DATASET: bool = False
        self.PBR_STAGE: int = 0
        self.PBR_ITERATIONS: int = 400
        self.PBR_SPP: int = 256
        self.PBR_METALLIC_DEFAULT: float = 0.0
        self.PBR_METALLIC_STAGE2_INITIAL: float = 0.05
        self.PBR_ROUGHNESS_DEFAULT: float = 0.5
        self.PBR_LAMBDA_BASECOLOR: float = 1.0
        self.PBR_LAMBDA_ROUGHNESS: float = 0.5
        self.PBR_LAMBDA_METALLIC: float = 1.0
        self.PBR_LAMBDA_RENDER: float = 0.0
        self.PBR_RENDER_SPACE: str = "pq"
        self.PBR_MATERIAL_PARAMETERIZATION: str = "logits"
        self.PBR_MATERIAL_STEP_BOUND: float = 0.0
        self.PBR_TRAIN_FRAME_IDS: str = ""
        self.PBR_RAY_BATCH_VIEWS: int = 1
        self.PBR_CACHE_CALIBRATION: str = ""
        self.PBR_CHECK_RENDER_GRADIENT: bool = False
        self.PBR_LAMBDA_SMOOTH: float = 0.0

        # [PBR path tracing]
        self.PBR_PT_USE_DISNEY_SAMPLING: bool = True
        self.PBR_PT_LAMBERT_SHADING: bool = False
        self.PBR_PT_USE_NEE: bool = True
        self.PBR_PT_USE_MIS: bool = True
        self.PBR_PT_EXCLUDE_SHADOW_SOURCE: bool = True
        self.PBR_PT_EXCLUDE_SHADOW_TARGET: bool = True
        self.PBR_PT_SHADOW_TMIN: float = 1.0e-5
        self.PBR_PT_USE_RUSSIAN_ROULETTE: bool = True
        self.PBR_PT_RR_START_BOUNCE: int = 3
        self.PBR_PT_LIGHT_SAMPLES: int = 1
        self.PBR_PT_EMITTER_THRESHOLD: float = 0.1
        self.PBR_PT_SAVE_DECOMPOSITION: bool = True
        self.PBR_PT_SPP: int = 1024
        self.PBR_PT_BOUNCE_LIMIT: int = 7
        self.PBR_PT_FRAME_IDS: str = ""
        self.PBR_KITCHEN_LIGHTBALL_CENTER: str = "1,0,2.25"
        self.PBR_KITCHEN_WINDOW_CLIP: bool = False
        self.PBR_PT_RENDER_NOBOUNCE: bool = True
        self.PBR_PT_RENDER_SINGLEBOUNCE: bool = True
        self.PBR_PT_RENDER_PATH_TRACING: bool = True

        # [training]

        # self.ITERATION: int = 6400
        self.ITERATION: int = 30000

        # [learning rate]

        self.LEARNING_RATE_MULTIPLE: float = 1.0

        # https://github.com/graphdeco-inria/gaussian-splatting/blob/main/arguments/__init__.py
        # original 3DGS: self.position_lr_init = 0.00016
        #                self.position_lr_final = 0.0000016
        #                self.position_lr_delay_mult = 0.01
        self.LEARNING_RATE_POSITION: float = 0.000016
        self.LEARNING_RATE_SCALE: float = 0.005
        self.LEARNING_RATE_QUATERNION: float = 0.001
        self.LEARNING_RATE_OPACITY: float = 0.05
        self.LEARNING_RATE_RADIANCE: float = 0.01

        self.LEARNING_RATE_EMISSIVE: float = 0.05

        # [optimize albedo]

        self.ITERATION_OPTIMIZE_ALBEDO: int = 400

        self.N_SPP_OPTIMIZE_ALBEDO: int = 16

        self.LEARNING_RATE_ALBEDO: float = 0.05
        self.LEARNING_RATE_ROUGHNESS: float = 0.05
        self.LEARNING_RATE_METALLIC: float = 0.05

        # [training]

        self.SAVE_ITER0_RENDERS: bool = True
        self.SAVE_FINAL_TSDF: bool = True
        self.RECORD_TRAINING_TRACE: bool = False

        # [loss]

        self.LOSS_OVERALL_RADIANCE: float = 1.0

        self.LOSS_LAMBDA_DSSIM: float = 0.2
        self.LOSS_ALPHA_CHANNEL_SUPERVISION: float = (
            0.1  # TODO can add this later, but should not start from iter0
        )

        self.LOSS_EMISSIVE_MASK_SUPERVISION: float = 0.1

        self.LOSS_NORMAL_SUPERVISION: float = 0.00
        self.NORMAL_SUPERVISION_START_FROM_ITER: int = 3_000

        self.LOSS_DEPTH_SUPERVISION: float = 0.00
        self.DEPTH_SUPERVISION_START_FROM_ITER: int = 3_000

        self.LOSS_NORMAL_CONSISTENCY: float = 0.00
        self.NORMAL_CONSISTENCY_START_FROM_ITER: int = 3_000

        # [EAG-PT ply]

        self.EAG_PLY_PATH: pathlib.Path = pathlib.Path(f"./ENTER_YOUR_EAG_PLY_PATH")

        # [Scene Editing]

        self.I_SCENE_EDITING_SCENARIO: int = 0

        # [Output]

        self.OUTPUT_FOLDER_SUFFIX: str = ""

        # [Light Baking]

        self.LIGHT_BAKING_TRAINSET_PATH_TRACED_FOLDER: pathlib.Path = pathlib.Path(
            f"./ENTER_YOUR_FOLDER"
        )

        self.RENDER_FOR_LIGHT_BAKING: bool = False

        self.RENDER_TRAIN_SET_AND_BAKE_LIGHT_INTO_2D_GAUSSIANS_0_BOUNCE: bool = False

        # [TSDF Mesh Export]

        # for general indoor scenes
        self.TSDF_MESH_EXPORT_DEPTH_TRUNC: float = 8.0
        self.TSDF_MESH_EXPORT_MESH_RESOLUTION: float = 256
        self.TSDF_MESH_EXPORT_NUM_CLUSTERS: int = 50

        # # for lightball
        # self.TSDF_MESH_EXPORT_DEPTH_TRUNC: float = 2.0
        # self.TSDF_MESH_EXPORT_MESH_RESOLUTION: float = 256
        # self.TSDF_MESH_EXPORT_NUM_CLUSTERS: int = 1

        # [Path Tracing cameras selection]

        self.SELECTED_CAMERAS_TO_PATH_TRACING_A: int = -1
        self.SELECTED_CAMERAS_TO_PATH_TRACING_B: int = -1

        # [ConfigBase]

        super().__init__(parser=parser)

    def process(self):
        if not math.isfinite(self.PBR_PT_SHADOW_TMIN) or self.PBR_PT_SHADOW_TMIN < 0.0:
            raise ValueError("PBR_PT_SHADOW_TMIN must be finite and nonnegative.")

        # [time]

        self.TIME_PREFIX_STR = datetime.datetime.now(
            tz=zoneinfo.ZoneInfo("Asia/Shanghai")
        ).strftime("%y%m%d-%H%M%S")

        # [downsampling for EFT dataset]

        if "EFT" in str(self.NVS_DATASET_PATH):
            self.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA: float = 1024.0 / 540.0
        else:
            self.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA: float = 1.0

        # [mine]

        self.NVS_DATASET_TRANSFORMS_JSON_PATH: pathlib.Path = (
            self.NVS_DATASET_PATH / "transforms.json"
        )

        self.NVS_DATASET_TRANSFORMS_TRAIN_JSON_PATH: pathlib.Path = (
            self.NVS_DATASET_PATH / "transforms_train.json"
        )
        self.NVS_DATASET_TRANSFORMS_TEST_JSON_PATH: pathlib.Path = (
            self.NVS_DATASET_PATH / "transforms_test.json"
        )

        # [iteration]

        self.ITERATIONS_TO_EVALUATE: list[int] = [
            # 400,
            # 1000,
            # 3000,
            # 15000,
            self.ITERATION,
        ]
        self.ITERATIONS_TO_SAVE: list[int] = [
            # 400,
            # 1000,
            # 3000,
            # 15000,
            self.ITERATION,
        ]

        self.ITERATIONS_TO_SAVE_OPTIMIZE_ALBEDO: list[int] = [
            # 400,
            # 800,
            # 1600,
            self.ITERATION_OPTIMIZE_ALBEDO,
        ]
        self.ITERATIONS_TO_EVALUATE_OPTIMIZE_ALBEDO: list[int] = [
            # 400,
            # 800,
            # 1600,
            self.ITERATION_OPTIMIZE_ALBEDO,
        ]

        # [output]

        self.ADD_OUTPUT_PREFIX: bool = False

        if self.ADD_OUTPUT_PREFIX:
            self.OUTPUT_FOLDER_PATH: pathlib.Path = pathlib.Path(
                f"./_output/{self.TIME_PREFIX_STR}{f'_{self.OUTPUT_FOLDER_SUFFIX}' if self.OUTPUT_FOLDER_SUFFIX != '' else ''}/"
            )
        else:
            self.OUTPUT_FOLDER_PATH: pathlib.Path = pathlib.Path(
                f"./_output/{f'{self.OUTPUT_FOLDER_SUFFIX}' if self.OUTPUT_FOLDER_SUFFIX != '' else ''}/"
            )

        self.OUTPUT_FOLDER_PATH.mkdir(parents=True, exist_ok=True)

        # [config]

        ExLog(f"processed config: {vars(self)=}")

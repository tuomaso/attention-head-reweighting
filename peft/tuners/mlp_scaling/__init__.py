from peft.utils import register_peft_method

from .config import MlpScalingConfig
from .model import MlpScalingModel

__all__ = ["MlpScalingConfig", "MlpScalingModel"]

# Prefix has no trailing "_" so it matches the `mlp_scaling` ParameterDict on both save and
# load - see the detailed note in peft/tuners/ahr/__init__.py.
register_peft_method(
    name="mlp_scaling", config_cls=MlpScalingConfig, model_cls=MlpScalingModel, prefix="mlp_scaling"
)

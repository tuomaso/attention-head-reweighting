from peft.utils import register_peft_method

from .config import HeadMaskingConfig
from .model import HeadMaskingModel

__all__ = ["HeadMaskingConfig", "HeadMaskingModel"]

# Prefix has no trailing "_" so it matches the `head_masking` ParameterDict on both save and
# load - see the detailed note in peft/tuners/ahr/__init__.py.
register_peft_method(
    name="head_masking", config_cls=HeadMaskingConfig, model_cls=HeadMaskingModel, prefix="head_masking"
)

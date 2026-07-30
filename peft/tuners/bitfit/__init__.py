from peft.utils import register_peft_method

from .config import BitFitConfig
from .model import BitFitModel


__all__ = ["BitFitConfig", "BitFitModel"]

register_peft_method(name="bitfit", config_cls=BitFitConfig, model_cls=BitFitModel)

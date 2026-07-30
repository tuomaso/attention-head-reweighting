from peft.utils import register_peft_method

from .config import AHRConfig
from .model import AHRModel

__all__ = ["AHRConfig", "AHRModel"]

# The prefix deliberately has no trailing "_" (the default would be "ahr_"). The adapter weights
# live in a ParameterDict named `ahr`, so parameters are called "...ahr.<adapter>". The prefix is
# what `get_peft_model_state_dict` filters on when saving, and what
# `_insert_adapter_name_into_state_dict` matches on when loading - and since saving strips the
# trailing ".<adapter>", the prefix must still match the stripped key "...ahr". An "ahr_" prefix
# saves an empty checkpoint; an "ahr." prefix saves correctly but fails to reload.
register_peft_method(name="ahr", config_cls=AHRConfig, model_cls=AHRModel, prefix="ahr")

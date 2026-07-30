from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class MlpScalingConfig(PeftConfig):
    """Configuration for MlpScalingModel.

    Adds one learnable scalar per MLP block that rescales the block output:
        mlp_out -> (1 + a) * mlp_out

    This results in just 1 trainable parameter per transformer layer — fewer than any
    attention-based method like AHR (which uses num_heads per layer).

    Args:
        target_modules: Regex or list of module name fragments identifying MLP blocks.
            If not provided, defaults to common names ("mlp", "ffn", "feed_forward").
        modules_to_save: Optional modules to mark trainable alongside the scalars.
        init_value: Initial value for each scaling parameter a (default 0.0 giving identity initially).
    """

    target_modules: Optional[Union[list[str], str]] = field(default=None)
    modules_to_save: Optional[Union[list[str], str]] = field(default=None)
    init_value: float = field(default=0.0)

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.MLP_SCALING

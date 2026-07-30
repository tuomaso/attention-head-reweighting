from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class HeadMaskingConfig(PeftConfig):
    """Configuration for HeadMaskingModel.

    Adds one learnable scalar per attention head that directly multiplies the head output:
        A_out_head -> a_h * A_out_head

    Unlike AHR (which uses 1 + a_h), the parameter IS the multiplier, so L1/L2
    regularization pushes values toward zero, effectively pruning heads that don't contribute.

    Args:
        target_modules: Regex or list of module name fragments identifying multi-head attention blocks.
            Defaults to common HF names ("self_attn", "attn").
        modules_to_save: Optional modules to mark trainable alongside the scalars.
        init_value: Initial value for each mask parameter a_h (default 1.0 = identity).
        apply_to: Which projection to rescale. Currently only "output" is supported.
    """

    target_modules: Optional[Union[list[str], str]] = field(default=None)
    modules_to_save: Optional[Union[list[str], str]] = field(default=None)
    init_value: float = field(default=1.0)
    apply_to: str = field(default="output")

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.HEAD_MASKING
        if self.apply_to not in {"output"}:
            raise ValueError("HeadMaskingConfig.apply_to currently only supports 'output'")

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class AHRConfig(PeftConfig):
    """Configuration for AHRModel (Attention Head Reweighting).

    Adds one learnable scalar per attention head that rescales the head output:
        A_out_head -> (1 + a_h) * A_out_head

    Args:
        target_modules: Regex or list of module name fragments that identify multi-head attention blocks
            (modules whose submodules include the projection producing per-head outputs). If not provided, we try
            common attribute names used in HF models ("self_attn", "attn"). Supplying is recommended for uncommon
            architectures.
        modules_to_save: Optional modules to mark trainable alongside the scalars.
        init_value: Initial value for each scaling parameter a_h (default 0.0 giving identity initially).
        apply_to: Which projection to rescale. Choices: "output" (default) scales after the output projection;
            "value" scales value head outputs before they are combined; currently only "output" implemented.
    """

    target_modules: Optional[Union[list[str], str]] = field(default=None)
    modules_to_save: Optional[Union[list[str], str]] = field(default=None)
    init_value: float = field(default=0.0)
    apply_to: str = field(default="output")

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.AHR
        if self.apply_to not in {"output"}:
            raise ValueError("AHRConfig.apply_to currently only supports 'output'")

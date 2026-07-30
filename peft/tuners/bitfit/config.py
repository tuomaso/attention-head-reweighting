from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class BitFitConfig(PeftConfig):
    """
    Configuration class for BitFit (Bias-terms Fine-tuning).

    Only bias parameters of the targeted modules are made trainable. All other parameters are frozen.
    See https://arxiv.org/abs/2106.10199.

    Args:
        target_modules (`Optional[Union[List[str], str]]`):
            Module names or regex patterns to apply bias tuning to. If None, all modules with a bias
            attribute are targeted.
        exclude_modules (`Optional[Union[List[str], str]]`):
            Module names or regex patterns to exclude from bias tuning.
        modules_to_save (`Optional[Union[List[str], str]]`):
            List of modules to be set as fully trainable and saved in the final checkpoint.
    """

    target_modules: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            "help": (
                "List of module names or regex expression of the module names to apply BitFit to. "
                "For example, '.*attention.*' or '.*mlp.*'. "
                "If not specified, all modules with a bias parameter are targeted."
            ),
        },
    )
    exclude_modules: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={"help": "List of module names or regex patterns to exclude from BitFit."},
    )
    modules_to_save: Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            "help": "List of modules to be set as trainable and saved in the final checkpoint. "
            "For example, the final classification head."
        },
    )

    def __post_init__(self):
        super().__post_init__()
        self.peft_type = PeftType.BITFIT

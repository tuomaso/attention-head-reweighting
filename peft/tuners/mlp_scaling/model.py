from __future__ import annotations

from typing import Optional

from torch.nn import Module

from peft.config import PeftConfig
from peft.tuners.tuners_utils import BaseTuner

from .layer import MlpScalingLayer


class MlpScalingModel(BaseTuner):
    """Attach per-MLP-block output scaling parameters.

    Wraps each target MLP module and scales its output by (1 + a), where a is a single learnable
    scalar per adapter. This gives 1 trainable parameter per transformer layer.
    """

    # Must match the `mlp_scaling` ParameterDict name so state-dict filtering picks the
    # adapter weights up - see the note in this package's __init__.py.
    prefix: str = "mlp_scaling"
    tuner_layer_cls = MlpScalingLayer
    # Targets come from the config (see `_prepare_adapter_config`), not a per-architecture mapping.
    target_module_mapping: dict[str, list[str]] = {}

    def _prepare_adapter_config(self, peft_config: PeftConfig, model_config: dict) -> PeftConfig:
        if peft_config.target_modules is None:
            peft_config.target_modules = ["mlp", "ffn", "feed_forward"]
        return peft_config

    def _create_new_module(self, peft_config: PeftConfig, target: Module, adapter_name: str) -> Module:
        if not isinstance(target, MlpScalingLayer):
            new_module = MlpScalingLayer(target, adapter_name, init_value=peft_config.init_value)
        else:
            new_module = target
            new_module.update_layer(adapter_name, peft_config.init_value)
        return new_module

    def _create_and_replace(
        self,
        peft_config: PeftConfig,
        adapter_name: str,
        target: Module,
        target_name: str,
        parent: Module,
        current_key: str,
        parameter_name: Optional[str] = None,
    ) -> None:
        new_module = self._create_new_module(peft_config, target, adapter_name)
        if adapter_name != self.active_adapter:
            new_module.requires_grad_(False)
        setattr(parent, target_name, new_module)

    def _cast_adapter_dtype(self, adapter_name: str, autocast_adapter_dtype: bool = True) -> None:
        return None

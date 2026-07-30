from __future__ import annotations

from typing import Optional

from torch.nn.modules import Module

from peft.config import PeftConfig
from peft.tuners.tuners_utils import BaseTuner, check_target_module_exists

from .layer import BitFitLayer


class BitFitModel(BaseTuner):
    """
    Creates a BitFit model from a pretrained transformer model by making only bias parameters trainable.

    See: https://arxiv.org/abs/2106.10199

    Args:
        model ([`torch.nn.Module`]): The model to be adapted.
        config ([`BitFitConfig`]): The BitFit configuration.
        adapter_name (`str`): The name of the adapter, defaults to `"default"`.

    Example:

        ```py
        >>> from transformers import AutoModelForSequenceClassification
        >>> from peft import get_peft_model, BitFitConfig

        >>> peft_config = BitFitConfig()
        >>> model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
        >>> model = get_peft_model(model, peft_config)
        >>> model.print_trainable_parameters()
        ```
    """

    prefix: str = "bitfit_"
    tuner_layer_cls = BitFitLayer
    # `target_modules=None` means "every module with a bias", so there is nothing to look up here.
    target_module_mapping: dict[str, list[str]] = {}

    def _prepare_adapter_config(self, peft_config: PeftConfig, model_config: dict) -> PeftConfig:
        # target_modules=None means "all modules with a bias" — resolved during _check_target_module_exists
        return peft_config

    @staticmethod
    def _check_target_module_exists(peft_config: PeftConfig, key: str) -> bool:
        if peft_config.target_modules is None:
            # Match all modules; bias presence is checked in _create_and_replace
            return True
        return check_target_module_exists(peft_config, key)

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
        # Only wrap modules that have (or can have) a bias
        if not self._module_has_bias(target):
            return
        new_module = self._create_new_module(peft_config, target, adapter_name)
        if adapter_name != self.active_adapter:
            new_module.requires_grad_(False)
        self._replace_module(parent, target_name, new_module, target)

    @staticmethod
    def _module_has_bias(module: Module) -> bool:
        # Accept modules that already have a bias attribute or that we can infer output size for
        if isinstance(module, BitFitLayer):
            return True
        return hasattr(module, "bias") and (
            module.bias is not None
            or hasattr(module, "out_features")
            or hasattr(module, "normalized_shape")
            or hasattr(module, "num_features")
        )

    def _create_new_module(self, peft_config: PeftConfig, target: Module, adapter_name: str) -> Module:
        if not isinstance(target, BitFitLayer):
            new_module = BitFitLayer(target, adapter_name)
        else:
            new_module = target
            new_module.update_layer(target.base_layer, adapter_name)
        return new_module

    def _replace_module(self, parent: Module, child_name: str, new_module: Module, child: Module) -> None:
        setattr(parent, child_name, new_module)

    def _cast_adapter_dtype(self, adapter_name: str, autocast_adapter_dtype: bool = True) -> None:
        # BitFit biases must stay in the same dtype as the model weights to avoid dtype mismatches
        # in F.linear. Skip autocasting entirely.
        pass

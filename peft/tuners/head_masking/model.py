from __future__ import annotations

from typing import Optional

from torch import nn
from torch.nn import Module

from peft.config import PeftConfig
from peft.tuners.tuners_utils import BaseTuner

from .layer import HeadMaskingLayer


class HeadMaskingModel(BaseTuner):
    """Attach per-head mask parameters to attention output projections.

    Each adapter adds a vector a (num_heads) applied as a_h * head_output before the projection.
    Regularization drives values toward zero, pruning heads that don't contribute.
    """

    # Must match the `head_masking` ParameterDict name so state-dict filtering picks the
    # adapter weights up - see the note in this package's __init__.py.
    prefix: str = "head_masking"
    tuner_layer_cls = HeadMaskingLayer
    # Targets come from the config (see `_prepare_adapter_config`), not a per-architecture mapping.
    target_module_mapping: dict[str, list[str]] = {}

    def _prepare_adapter_config(self, peft_config: PeftConfig, model_config: dict) -> PeftConfig:
        if peft_config.target_modules is None:
            peft_config.target_modules = ["self_attn", "attn"]
        return peft_config

    def _create_new_module(self, peft_config: PeftConfig, target: Module, adapter_name: str) -> Module:
        output_linear_attr = None
        candidate_output_names = ["c_proj", "out_proj", "o_proj"]
        located_linear = None
        if not isinstance(target, nn.Linear):
            for cand in candidate_output_names:
                if hasattr(target, cand) and hasattr(getattr(target, cand), "weight"):
                    output_linear_attr = cand
                    located_linear = getattr(target, cand)
                    break
            if located_linear is None:
                raise TypeError(
                    "HeadMasking expects a linear/linear-like module with 'weight' or an attention module containing one of: "
                    + ", ".join(candidate_output_names)
                )
        linear_target = located_linear if located_linear is not None else target

        cfg = getattr(self.model, "config", None)
        if cfg is not None and hasattr(cfg, "text_config"):
            cfg = cfg.text_config

        num_heads = None
        for attr in ["num_attention_heads", "n_head", "num_heads", "encoder_attention_heads"]:
            if cfg is not None and hasattr(cfg, attr):
                num_heads = int(getattr(cfg, attr))
                break
        if num_heads is None:
            raise ValueError(
                "Could not determine number of attention heads from model.config; please set HeadMaskingConfig.target_modules explicitly"
            )

        hidden_size = None
        for attr in ["hidden_size", "n_embd", "d_model"]:
            if cfg is not None and hasattr(cfg, attr):
                hidden_size = int(getattr(cfg, attr))
                break
        if hidden_size is None:
            hidden_size = linear_target.in_features

        if hidden_size % num_heads != 0:
            raise ValueError(f"Hidden size {hidden_size} not divisible by num_heads {num_heads}")
        head_dim = hidden_size // num_heads

        in_features = getattr(linear_target, "in_features", None)
        if in_features is None and hasattr(linear_target, "weight") and linear_target.weight.dim() == 2:
            in_features = linear_target.weight.shape[1]
        if in_features != hidden_size:
            if in_features % num_heads == 0:
                head_dim = in_features // num_heads
            else:
                raise ValueError(
                    "Target linear in_features does not match hidden_size and is not divisible by num_heads"
                )

        if not isinstance(linear_target, HeadMaskingLayer):
            new_module = HeadMaskingLayer(
                linear_target,
                adapter_name,
                num_heads=num_heads,
                head_dim=head_dim,
                init_value=peft_config.init_value,
            )
        else:
            new_module = linear_target
            new_module.update_layer(adapter_name, peft_config.init_value)

        if output_linear_attr is not None and located_linear is not None:
            setattr(target, output_linear_attr, new_module)
            return target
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

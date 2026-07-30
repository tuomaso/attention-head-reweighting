# Attention Head Reweighting

This is the Official Repository for our COLM 2026 paper [Data-Efficient Adaptation of LLMs via Attention Head Reweighting](https://arxiv.org/abs/2607.13425). We propose a new extremely parameter efficient finetuning method that can improve text classification performance of LLMs by rescaling the contributions of each attention head and learning only one scalar weight per head. Our method outperforms standard baselines like LoRA when training data is limited despite having 200-1000x fewer trainable parameters.

<img src="overview_fig_v2.png" alt="Method Overview" width="750">

## Overview

The method itself (Attention Head Reweighting) is implemented as part of a local copy of the PEFT package:

You can turn any standard transformers model to an AHR model where only the head weighting parameters are tunable with the following minimal code change:

```
from transformers import AutoModelForCausalLM
from peft import AHRConfig, get_peft_model

model_name = "gpt2-xl"
model = AutoModelForCausalLM.from_pretrained(
        model_name,
    )
peft_config = AHRConfig(
            init_value=0.0,
            target_modules=["attn", "self_attn"]
        )
model = get_peft_model(model, peft_config)
```

After this the model can be used like a standard transformers model for any training/eval code.

## Setup

Running many of the results requires a token from your HuggingFace account for downloading certain models/data. Set it up with:
```
export HUGGINGFACE_TOKEN=your_hugging_face_token
```

## Quickstart - AHR finetuning

```
uv run python src/finetune_peft.py
```
This takes several command line arguments like `--dataset`(default is ag_news) and `--device` (default cuda:0).

To run the version that uses cross-validation to select hyperparameters instead(significantly slower) use:

```
uv run python src/train_crossval_peft.py
```

## Reproducing our results

Scripts are run from the repo root. Notebooks live in `notebooks/` and are run from there
(Jupyter's working directory is the notebook's own folder), so their paths are `../`-relative.

**1. Few-shot ICL baselines** → `results/baseline`
```
uv run python src/run_baseline.py --dataset ag_news --n_few_shot 10
```

**2. Finetuning results** → `results/ic_ft`
```
uv run python src/train_crossval_peft.py --dataset ag_news --n_train 10 --peft_type ahr --save_dir results/ic_ft
```
Pass `--save_dir` explicitly: this script still defaults to the old `classification/results` location.
Repeat per `--dataset`, `--n_train`, `--regularization` (`l1`, `l2`) and `--peft_type` (`ahr`, `lora`,
`adalora`, `ia3`) you want to compare.

**3. Accuracy tables and figures** — run all cells of `notebooks/result_plotter_all.ipynb`.
Reads `results/ic_ft` and `results/baseline`, writes the summary CSVs to `results/analyzed/`.

**4. Head-sparsity sweep** → `results/sparsity_sweep`
```
uv run python src/head_analysis_sweep.py --dataset ag_news --n_train 10
```
Trains one AHR model per `--l1_coefficients` value (default `0 0.005 0.01 0.02 0.03 0.04 0.05`) per seed
(`--n_seeds`, default 10) and records the per-head AHR weights alongside the test accuracy. The results
under `results/sparsity_sweep` cover ag_news, cyberbench_web_tc, emotion and sst2 at `--n_train 10 30 100`,
so reproducing them in full means running the command once per dataset/size combination.

**5. Sparsity analysis** — run all cells of `notebooks/head_analysis_sweep_results.ipynb`.
Reads `results/sparsity_sweep` and writes its figures back into the same directory.

**6. Transfer evaluation** → `results/transfer_eval`
```
uv run python src/eval_transfer.py --dataset cyberbench_web_tc --n_train 30 --peft_type ahr --save_dir results/ic_ft
```
Finetunes on one dataset and evaluates on all the others, reusing the hyperparameters that
cross-validation already selected — so **step 2 must have been run first** for the same
`--dataset`/`--n_train`/`--peft_type`, and `--save_dir` must point at those runs . One output folder per combination, named
`transfer_{peft_type}_{dataset}_{n_train}_{model}`.

Then run all cells of `notebooks/result_plotter_transfer.ipynb` to plot them.

**7. Manual head-edit sweep** → `results/manual_ahr`
```
uv run python src/eval_manual_ahr.py --weights '{(15,14): 0.5, (15,3): 0.5}' --n_seeds 3
```
Skips training entirely: it sets chosen AHR head weights by hand and evaluates the resulting model
on every dataset. `--weights` is a required dict keyed by `(layer, head)`; unlisted heads stay at 0
(no rescaling). Each invocation writes one folder. The committed results sweep both of the heads
above together over a ∈ {-1, -0.75, -0.5, -0.2, 0, 0.2, 0.5, 0.75, 1, 1.5, 2}, so reproducing them
means running the command once per value.

Then run all cells of `notebooks/plot_manual_ahr.ipynb`, which plots accuracy against a.

## License

Our AHR is implemented as part of the [PEFT package](https://github.com/huggingface/peft) (V0.20.0), of which we include a local copy for convenience. Please see the original repository for source code. 

This repository is released under the **Apache License, Version 2.0** — see
[`LICENSE`](LICENSE) for the full text.

The bundled `peft/` directory is a modified copy of
[huggingface/peft](https://github.com/huggingface/peft) v0.20.0, Copyright 2023-present
the HuggingFace Inc. team, which is Apache-2.0 licensed as well. See [`NOTICE`](NOTICE) for details of modifications.

## Cite this work
T. Oikarinen, Z. Chen, C, Siska, T.-W. Weng, C. Singh and J. Gao, Data-Efficient Adaptation of LLMs via Attention Head Reweighting, COLM 2026.

```
@inproceedings{oikarinen2026data,
  title={Data-Efficient Adaptation of LLMs via Attention Head Reweighting},
  author={Oikarinen, Tuomas and Chen, Zixiao and Siska, Charlotte and Weng, Tsui-Wei and Singh, Chandan and Gao, Jianfeng},
  booktitle={Conference on Language Modeling},
  year={2026}
}
```
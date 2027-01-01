# DPGS

This repository contains the evaluation code for DPGS in balanced and Dirichlet-imbalanced transductive few-shot learning settings. It uses pre-extracted WRN-28-10 (S2M2) features.

## Download Features

Download the [pre-extracted features from Google Drive](https://drive.google.com/file/d/1RO1X989fK97ChSfPdhjDFccyu8FWUpZy/view?usp=sharing). This is the feature package used by [PUTM](https://github.com/RashLog/PUTM), based on the [S2M2_fewshot](https://github.com/nupurkmr9/S2M2_fewshot) backbone.

Extract the archive and place the `features` folder in the repository root. Make sure `wrn_s2m2` sits directly under `DPGS/features/`.

```text
DPGS/
└── features/
    └── wrn_s2m2/
        ├── cifar/
        │   └── novel.plk
        ├── cub/
        │   └── novel.plk
        ├── mini/
        │   └── novel.plk
        └── tiered/
            └── novel.plk
```

Avoid an extra directory level such as `DPGS/features/features/`.

## Code Structure

```text
DPGS/
├── config/
│   ├── base_config.yaml
│   ├── balanced/
│   │   └── methods_config/
│   │       └── dpgs.yaml
│   └── dirichlet/
│       └── methods_config/
│           └── dpgs.yaml
├── features/                # Download separately
│   └── wrn_s2m2/
├── methods/
│   └── dpgs.py              # DPGS implementation
├── tests/
│   └── test_repro.py
├── eval.py                  # Evaluation entry point
├── FSLTask_im.py            # Feature loading and task sampling
├── utils.py
├── requirements.txt
└── README.md
```

## Requirements

DPGS requires Python 3, PyTorch, NumPy, SciPy, scikit-learn, PyYAML, and tqdm. Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Evaluation

Run all commands from the repository root. In `config/base_config.yaml`, set `DATA.dataset` to `mini`, `tiered`, `cub`, or `cifar`. Under `EVAL`, use `number_tasks` and `shots` to choose the number of tasks and shot settings.

The default configuration evaluates mini-ImageNet on 1,000 Dirichlet-imbalanced tasks per shot setting (1-shot and 5-shot). The sampler uses a fixed seed, so no `cache/` directory is required.

```bash
python eval.py
```

The evaluator automatically selects the method configuration based on `EVAL.balanced`. If you specify `--method_config` explicitly, use the matching directory as shown below.

### Dirichlet-Imbalanced Evaluation

Set `balanced: 'dirichlet'` under `EVAL` in `config/base_config.yaml`.

```bash
python eval.py --base_config config/base_config.yaml --method_config config/dirichlet/methods_config/dpgs.yaml
```

### Balanced Evaluation

Set `balanced: 'balanced'` under `EVAL` in `config/base_config.yaml`.

```bash
python eval.py --base_config config/base_config.yaml --method_config config/balanced/methods_config/dpgs.yaml
```

## Results

The terminal shows evaluation progress and summary metrics. For each shot setting, DPGS saves per-task metrics in a CSV file and the configuration and summary statistics in a JSON file under `results/`. Use `--output-dir` to save a run in a different directory.

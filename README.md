# Time-Prompt

<p align="center">
  <b>Integrated Heterogeneous Prompts for Unlocking LLMs in Time Series Forecasting</b>
</p>

<p align="center">
  <a href="#overview">Overview</a> &bull;
  <a href="#framework">Framework</a> &bull;
  <a href="#getting-started">Getting Started</a> &bull;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/pytorch-2.0+-orange.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/license-Apache_2.0-green.svg" alt="License">
  <img src="https://img.shields.io/badge/IJCNN-2026-red.svg" alt="Venue">
</p>

---

## Overview

**Time-Prompt** is a framework that activates the forecasting potential of large language models (LLMs) through:

- **Dual-path prompting** &mdash; learnable *soft prompts* guide the LLM's behavior, while textualized *hard prompts* enhance time series representations with dataset descriptions and statistical features.
- **Semantic space embedding** &mdash; patch reprogramming aligns temporal data with the LLM's vocabulary, enabling the LLM to "read" time series as if they were text.
- **Cross-modal alignment** &mdash; attention-based gating fuses temporal and textual modalities, eliminating the modality gap between time series and language.
- **LoRA fine-tuning** &mdash; efficiently adapts the frozen LLM to continuous-value forecasting with minimal trainable parameters.

We further apply Time-Prompt to **carbon emission forecasting** across global, national, and urban scales, contributing to the technical advancements aiding global carbon neutrality.

## Framework

<p align="center">
  <img src="figures/framework.png" width="90%" alt="Time-Prompt Framework">
</p>

The pipeline consists of four stages:
1. **Hard Prompt Construction** &ndash; extract dataset descriptions and statistical features (min, max, mean, std, trend, lags) from the input time series to form textualized prompts.
2. **Soft Prompt Selection** &ndash; retrieve the top-k most relevant learnable prompts from a shared prompt pool based on input similarity.
3. **Semantic Space Embedding & Cross-Modal Alignment** &ndash; embed patches into the LLM space via reprogramming, then align hard/soft prompts with time series through cross-attention and adaptive gating fusion.
4. **LLM Forecasting with LoRA** &ndash; feed the fused representation into a LoRA-adapted GPT-2 backbone and project to the prediction horizon.

## Getting Started

### Requirements

- Python >= 3.10
- PyTorch >= 2.0 (install separately for your CUDA / CPU environment)

```bash
pip install -r requirements.txt
```

### Data Preparation

Download datasets and place them under `./data/`:

```
data/
  ETT/
    ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv
  electricity/
    ECL.csv
  exchange_rate/
    exchange_rate.csv
  illness/
    ILI.csv
  traffic/
    traffic.csv
  weather/
    weather.csv
  carbon/
    chinaCarbon.csv
    worldCarbon.csv
```

Public benchmark datasets can be obtained from [TSLib](https://github.com/thuml/Time-Series-Library). Carbon emission datasets (`chinaCarbon`, `worldCarbon`) are derived from [Carbon Monitor](https://carbonmonitor.org/).

### Training & Testing

```bash
# ETTh1 (default configuration)
python main.py --data ETTh1

# China carbon emission forecasting
python main.py --data chinaCarbon

# Custom prediction horizon
python main.py --data ETTh1 --pred_len 192

# Use local GPT-2 weights
python main.py --data ETTh1 --llm_path /path/to/local/gpt2

# Test only (load from checkpoint)
python main.py --data ETTh1 --is_training 0
```

Outputs are saved to:
- `./outputs/checkpoints/` &ndash; model weights
- `./outputs/results/` &ndash; prediction & metric files
- `./outputs/logs/` &ndash; training logs & configs

### Supported Datasets

| Dataset | Variables | Freq | Split | Source |
|---------|:---------:|:----:|:-----:|--------|
| ETTh1/h2 | 7 | 1h | 12/4/4 months | [TSLib](https://github.com/thuml/Time-Series-Library) |
| ETTm1/m2 | 7 | 15min | 12/4/4 months | [TSLib](https://github.com/thuml/Time-Series-Library) |
| Weather | 21 | 10min | 70/10/20% | [TSLib](https://github.com/thuml/Time-Series-Library) |
| ECL | 321 | 1h | 70/10/20% | [TSLib](https://github.com/thuml/Time-Series-Library) |
| Traffic | 862 | 1h | 70/10/20% | [TSLib](https://github.com/thuml/Time-Series-Library) |
| Exchange | 8 | 1d | 70/10/20% | [TSLib](https://github.com/thuml/Time-Series-Library) |
| ILI | 7 | 1w | 70/10/20% | [TSLib](https://github.com/thuml/Time-Series-Library) |
| chinaCarbon | 7 | 1d | 70/10/20% | [Carbon Monitor](https://carbonmonitor.org/) |
| worldCarbon | 8 | 1d | 70/10/20% | [Carbon Monitor](https://carbonmonitor.org/) |
| munichCarbon | 1 | 10min | 70/10/20% | Self-collected (not public) |

## Project Structure

```
Time-Prompt/
  main.py                 # Entry point with argument parser
  configs/
    dataset_configs.py    # Dataset presets (paths, channels, horizons)
  data_provider/
    data_factory.py       # DataLoader factory
    data_loader.py        # ETT / Custom dataset classes
  models/
    TimePrompt.py         # Main model (GPT-2 + LoRA + dual prompting)
    common.py             # GPT-2 loading utilities
  layers/
    Align.py              # Reprogramming, CrossAlign, AdaptiveFusion
    Embed.py              # PatchEmbedding, TokenEmbedding
    Prompt.py             # HardPrompt, SoftPrompt
    StandardNorm.py       # RevIN normalization
    Utils.py              # FlattenHead
  exp/
    exp_long_term_forecasting.py  # Training & testing loop
  prompts/                # Dataset description files for hard prompts
  utils/
    experiment.py         # Helper functions
    metrics.py            # MSE, MAE, RMSE, MAPE, MSPE
    timefeatures.py       # Time feature extraction (from GluonTS)
    tools.py              # EarlyStopping
```

## Acknowledgements

We thank the open-source community and prior work that informed our research, including [Time-LLM](https://github.com/KimMeen/Time-LLM), [S2IP-LLM](https://github.com/panzijie825/S2IP-LLM), [TimeCMA](https://github.com/liuziyu77/TimeCMA), [PatchTST](https://github.com/yuqinie98/PatchTST), [TSLib](https://github.com/thuml/Time-Series-Library), and the time feature utilities from [GluonTS](https://github.com/awslabs/gluonts).

Public benchmark datasets were organized from **TSLib**. Carbon emission data was sourced from [Carbon Monitor](https://carbonmonitor.org/).

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{wang2026timeprompt,
  title     = {Time-Prompt: Integrated Heterogeneous Prompts for Unlocking LLMs in Time Series Forecasting},
  author    = {Wang, Zesen and Li, Yonggang and Lan, Lijuan},
  booktitle = {Proceedings of the International Joint Conference on Neural Networks (IJCNN)},
  year      = {2026}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).

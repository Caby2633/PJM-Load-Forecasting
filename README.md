# PJM Load Forecasting

**Short-term electricity load forecasting with peak-aware LSTM, temporal leakage evaluation and partial LTSF-Linear reproduction**  
基于 LSTM 的短期电力负荷预测：时序信息泄漏评估、峰值感知损失函数与 LTSF-Linear 论文部分复现。

This course project investigates one-hour rolling load prediction, stronger statistical baselines, controlled split diagnostics, peak-weighted MSE, seed stability, prediction horizons and model sensitivity. It also reproduces three specified Electricity benchmark experiments from Zeng et al. (AAAI 2023) and adapts the official model classes to the PJME task. This is a partial reproduction, not a replication of every experiment in the paper.

本仓库是代码与复现说明发布版，不是完整课程归档。数据、训练权重、预测记录、含个人信息的报告及结果图未随仓库分发。数据及衍生信息的发布须遵守供应方条款。请自行获取授权数据并运行实验。

## Model / 模型

![LSTM architecture](figures/LSTM_network.png)

- Single-layer, unidirectional LSTM: 24 observed hours, input size 1, hidden size 32, linear output; 4,513 trainable parameters.
- Peak-aware MSE: higher sample weights for training targets at or above the training-set 90th percentile. The extra weight is chosen on validation data under a predefined overall-MAE constraint.
- Adam, learning rate 0.001, batch size 64, up to 30 epochs, early stopping patience 5 in the main PJME neural experiments. See scripts for stage-specific settings.

## Setup / 环境

Recorded environment: Windows, Python 3.12.10, PyTorch 2.6.0+cu124. The full recorded dependency list is `requirements-lock-windows.txt`; the shorter `requirements.txt` covers the main PJME scripts. Other platforms may need compatible versions. The official upstream repository may require additional dependencies.

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Data / 数据

See [data instructions](data/README.md). Download PJME hourly estimated load for 2021–2025 from the official source. Do not redistribute raw or derived data without the relevant permission. Electricity data instructions are in [paper reproduction](paper_reproduction/README.md).

## Experiments / 复现

Run from the repository root after obtaining the data. `--device auto` chooses a supported device; `--device cuda` requires working CUDA. The `--smoke-test` option (where available) only checks execution and must not be used as a formal result.

```cmd
python src\check_data.py
python src\preprocess.py
python src\train_experiments.py --device auto
```

Replace `YOUR_V1_RUN`, `YOUR_B3_RUN`, and `YOUR_B4_RUN` in the commands below with the real folder names printed by your new formal runs. Historical default run IDs in the original scripts refer to the author's course experiment and are not included in this release. Do not rerun preprocessing between B3, B4 and C3: these stages check source file consistency.

```cmd
python src\b1_strong_baselines.py --v1-run "results\experiments\YOUR_V1_RUN"
python src\b2_leakage_control.py --device auto
python src\b3_peak_weighted_lstm.py --device auto
python src\b4_seed_robustness.py --device auto --b3-run "results\extensions\YOUR_B3_RUN"
python src\b5_multi_horizon.py --device auto
python src\b6_ablation.py --device auto
```

For the original paper runs (C2), follow [paper_reproduction/README.md](paper_reproduction/README.md). After obtaining the upstream source, run the PJME adaptation (C3):

```cmd
python src\c3_pjm_ltsf.py --device auto --b4-run "results\extensions\YOUR_B4_RUN" --repo "paper_reproduction\LTSF-Linear"
```

For initial plots use `python src\plot_results.py "results\experiments\YOUR_V1_RUN" --out figures`. To regenerate the full report plots locally, update the historical `ids` and `base` entries in `src/plot_final_report.py` to your new run IDs, copy the official C2 `result.txt` into the project root, and run `python src\plot_final_report.py --root . --out report_assets\final_figures`. The script requires an installed Chinese font. Generated plots and data stay local by default.

## Limitations / 局限

The 2025 PJME evaluation is a retrospective benchmark rather than a newly held-out external validation. The study uses load history without weather or calendar inputs. Different horizon/split experiments must not be compared as if they had identical protocols. The peak-weighted objective is an application of weighted MSE, not a claim of a novel general algorithm. Finite-seed results do not establish statistical significance.

## References and attribution / 引用与贡献

- Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). *Are Transformers Effective for Time Series Forecasting?* AAAI. [Paper](https://doi.org/10.1609/aaai.v37i9.26317) · [Official code](https://github.com/cure-lab/LTSF-Linear).
- [PJM Data Miner 2](https://dataminer2.pjm.com/).
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

AI tools assisted experiment design, code development, verification, plotting and documentation. The student performed local data acquisition, environment setup, execution and result preservation. No claim of wholly independent authorship is made. No blanket open-source license is assigned in this release pending a rights review; see the notices.

# AAAI 2023 reproduction / 论文复现

Download the official [LTSF-Linear repository](https://github.com/cure-lab/LTSF-Linear) and extract it as `paper_reproduction/LTSF-Linear/` (the folder is intentionally ignored by Git). Keep the upstream license and applicable notices. Obtain `electricity.csv` from the dataset link in the upstream README and put it in `LTSF-Linear/dataset/`. Do not redistribute the data. The expected format is a date column and 321 value columns; the local date labels differed from the paper's stated years. Preserve the original labels and record the dataset hash. See the [paper](https://arxiv.org/abs/2205.13504).

On the recorded environment, NumPy 2.x required the compatibility change `np.Inf` → `np.inf` in `utils/tools.py`; preserve a backup and record modifications. Windows runs use `--num_workers 0`. Upstream source versions and dependencies may change; record the exact commit or downloaded version before running. The core model is unchanged.

From project root:

```cmd
cd paper_reproduction\LTSF-Linear
python -u run_longExp.py --is_training 1 --root_path ./dataset/ --data_path electricity.csv --model_id Electricity_336_96 --model DLinear --data custom --features M --seq_len 336 --pred_len 96 --enc_in 321 --des Exp --itr 1 --batch_size 16 --learning_rate 0.001 --train_epochs 10 --patience 3 --num_workers 0 --gpu 0
```

Repeat with `--model Linear` and `--model NLinear`. The original experiment used seed 2021, the shared linear layers, 70/10/20 split and type1 learning rate schedule. Verify your local upstream defaults. Compare the resulting standardized-space metrics with the published Electricity 96-horizon results, not with PJME errors in MW. This protocol covers three specified experiments only. Keep checkpoints, logs, data and prediction arrays locally. For the PJME adaptation see the root README.

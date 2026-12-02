# NBA – raport de modelare optimizat

## Protocol si date

- Dataset: `C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\data\processed\games_clean2.csv`
- Meciuri: 47,161; features principale: 56
- Train / validation / test: 44,711 / 1,225 / 1,225
- Sezoane walk-forward: 2018, 2019, 2020, 2021, 2022, 2023
- Features: numai diferente numerice pre-meci `D_*`; sursa: `C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\results\eda\feature_lists.json`
- Excluse din modelul principal: toate `D_INJ_*` (acoperire rara si selectiva).
- Baseline ELO direct: p = 1 / (1 + 10^(-(D_ELO + 100) / 400)).
- Imputarea si scalarea sunt invatate exclusiv pe train-ul fiecarui fold.
- Hiperparametrii se aleg prin walk-forward in TRAIN; calibratoarele si pragurile se estimeaza din OOF TRAIN.
- Candidatul final este ales pe VALIDATION dupa `accuracy`; TEST este doar raportare.
- PyTorch / XGBoost / CatBoost folosesc GPU numai daca testul real de antrenare CUDA reuseste.
- GPU: xgb=NU, catboost=DA, torch=DA

> **Nota:** split-ul test 2025–26 a fost deja inspectat in EDA-ul anterior. Acest script nu il foloseste la tuning sau selectie, dar nu mai este un holdout complet neatins la nivelul proiectului.

## Selectia finala

Candidat ales numai pe baza VALIDATION (accuracy): **torch_logreg_raw**.
- Prag de clasificare estimat din OOF TRAIN: **0.535**
- Validation accuracy: **0.6767** (accuracy la prag 0.50: 0.6686)
- Validation AUC: **0.7314**; log-loss: **0.6031**

### Validation – ordonat dupa criteriul de selectie

| candidate                        |   threshold |   accuracy |   accuracy_at_0_50 |   balanced_accuracy |    AUC |   logloss |   brier |    ECE |    MCC |
|:---------------------------------|------------:|-----------:|-------------------:|--------------------:|-------:|----------:|--------:|-------:|-------:|
| torch_logreg_raw                 |       0.535 |     0.6767 |             0.6686 |              0.6695 | 0.7314 |    0.6031 |  0.2084 | 0.0417 | 0.3441 |
| torch_logreg_platt               |       0.505 |     0.6759 |             0.6792 |              0.6684 | 0.7314 |    0.6017 |  0.2078 | 0.0346 | 0.3423 |
| torch_mlp_platt                  |       0.505 |     0.6735 |             0.6767 |              0.666  | 0.7322 |    0.6017 |  0.2076 | 0.0224 | 0.3373 |
| torch_mlp_raw                    |       0.505 |     0.6735 |             0.6727 |              0.6635 | 0.7322 |    0.6027 |  0.2081 | 0.029  | 0.3367 |
| rf_platt                         |       0.48  |     0.6735 |             0.6678 |              0.6613 | 0.7277 |    0.6065 |  0.2095 | 0.0215 | 0.3371 |
| rf_raw                           |       0.49  |     0.6735 |             0.6751 |              0.66   | 0.7277 |    0.6064 |  0.2096 | 0.0253 | 0.3378 |
| catboost_platt                   |       0.5   |     0.6727 |             0.6727 |              0.6643 | 0.7295 |    0.605  |  0.2088 | 0.0345 | 0.3353 |
| catboost_raw                     |       0.525 |     0.6718 |             0.6759 |              0.6635 | 0.7295 |    0.6059 |  0.2093 | 0.0405 | 0.3336 |
| hgb_raw                          |       0.52  |     0.671  |             0.6727 |              0.6613 | 0.7281 |    0.6078 |  0.2101 | 0.04   | 0.3316 |
| lightgbm_raw                     |       0.505 |     0.671  |             0.6727 |              0.661  | 0.7282 |    0.6062 |  0.2095 | 0.0269 | 0.3316 |
| lightgbm_platt                   |       0.49  |     0.671  |             0.6686 |              0.661  | 0.7282 |    0.6065 |  0.2095 | 0.0323 | 0.3316 |
| hgb_platt                        |       0.475 |     0.6702 |             0.6694 |              0.6583 | 0.7281 |    0.606  |  0.2093 | 0.0292 | 0.3301 |
| et_platt                         |       0.455 |     0.6702 |             0.6686 |              0.6554 | 0.729  |    0.6044 |  0.2088 | 0.0246 | 0.3319 |
| ensemble_top3_raw                |       0.495 |     0.6694 |             0.6694 |              0.6567 | 0.7305 |    0.6042 |  0.2088 | 0.0383 | 0.3287 |
| ensemble_top3_platt              |       0.46  |     0.6694 |             0.6735 |              0.6554 | 0.7305 |    0.6026 |  0.208  | 0.0314 | 0.3294 |
| et_raw                           |       0.48  |     0.6694 |             0.671  |              0.6547 | 0.729  |    0.6052 |  0.2091 | 0.031  | 0.33   |
| mlp_platt                        |       0.51  |     0.6669 |             0.6653 |              0.6587 | 0.7285 |    0.6063 |  0.2095 | 0.0388 | 0.3236 |
| mlp_raw                          |       0.54  |     0.6661 |             0.6637 |              0.6581 | 0.7285 |    0.6095 |  0.2107 | 0.0531 | 0.322  |
| logreg_platt                     |       0.46  |     0.6645 |             0.6718 |              0.6503 | 0.7307 |    0.6018 |  0.2078 | 0.0185 | 0.3191 |
| logreg_raw                       |       0.485 |     0.6645 |             0.6678 |              0.6503 | 0.7307 |    0.6034 |  0.2086 | 0.0303 | 0.3191 |
| baseline_elo_direct              |       0.5   |     0.6539 |             0.6539 |              0.6343 | 0.7219 |    0.6232 |  0.2168 | 0.0761 | 0.302  |
| elo_home_plus_50_away_minus_50   |       0.5   |     0.6539 |             0.6539 |              0.6343 | 0.7219 |    0.6232 |  0.2168 | 0.0761 | 0.302  |
| elo_home_plus_75_away_minus_75   |       0.5   |     0.6351 |             0.6351 |              0.6084 | 0.7219 |    0.6531 |  0.2286 | 0.1311 | 0.2751 |
| elo_home_plus_100_away_minus_100 |       0.5   |     0.6147 |             0.6147 |              0.5819 | 0.7219 |    0.6983 |  0.2454 | 0.1822 | 0.2474 |
| baseline_weighted_home_rate      |       0.5   |     0.5445 |             0.5445 |              0.5    | 0.5    |    0.6904 |  0.2486 | 0.0247 | 0      |

### Test – aceiasi candidati; fara selectie pe test

| candidate                        |   threshold |   accuracy |   accuracy_at_0_50 |   balanced_accuracy |    AUC |   logloss |   brier |    ECE |    MCC |
|:---------------------------------|------------:|-----------:|-------------------:|--------------------:|-------:|----------:|--------:|-------:|-------:|
| torch_mlp_raw                    |       0.505 |     0.6849 |             0.6833 |              0.6756 | 0.7434 |    0.5923 |  0.2031 | 0.0204 | 0.357  |
| torch_mlp_platt                  |       0.505 |     0.6833 |             0.6849 |              0.6764 | 0.7434 |    0.5938 |  0.2038 | 0.0281 | 0.3556 |
| torch_logreg_raw                 |       0.535 |     0.6841 |             0.6922 |              0.6786 | 0.742  |    0.5939 |  0.2037 | 0.0342 | 0.3586 |
| logreg_raw                       |       0.485 |     0.6988 |             0.6906 |              0.6834 | 0.7432 |    0.594  |  0.2037 | 0.0516 | 0.3853 |
| rf_raw                           |       0.49  |     0.6857 |             0.6882 |              0.6706 | 0.7433 |    0.5942 |  0.2037 | 0.0339 | 0.3574 |
| catboost_raw                     |       0.525 |     0.6906 |             0.6873 |              0.6832 | 0.742  |    0.5942 |  0.2039 | 0.0306 | 0.3701 |
| logreg_platt                     |       0.46  |     0.6988 |             0.6865 |              0.6834 | 0.7432 |    0.5943 |  0.2038 | 0.0464 | 0.3853 |
| torch_logreg_platt               |       0.505 |     0.6841 |             0.6857 |              0.6781 | 0.742  |    0.5943 |  0.204  | 0.0359 | 0.3581 |
| ensemble_top3_raw                |       0.495 |     0.6914 |             0.689  |              0.6781 | 0.7426 |    0.5943 |  0.2039 | 0.0396 | 0.3693 |
| et_raw                           |       0.48  |     0.6898 |             0.689  |              0.6735 | 0.7436 |    0.5945 |  0.2039 | 0.0378 | 0.3665 |
| ensemble_top3_platt              |       0.46  |     0.6931 |             0.6882 |              0.6785 | 0.7426 |    0.5945 |  0.204  | 0.0331 | 0.3729 |
| et_platt                         |       0.455 |     0.6922 |             0.6849 |              0.6754 | 0.7436 |    0.5951 |  0.2041 | 0.0435 | 0.372  |
| catboost_platt                   |       0.5   |     0.6882 |             0.6882 |              0.6805 | 0.742  |    0.5955 |  0.2044 | 0.0345 | 0.3648 |
| lightgbm_raw                     |       0.505 |     0.6898 |             0.6882 |              0.6804 | 0.7395 |    0.5958 |  0.2046 | 0.0309 | 0.367  |
| rf_platt                         |       0.48  |     0.6873 |             0.6882 |              0.6746 | 0.7433 |    0.5964 |  0.2047 | 0.0418 | 0.3608 |
| hgb_raw                          |       0.52  |     0.68   |             0.6865 |              0.6708 | 0.7404 |    0.5967 |  0.2049 | 0.0306 | 0.3471 |
| hgb_platt                        |       0.475 |     0.6865 |             0.6808 |              0.6742 | 0.7404 |    0.5969 |  0.205  | 0.0364 | 0.3592 |
| lightgbm_platt                   |       0.49  |     0.6898 |             0.6865 |              0.6804 | 0.7395 |    0.5976 |  0.2054 | 0.0395 | 0.367  |
| mlp_platt                        |       0.51  |     0.6865 |             0.6816 |              0.6771 | 0.7401 |    0.5995 |  0.206  | 0.0402 | 0.3603 |
| mlp_raw                          |       0.54  |     0.6857 |             0.6841 |              0.6765 | 0.7401 |    0.6011 |  0.2063 | 0.045  | 0.3588 |
| baseline_elo_direct              |       0.5   |     0.6767 |             0.6767 |              0.6551 | 0.7384 |    0.6066 |  0.2087 | 0.0674 | 0.3419 |
| elo_home_plus_50_away_minus_50   |       0.5   |     0.6767 |             0.6767 |              0.6551 | 0.7384 |    0.6066 |  0.2087 | 0.0674 | 0.3419 |
| elo_home_plus_75_away_minus_75   |       0.5   |     0.6547 |             0.6547 |              0.6227 | 0.7384 |    0.6334 |  0.2193 | 0.1205 | 0.3097 |
| elo_home_plus_100_away_minus_100 |       0.5   |     0.6286 |             0.6286 |              0.5887 | 0.7384 |    0.6755 |  0.2353 | 0.1716 | 0.2683 |
| baseline_weighted_home_rate      |       0.5   |     0.5543 |             0.5543 |              0.5    | 0.5    |    0.6875 |  0.2472 | 0.0109 | 0      |

### Rezultate walk-forward pentru hiperparametrii alesi

| model        | device   |   folds |   oof_games |   oof_logloss |   oof_AUC |   tuning_mean_fold_logloss | fold_logloss                                                                                                             |
|:-------------|:---------|--------:|------------:|--------------:|----------:|---------------------------:|:-------------------------------------------------------------------------------------------------------------------------|
| logreg       | CPU      |       6 |        7059 |       0.62829 |   0.69483 |                    0.62862 | [0.6103558376075232, 0.6256549051407883, 0.6474673141921955, 0.6349537399364157, 0.6430167395959789, 0.6102472775097239] |
| torch_logreg | CUDA     |       6 |        7059 |       0.62863 |   0.69447 |                    0.62899 | [0.6099495370934535, 0.6259862516364189, 0.6493109336345465, 0.6354868336900196, 0.6427187329379899, 0.6104809675648012] |
| hgb          | CPU      |       6 |        7059 |       0.63008 |   0.69207 |                    0.63042 | [0.6108500950242596, 0.6303585252431688, 0.6464693579550274, 0.637870178942833, 0.6441882894916902, 0.6127613535719323]  |
| et           | CPU      |       6 |        7059 |       0.63019 |   0.6908  |                    0.63052 | [0.6109532225480158, 0.6297506439727673, 0.6470547876364391, 0.636685019013989, 0.6445591146892107, 0.6141252481691287]  |
| catboost     | CUDA     |       6 |        7059 |       0.63034 |   0.69205 |                    0.63069 | [0.6117234859872188, 0.6297978083310861, 0.6481502617834145, 0.6390338784358192, 0.642511545172532, 0.6129293786720036]  |
| torch_mlp    | CUDA     |       6 |        7059 |       0.63129 |   0.69149 |                    0.63158 | [0.612503239573409, 0.6266127180134198, 0.6508495181703022, 0.6409891970996022, 0.6452221719160774, 0.6133068419108946]  |
| lightgbm     | CPU      |       6 |        7059 |       0.63181 |   0.6893  |                    0.6322  | [0.6105124076989495, 0.630726478826428, 0.6522752978884983, 0.6413806699518309, 0.6442622710539357, 0.6140598043169636]  |
| rf           | CPU      |       6 |        7059 |       0.63244 |   0.68889 |                    0.63279 | [0.6120812225176828, 0.6294825879587287, 0.6530658039402379, 0.6410560685589058, 0.6454550152244314, 0.6155847221090189] |
| mlp          | CPU      |       6 |        7059 |       0.63509 |   0.68915 |                    0.63543 | [0.6141938608350382, 0.6342157496084759, 0.6526133639670428, 0.6436428651171066, 0.6445036527523155, 0.623394399028233]  |

## Hiperparametrii selectati

```json
{
  "logreg": {
    "half_life": 8,
    "C": 0.013683386964345503,
    "penalty": "l1"
  },
  "mlp": {
    "half_life": null,
    "layers": 3,
    "width": 96,
    "activation": "relu",
    "alpha": 0.0038955686024789637,
    "learning_rate": 0.0020350055677496163,
    "batch_size": 512
  },
  "rf": {
    "half_life": 4,
    "n_estimators": 282,
    "max_depth": 10,
    "min_samples_leaf": 31,
    "max_features": "sqrt",
    "max_samples": 0.8002030006114977
  },
  "et": {
    "half_life": 4,
    "n_estimators": 336,
    "max_depth": 6,
    "min_samples_leaf": 36,
    "max_features": 0.7
  },
  "hgb": {
    "half_life": 8,
    "learning_rate": 0.0170313263963532,
    "max_iter": 206,
    "max_leaf_nodes": 30,
    "max_depth": 3,
    "min_samples_leaf": 116,
    "l2_regularization": 0.026757765734718508
  },
  "lightgbm": {
    "half_life": 4,
    "n_estimators": 280,
    "learning_rate": 0.016739974612566093,
    "num_leaves": 19,
    "max_depth": 8,
    "min_child_samples": 113,
    "subsample": 0.7653791685555321,
    "colsample_bytree": 0.9333889289385844,
    "reg_lambda": 1.3106059796776355,
    "reg_alpha": 0.035242340933472255
  },
  "catboost": {
    "half_life": 8,
    "iterations": 783,
    "depth": 4,
    "learning_rate": 0.009759378733807897,
    "l2_leaf_reg": 8.994973475168257,
    "random_strength": 0.40831536061964896,
    "bagging_temperature": 1.114416107432139
  },
  "torch_logreg": {
    "half_life": 8,
    "learning_rate": 0.007254106458955812,
    "weight_decay": 0.02171729451162042,
    "epochs": 180,
    "batch_size": 8192
  },
  "torch_mlp": {
    "half_life": 8,
    "layers": 3,
    "width": 128,
    "dropout": 0.29316722118557964,
    "learning_rate": 0.0002695645039575107,
    "weight_decay": 6.199929568902072e-06,
    "epochs": 50,
    "batch_size": 512
  }
}
```

## Fisiere generate

- `tables/metrics.csv`: metrici validation si test, inclusiv pragurile si accuracy la 0.50.
- `tables/tuning_trials.csv`: trial-uri si scoruri pe fold.
- `tables/predictions.csv`: probabilitati brute si calibrate pe validation/test.
- `tables/cv_oof_predictions.csv`: predictii out-of-fold din TRAIN.
- `tables/thresholds.json`: pragurile estimate exclusiv din OOF TRAIN.
- `tables/feature_importance.csv`: importanta features disponibila nativ/permutation.
- `artifacts/`: pipeline-urile antrenate pe train+validation si calibratoarele.
- `figures/`: comparatie validation si grafice de calibrare.


## Experimente ELO cu avantaj de teren propriu ajustabil

Pentru fiecare bonus B s-a aplicat regula determinista: `H_ELO_ajustat = H_ELO + B`, `A_ELO_ajustat = A_ELO - B`. Castiga echipa cu ELO ajustat mai mare. Probabilitatea este calculata cu formula Elo standard, iar pragul de victorie este 0.50.

**Atentie la interpretare:** bonusul B este aplicat simetric pe ambele echipe; deci diferenta ELO creste cu `2 × B`. Prin urmare, `Home +50 / Away -50` este exact echivalent cu `D_ELO + 100`, adica `baseline_elo_direct` din acest script.

Cel mai bun bonus pe VALIDATION dupa accuracy: **Home +50 / Away -50**, accuracy=**0.6539**.

Cel mai bun bonus pe VALIDATION dupa log-loss: **Home +50 / Away -50**, log-loss=**0.6232**.

### Rezultatele sweep-ului ELO

| split   |   home_bonus_each_team |   effective_home_advantage |   accuracy |   balanced_accuracy |    AUC |   logloss |   brier |
|:--------|-----------------------:|---------------------------:|-----------:|--------------------:|-------:|----------:|--------:|
| val     |                     50 |                        100 |     0.6539 |              0.6343 | 0.7219 |    0.6232 |  0.2168 |
| val     |                     75 |                        150 |     0.6351 |              0.6084 | 0.7219 |    0.6531 |  0.2286 |
| val     |                    100 |                        200 |     0.6147 |              0.5819 | 0.7219 |    0.6983 |  0.2454 |
| test    |                     50 |                        100 |     0.6767 |              0.6551 | 0.7384 |    0.6066 |  0.2087 |
| test    |                     75 |                        150 |     0.6547 |              0.6227 | 0.7384 |    0.6334 |  0.2193 |
| test    |                    100 |                        200 |     0.6286 |              0.5887 | 0.7384 |    0.6755 |  0.2353 |

Valorile din TEST sunt doar raportate; alegerea bonusului trebuie facuta pe VALIDATION. Fisiere detaliate: `tables/elo_handicap_sweep.csv`, `tables/elo_handicap_predictions.csv`, `figures/04_elo_handicap_sweep.png`.

# NBA – raport de modelare

## Protocol si date

- Dataset: `C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\data\processed\games_clean2.csv`
- Meciuri: 47,161; features principale: 56
- Train / validation / test: 44,711 / 1,225 / 1,225
- Sezoane walk-forward: 2018, 2019, 2020, 2021, 2022, 2023
- Features: numai diferente numerice pre-meci `D_*`; sursa: `C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\results\eda\feature_lists.json`
- Excluse din modelul principal: toate `D_INJ_*` (acoperire rara si selectiva).
- Baseline ELO direct: p = 1 / (1 + 10^(-(D_ELO + 100) / 400)).
- Imputarea si scalarea sunt invatate exclusiv pe train-ul fiecarui fold; nicio imputare globala.
- Hiperparametrii se aleg prin walk-forward in TRAIN; validation alege candidatul final.
- Platt calibration este antrenata doar pe predictii out-of-fold din TRAIN.
- Testul nu participa la tuning, calibrare sau selectie.
- GPU: xgb=NU, catboost=DA, torch=DA

> **Nota importanta:** testul 2025–26 a fost deja inspectat in raportul EDA anterior. Rezultatul de aici este o evaluare out-of-time utila, dar nu mai poate fi prezentat ca un test complet neatins. Pentru o masuratoare complet oarba, foloseste un sezon viitor care nu a fost consultat la dezvoltare.

## Selectia finala

Candidatul ales numai pe baza log-loss-ului din validation: **torch_logreg_platt**.

### Validation – sortat dupa log-loss

| candidate                   |   accuracy |   balanced_accuracy |    AUC |   logloss |   brier |    ECE |    MCC |   mean_predicted_probability |   actual_home_win_rate |
|:----------------------------|-----------:|--------------------:|-------:|----------:|--------:|-------:|-------:|-----------------------------:|-----------------------:|
| torch_logreg_platt          |     0.6751 |              0.6664 | 0.7314 |    0.6017 |  0.2078 | 0.0331 | 0.3402 |                       0.5487 |                 0.5445 |
| ensemble_top3_platt         |     0.6751 |              0.6672 | 0.732  |    0.6018 |  0.2077 | 0.0328 | 0.3405 |                       0.5449 |                 0.5445 |
| torch_mlp_raw               |     0.6702 |              0.6605 | 0.7312 |    0.6019 |  0.2079 | 0.0251 | 0.3299 |                       0.5626 |                 0.5445 |
| ensemble_top3_raw           |     0.6727 |              0.6618 | 0.732  |    0.602  |  0.2079 | 0.0356 | 0.335  |                       0.5661 |                 0.5445 |
| torch_mlp_platt             |     0.6751 |              0.6681 | 0.7312 |    0.6022 |  0.2079 | 0.0231 | 0.3409 |                       0.5408 |                 0.5445 |
| torch_logreg_raw            |     0.6694 |              0.6573 | 0.7314 |    0.6028 |  0.2083 | 0.0382 | 0.3284 |                       0.5718 |                 0.5445 |
| catboost_raw                |     0.6784 |              0.6675 | 0.73   |    0.6051 |  0.209  | 0.0238 | 0.347  |                       0.5641 |                 0.5445 |
| catboost_platt              |     0.6718 |              0.6634 | 0.73   |    0.6053 |  0.2089 | 0.0254 | 0.3336 |                       0.546  |                 0.5445 |
| baseline_elo_direct         |     0.6539 |              0.6343 | 0.7219 |    0.6232 |  0.2168 | 0.0761 | 0.302  |                       0.6205 |                 0.5445 |
| baseline_weighted_home_rate |     0.5445 |              0.5    | 0.5    |    0.6904 |  0.2486 | 0.0247 | 0      |                       0.5692 |                 0.5445 |

### Test – aceiasi candidati, fara selectie pe test

| candidate                   |   accuracy |   balanced_accuracy |    AUC |   logloss |   brier |    ECE |    MCC |   mean_predicted_probability |   actual_home_win_rate |
|:----------------------------|-----------:|--------------------:|-------:|----------:|--------:|-------:|-------:|-----------------------------:|-----------------------:|
| torch_logreg_raw            |     0.6882 |              0.6758 | 0.7422 |    0.5941 |  0.2037 | 0.0381 | 0.3626 |                       0.5692 |                 0.5543 |
| torch_logreg_platt          |     0.6873 |              0.6807 | 0.7422 |    0.5947 |  0.2041 | 0.0366 | 0.364  |                       0.5464 |                 0.5543 |
| torch_mlp_raw               |     0.6824 |              0.6721 | 0.7428 |    0.5932 |  0.2034 | 0.0296 | 0.3514 |                       0.5675 |                 0.5543 |
| torch_mlp_platt             |     0.6833 |              0.6766 | 0.7428 |    0.594  |  0.2038 | 0.0353 | 0.3558 |                       0.5455 |                 0.5543 |
| catboost_raw                |     0.6873 |              0.6767 | 0.7429 |    0.5935 |  0.2036 | 0.0264 | 0.3614 |                       0.5611 |                 0.5543 |
| catboost_platt              |     0.6857 |              0.6786 | 0.7429 |    0.5953 |  0.2042 | 0.0391 | 0.3604 |                       0.5432 |                 0.5543 |
| ensemble_top3_raw           |     0.6873 |              0.6765 | 0.7441 |    0.5921 |  0.203  | 0.0302 | 0.3613 |                       0.5659 |                 0.5543 |
| ensemble_top3_platt         |     0.6873 |              0.6808 | 0.7441 |    0.5932 |  0.2035 | 0.0358 | 0.3642 |                       0.5448 |                 0.5543 |
| baseline_elo_direct         |     0.6767 |              0.6551 | 0.7384 |    0.6066 |  0.2087 | 0.0674 | 0.3419 |                       0.6197 |                 0.5543 |
| baseline_weighted_home_rate |     0.5543 |              0.5    | 0.5    |    0.6875 |  0.2472 | 0.0109 | 0      |                       0.5652 |                 0.5543 |

### Rezultate walk-forward pentru hiperparametrii alesi

| model        |   folds |   oof_games |   oof_logloss |   oof_AUC |   tuning_mean_fold_logloss | fold_logloss                                                                                                             |
|:-------------|--------:|------------:|--------------:|----------:|---------------------------:|:-------------------------------------------------------------------------------------------------------------------------|
| torch_logreg |       6 |        7059 |       0.62857 |   0.69457 |                    0.62893 | [0.6102927418289874, 0.6262261812863261, 0.6485609938173131, 0.6347097668095107, 0.6433429224750244, 0.6104181717653464] |
| catboost     |       6 |        7059 |       0.63045 |   0.69076 |                    0.63083 | [0.611322512813825, 0.6310914767842226, 0.6487055257499514, 0.6373385106538716, 0.6426270367062863, 0.6139197674760696]  |
| torch_mlp    |       6 |        7059 |       0.63115 |   0.69162 |                    0.63139 | [0.6154476239122882, 0.6266380120078723, 0.6478334818134245, 0.6386630265914552, 0.6421228728923893, 0.6176206904865038] |

## Hiperparametrii selectati

```json
{
  "torch_logreg": {
    "half_life": 8,
    "learning_rate": 0.002708222102682953,
    "weight_decay": 0.1485262959541972,
    "epochs": 180,
    "batch_size": 8192
  },
  "torch_mlp": {
    "half_life": 8,
    "layers": 3,
    "width": 64,
    "dropout": 0.1442285331917598,
    "learning_rate": 0.00033680398651291703,
    "weight_decay": 0.0007352028085044991,
    "epochs": 80,
    "batch_size": 1024
  },
  "catboost": {
    "half_life": 4,
    "iterations": 437,
    "depth": 6,
    "learning_rate": 0.011894484465729513,
    "l2_leaf_reg": 12.256071507752035,
    "random_strength": 0.8657669974975726,
    "bagging_temperature": 1.129314235190102
  }
}
```

## Fisiere generate

- `tables/metrics.csv`: metrici complete pe validation si test.
- `tables/tuning_trials.csv`: trial-uri si scoruri pe fold.
- `tables/predictions.csv`: probabilitati brute si calibrate pe validation/test.
- `tables/cv_oof_predictions.csv`: predictii out-of-fold din TRAIN.
- `tables/feature_importance.csv`: importanta features disponibila nativ/permutation.
- `artifacts/`: pipeline-urile antrenate pe train+validation si calibratoarele.
- `figures/`: comparatie validation si grafice de calibrare.

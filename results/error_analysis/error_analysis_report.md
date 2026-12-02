# NBA – analiza erorilor

- Candidat analizat: **torch_logreg_raw**
- Prag aplicat: **0.535** (preluat din `selected_model.json` / `metrics.csv`; nu este reoptimizat aici)
- Dataset pentru context: `C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\data\processed\games_clean2.csv`; join pe `GAME_ID`.
- Meciuri neasociate la dataset: **0**
- Nealiniere SPLIT / rezultat fata de dataset: **0 / 0**

> Analiza nu schimba modelul si nu cauta un prag nou. Foloseste VALIDATION pentru investigatii; TEST este prezentat separat ca audit out-of-time. In proiect, testul 2025–26 a fost deja consultat in EDA, deci nu mai este un holdout complet neatins.

## Performanta candidatului

| split | games | threshold | accuracy | accuracy_95ci | accuracy_at_0_50 | balanced_accuracy | sensitivity_home | specificity_away | precision_home | AUC | logloss | logloss_95ci | brier | ECE | MCC | TN | FP | FN | TP | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_predicted_side_probability | wrong_predictions | high_confidence_wrong_p_le_0_20 | very_high_confidence_wrong_p_le_0_10 | candidate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1225 | 0.5350 | 0.6841 | 0.657-0.709 | 0.6922 | 0.6786 | 0.7290 | 0.6282 | 0.7092 | 0.7420 | 0.5939 | 0.572-0.617 | 0.2037 | 0.0349 | 0.3586 | 343 | 203 | 184 | 495 | 0.5543 | 0.5704 | 1.6104 | 0.6760 | 387 | 33 | 3 | torch_logreg_raw |
| val | 1225 | 0.5350 | 0.6767 | 0.651-0.701 | 0.6686 | 0.6695 | 0.7511 | 0.5878 | 0.6854 | 0.7314 | 0.6031 | 0.581-0.626 | 0.2084 | 0.0410 | 0.3441 | 328 | 230 | 166 | 501 | 0.5445 | 0.5732 | 2.8670 | 0.6758 | 396 | 32 | 1 | torch_logreg_raw |

## Interpretare rapida

- `highest_loss_errors.csv` contine meciurile clasificate gresit, ordonate dupa contributia la log-loss. Primele randuri sunt cazurile in care modelul a atribuit probabilitate mica rezultatului care s-a produs.
- `overconfident_wrong_predictions.csv` contine erorile unde probabilitatea atribuita rezultatului real a fost cel mult 20%.
- `wrong_predictions_near_threshold.csv` contine erorile aflate la maximum 0.03 de pragul de decizie; acestea sunt cazurile incerte, nu neaparat cele mai costisitoare.
- `game_level_diagnostics_<split>.csv` contine toate meciurile si campurile derivate: predictie, corectitudine, probabilitatea rezultatului real, incredere si contributia individuala la log-loss.
- `reliability_by_probability_bin.csv` verifica daca probabilitatile prezise corespund frecventelor observate.
- `segments_*.csv` arata in ce sezoane, echipe, categorii de incredere si categorii de diferenta finala de scor creste rata de eroare.
- `feature_error_associations.csv` compara valorile feature-urilor pre-meci in meciurile gresite fata de cele corecte. Diferentele sunt descriptive, nu cauzale si nu reprezinta importanta feature-urilor.
- `feature_error_buckets.csv` arata performanta in quintilele feature-urilor pre-meci disponibile.
- `candidate_comparison_from_model_run.csv` pastreaza comparatia candidatilor din rularea models.py; nu selecteaza un nou candidat pe TEST.

## Indicatori pe segmente

### season

| split | segment | games | accuracy | error_rate | logloss | brier | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_abs_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 2025-26 | 1225 | 0.6841 | 0.3159 | 0.5939 | 0.2037 | 0.5543 | 0.5704 | 1.6104 | 13.2873 |
| val | 2024-25 | 1225 | 0.6767 | 0.3233 | 0.6031 | 0.2084 | 0.5445 | 0.5732 | 2.8670 | 12.7094 |

### month

| split | segment | games | accuracy | error_rate | logloss | brier | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_abs_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 12 | 195 | 0.6051 | 0.3949 | 0.6902 | 0.2469 | 0.5385 | 0.5555 | 1.7078 | 12.2359 |
| test | 1 | 231 | 0.6017 | 0.3983 | 0.6637 | 0.2345 | 0.5541 | 0.5718 | 1.7735 | 12.4242 |
| test | 2 | 166 | 0.7108 | 0.2892 | 0.6155 | 0.2119 | 0.4699 | 0.5697 | 9.9811 | 14.1446 |
| test | 10 | 80 | 0.6250 | 0.3750 | 0.6132 | 0.2126 | 0.5875 | 0.5758 | -1.1748 | 11.7500 |
| test | 11 | 218 | 0.6835 | 0.3165 | 0.5574 | 0.1877 | 0.5505 | 0.5635 | 1.3091 | 12.4220 |
| test | 3 | 239 | 0.7699 | 0.2301 | 0.5119 | 0.1675 | 0.6025 | 0.5823 | -2.0223 | 14.1925 |
| test | 4 | 96 | 0.8333 | 0.1667 | 0.4637 | 0.1468 | 0.5938 | 0.5797 | -1.4048 | 17.0104 |
| val | 10 | 71 | 0.6056 | 0.3944 | 0.6599 | 0.2348 | 0.4930 | 0.5656 | 7.2675 | 11.2676 |
| val | 1 | 225 | 0.6667 | 0.3333 | 0.6335 | 0.2225 | 0.5422 | 0.5740 | 3.1807 | 13.4800 |
| val | 12 | 189 | 0.6508 | 0.3492 | 0.6087 | 0.2116 | 0.5026 | 0.5658 | 6.3189 | 12.6931 |
| val | 11 | 221 | 0.6652 | 0.3348 | 0.6030 | 0.2081 | 0.6018 | 0.5789 | -2.2952 | 11.5837 |
| val | 2 | 176 | 0.6761 | 0.3239 | 0.5952 | 0.2038 | 0.5568 | 0.5679 | 1.1053 | 12.2614 |
| val | 3 | 238 | 0.7017 | 0.2983 | 0.5769 | 0.1966 | 0.5504 | 0.5761 | 2.5635 | 13.0336 |
| val | 4 | 105 | 0.7619 | 0.2381 | 0.5623 | 0.1898 | 0.5048 | 0.5799 | 7.5115 | 14.4476 |

### day_of_week

| split | segment | games | accuracy | error_rate | logloss | brier | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_abs_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| test | Saturday | 152 | 0.6184 | 0.3816 | 0.6573 | 0.2304 | 0.5197 | 0.5742 | 5.4458 | 11.9211 |
| test | Thursday | 144 | 0.6944 | 0.3056 | 0.6088 | 0.2094 | 0.5417 | 0.5633 | 2.1608 | 12.4097 |
| test | Monday | 169 | 0.6864 | 0.3136 | 0.6001 | 0.2057 | 0.5621 | 0.5680 | 0.5838 | 11.8343 |
| test | Friday | 211 | 0.6682 | 0.3318 | 0.5911 | 0.2027 | 0.5640 | 0.5883 | 2.4270 | 13.7156 |
| test | Wednesday | 196 | 0.6939 | 0.3061 | 0.5878 | 0.2032 | 0.5000 | 0.5666 | 6.6596 | 13.5561 |
| test | Sunday | 197 | 0.6904 | 0.3096 | 0.5821 | 0.1988 | 0.6193 | 0.5845 | -3.4743 | 14.8325 |
| test | Tuesday | 156 | 0.7372 | 0.2628 | 0.5379 | 0.1785 | 0.5641 | 0.5386 | -2.5497 | 14.1346 |
| val | Saturday | 164 | 0.6159 | 0.3841 | 0.6716 | 0.2372 | 0.4878 | 0.5671 | 7.9340 | 11.5732 |
| val | Thursday | 140 | 0.6357 | 0.3643 | 0.6368 | 0.2236 | 0.5143 | 0.5620 | 4.7723 | 12.4357 |
| val | Wednesday | 214 | 0.6776 | 0.3224 | 0.6311 | 0.2199 | 0.5748 | 0.5832 | 0.8481 | 12.4673 |
| val | Monday | 190 | 0.6579 | 0.3421 | 0.6051 | 0.2102 | 0.5474 | 0.5891 | 4.1687 | 12.2895 |
| val | Sunday | 181 | 0.6906 | 0.3094 | 0.5869 | 0.2007 | 0.5414 | 0.5896 | 4.8149 | 12.8785 |
| val | Tuesday | 127 | 0.6850 | 0.3150 | 0.5692 | 0.1942 | 0.5748 | 0.5623 | -1.2500 | 13.4409 |
| val | Friday | 209 | 0.7512 | 0.2488 | 0.5311 | 0.1776 | 0.5598 | 0.5529 | -0.6867 | 13.8230 |

### actual_margin_bucket

| split | segment | games | accuracy | error_rate | logloss | brier | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_abs_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 0-3 puncte | 176 | 0.5852 | 0.4148 | 0.7226 | 0.2582 | 0.5398 | 0.5616 | 2.1790 | 2.0909 |
| test | 4-7 puncte | 240 | 0.6375 | 0.3625 | 0.6318 | 0.2212 | 0.5708 | 0.5564 | -1.4442 | 5.4458 |
| test | 8-14 puncte | 353 | 0.6487 | 0.3513 | 0.6308 | 0.2186 | 0.5212 | 0.5672 | 4.5985 | 10.7535 |
| test | 15+ puncte | 456 | 0.7741 | 0.2259 | 0.4957 | 0.1620 | 0.5768 | 0.5836 | 0.6855 | 23.6974 |
| val | 0-3 puncte | 184 | 0.4946 | 0.5054 | 0.7761 | 0.2835 | 0.4565 | 0.5544 | 9.7857 | 2.0217 |
| val | 4-7 puncte | 252 | 0.6508 | 0.3492 | 0.6604 | 0.2327 | 0.5317 | 0.5736 | 4.1852 | 5.4960 |
| val | 8-14 puncte | 373 | 0.6702 | 0.3298 | 0.6031 | 0.2084 | 0.5630 | 0.5677 | 0.4673 | 10.7721 |
| val | 15+ puncte | 416 | 0.7788 | 0.2212 | 0.4919 | 0.1605 | 0.5745 | 0.5861 | 1.1599 | 23.5433 |

### home_team

| split | segment | games | accuracy | error_rate | logloss | brier | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_abs_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| test | DAL | 41 | 0.6098 | 0.3902 | 0.7127 | 0.2563 | 0.3902 | 0.4490 | 5.8767 | 10.4878 |
| test | MEM | 40 | 0.6250 | 0.3750 | 0.6798 | 0.2392 | 0.3250 | 0.5142 | 18.9244 | 12.6000 |
| test | MIN | 41 | 0.6585 | 0.3415 | 0.6766 | 0.2411 | 0.6341 | 0.6603 | 2.6203 | 13.3415 |
| test | ORL | 40 | 0.6000 | 0.4000 | 0.6496 | 0.2296 | 0.6250 | 0.6113 | -1.3664 | 9.5000 |
| test | PHX | 41 | 0.5366 | 0.4634 | 0.6493 | 0.2307 | 0.6098 | 0.5641 | -4.5635 | 11.7317 |
| test | CLE | 41 | 0.7073 | 0.2927 | 0.6457 | 0.2232 | 0.6585 | 0.6944 | 3.5829 | 12.1951 |
| test | MIA | 41 | 0.5854 | 0.4146 | 0.6419 | 0.2286 | 0.6341 | 0.6283 | -0.5855 | 13.2927 |
| test | CHI | 41 | 0.6098 | 0.3902 | 0.6329 | 0.2224 | 0.4390 | 0.5254 | 8.6385 | 13.9512 |
| test | UTA | 41 | 0.6829 | 0.3171 | 0.6245 | 0.2172 | 0.3415 | 0.3608 | 1.9295 | 14.6829 |
| test | POR | 41 | 0.6585 | 0.3415 | 0.6229 | 0.2175 | 0.5854 | 0.5228 | -6.2538 | 12.7561 |
| test | MIL | 41 | 0.7317 | 0.2683 | 0.6151 | 0.2134 | 0.4634 | 0.5149 | 5.1519 | 14.7561 |
| test | DEN | 41 | 0.7073 | 0.2927 | 0.6128 | 0.2093 | 0.6829 | 0.6964 | 1.3457 | 12.9512 |
| test | LAC | 41 | 0.6829 | 0.3171 | 0.6090 | 0.2121 | 0.5610 | 0.6219 | 6.0877 | 14.5366 |
| test | IND | 41 | 0.7317 | 0.2683 | 0.6066 | 0.2080 | 0.2683 | 0.4054 | 13.7072 | 11.1951 |
| test | CHA | 41 | 0.6098 | 0.3902 | 0.6065 | 0.2116 | 0.5122 | 0.5522 | 3.9960 | 13.5610 |
| test | SAC | 41 | 0.7561 | 0.2439 | 0.6052 | 0.2057 | 0.3659 | 0.3846 | 1.8726 | 12.3659 |
| test | SAS | 40 | 0.7000 | 0.3000 | 0.5861 | 0.1984 | 0.8000 | 0.7081 | -9.1853 | 11.6250 |
| test | BOS | 41 | 0.7073 | 0.2927 | 0.5780 | 0.1944 | 0.7317 | 0.7509 | 1.9149 | 13.9756 |
| test | DET | 40 | 0.7750 | 0.2250 | 0.5773 | 0.1880 | 0.7750 | 0.7196 | -5.5379 | 13.7500 |
| test | ATL | 41 | 0.6585 | 0.3415 | 0.5642 | 0.1930 | 0.5854 | 0.6104 | 2.5041 | 14.4634 |
| test | TOR | 41 | 0.7561 | 0.2439 | 0.5639 | 0.1903 | 0.5854 | 0.5861 | 0.0700 | 14.0000 |
| test | WAS | 41 | 0.6341 | 0.3659 | 0.5615 | 0.1933 | 0.2683 | 0.3031 | 3.4819 | 16.3902 |
| test | NYK | 40 | 0.6750 | 0.3250 | 0.5596 | 0.1909 | 0.7500 | 0.6951 | -5.4943 | 15.4250 |
| test | PHI | 41 | 0.7317 | 0.2683 | 0.5510 | 0.1837 | 0.5610 | 0.5327 | -2.8303 | 11.7561 |
| test | GSW | 41 | 0.7317 | 0.2683 | 0.5483 | 0.1846 | 0.5366 | 0.6204 | 8.3855 | 13.0244 |
| test | NOP | 41 | 0.6829 | 0.3171 | 0.5395 | 0.1798 | 0.4146 | 0.3728 | -4.1815 | 11.8537 |
| test | LAL | 41 | 0.6585 | 0.3415 | 0.5368 | 0.1808 | 0.6829 | 0.6137 | -6.9258 | 14.6098 |
| test | OKC | 41 | 0.8293 | 0.1707 | 0.5009 | 0.1569 | 0.8293 | 0.8286 | -0.0712 | 16.7805 |
| test | BKN | 41 | 0.7805 | 0.2195 | 0.4954 | 0.1606 | 0.2927 | 0.3687 | 7.6012 | 14.8537 |
| test | HOU | 41 | 0.7073 | 0.2927 | 0.4646 | 0.1518 | 0.7317 | 0.7053 | -2.6438 | 12.1220 |
| val | POR | 41 | 0.5366 | 0.4634 | 0.7035 | 0.2536 | 0.5366 | 0.3885 | -14.8042 | 15.8049 |
| val | PHI | 41 | 0.5854 | 0.4146 | 0.6921 | 0.2492 | 0.2927 | 0.4750 | 18.2328 | 10.8293 |
| val | MIA | 41 | 0.6341 | 0.3659 | 0.6920 | 0.2426 | 0.4634 | 0.5948 | 13.1358 | 11.7805 |
| val | GSW | 41 | 0.6585 | 0.3415 | 0.6718 | 0.2364 | 0.5854 | 0.6457 | 6.0363 | 13.0000 |
| val | ATL | 40 | 0.5500 | 0.4500 | 0.6645 | 0.2377 | 0.5250 | 0.5310 | 0.5950 | 10.5250 |

### away_team

| split | segment | games | accuracy | error_rate | logloss | brier | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_abs_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| test | HOU | 41 | 0.5610 | 0.4390 | 0.7946 | 0.2918 | 0.4634 | 0.4341 | -2.9314 | 11.5854 |
| test | PHI | 41 | 0.6098 | 0.3902 | 0.7185 | 0.2588 | 0.4634 | 0.6393 | 17.5858 | 13.1463 |
| test | TOR | 41 | 0.5854 | 0.4146 | 0.6983 | 0.2489 | 0.4634 | 0.5337 | 7.0311 | 14.1463 |
| test | ATL | 41 | 0.5610 | 0.4390 | 0.6936 | 0.2481 | 0.4634 | 0.5444 | 8.0980 | 13.4390 |
| test | CHA | 41 | 0.6585 | 0.3415 | 0.6671 | 0.2335 | 0.4390 | 0.5976 | 15.8577 | 15.8049 |
| test | CHI | 41 | 0.5366 | 0.4634 | 0.6671 | 0.2399 | 0.6829 | 0.6148 | -6.8171 | 11.4390 |
| test | MIA | 41 | 0.5854 | 0.4146 | 0.6493 | 0.2295 | 0.5854 | 0.5587 | -2.6687 | 14.6341 |
| test | GSW | 41 | 0.5122 | 0.4878 | 0.6477 | 0.2305 | 0.6341 | 0.5348 | -9.9346 | 10.9268 |
| test | LAL | 41 | 0.6098 | 0.3902 | 0.6474 | 0.2286 | 0.3902 | 0.5048 | 11.4581 | 12.4146 |
| test | MIN | 41 | 0.7073 | 0.2927 | 0.6287 | 0.2179 | 0.4390 | 0.4769 | 3.7922 | 12.6829 |
| test | POR | 41 | 0.6829 | 0.3171 | 0.6265 | 0.2189 | 0.5610 | 0.6128 | 5.1818 | 12.4146 |
| test | DET | 41 | 0.6829 | 0.3171 | 0.6175 | 0.2168 | 0.3171 | 0.4200 | 10.2925 | 11.0488 |
| test | DEN | 41 | 0.7073 | 0.2927 | 0.6150 | 0.2141 | 0.3659 | 0.4250 | 5.9138 | 9.1463 |
| test | MIL | 41 | 0.6098 | 0.3902 | 0.6136 | 0.2120 | 0.6829 | 0.6160 | -6.6883 | 14.1463 |
| test | ORL | 39 | 0.6923 | 0.3077 | 0.6096 | 0.2111 | 0.5128 | 0.5587 | 4.5851 | 14.0000 |
| test | SAS | 41 | 0.6098 | 0.3902 | 0.5980 | 0.2066 | 0.2927 | 0.4611 | 16.8430 | 13.4634 |
| test | LAC | 41 | 0.6585 | 0.3415 | 0.5966 | 0.2055 | 0.5366 | 0.5425 | 0.5937 | 12.0732 |
| test | BOS | 41 | 0.7317 | 0.2683 | 0.5865 | 0.2007 | 0.3659 | 0.3983 | 3.2447 | 12.8293 |
| test | IND | 41 | 0.6829 | 0.3171 | 0.5732 | 0.1908 | 0.8049 | 0.7077 | -9.7134 | 14.3902 |
| test | NYK | 41 | 0.7317 | 0.2683 | 0.5441 | 0.1811 | 0.4634 | 0.4447 | -1.8739 | 14.0000 |
| test | CLE | 41 | 0.7073 | 0.2927 | 0.5429 | 0.1816 | 0.3902 | 0.4324 | 4.2159 | 11.4878 |
| test | DAL | 40 | 0.7250 | 0.2750 | 0.5405 | 0.1783 | 0.7500 | 0.6960 | -5.4024 | 11.2500 |
| test | PHX | 41 | 0.8049 | 0.1951 | 0.5305 | 0.1720 | 0.5122 | 0.5753 | 6.3120 | 13.0488 |
| test | BKN | 41 | 0.7317 | 0.2683 | 0.5152 | 0.1656 | 0.8049 | 0.7718 | -3.3048 | 17.5122 |
| test | UTA | 41 | 0.7805 | 0.2195 | 0.5116 | 0.1644 | 0.8049 | 0.7529 | -5.2022 | 14.8537 |
| test | SAC | 41 | 0.7805 | 0.2195 | 0.5098 | 0.1662 | 0.8293 | 0.7722 | -5.7073 | 15.6829 |
| test | MEM | 40 | 0.8000 | 0.2000 | 0.5067 | 0.1651 | 0.7250 | 0.6041 | -12.0855 | 13.5250 |
| test | OKC | 40 | 0.7750 | 0.2250 | 0.4987 | 0.1644 | 0.2500 | 0.2899 | 3.9910 | 15.4000 |
| test | NOP | 41 | 0.8537 | 0.1463 | 0.4702 | 0.1477 | 0.7805 | 0.7514 | -2.9044 | 11.6829 |
| test | WAS | 41 | 0.8537 | 0.1463 | 0.3927 | 0.1191 | 0.8537 | 0.8361 | -1.7512 | 16.4878 |
| val | SAC | 41 | 0.5366 | 0.4634 | 0.7384 | 0.2682 | 0.5122 | 0.5385 | 2.6348 | 12.2683 |
| val | ATL | 41 | 0.5854 | 0.4146 | 0.7331 | 0.2619 | 0.5366 | 0.6156 | 7.8982 | 11.6585 |
| val | IND | 40 | 0.5500 | 0.4500 | 0.7312 | 0.2671 | 0.5000 | 0.5334 | 3.3376 | 12.3250 |
| val | DEN | 41 | 0.5366 | 0.4634 | 0.7280 | 0.2644 | 0.4146 | 0.4791 | 6.4446 | 11.5366 |
| val | LAL | 41 | 0.5366 | 0.4634 | 0.7269 | 0.2635 | 0.5366 | 0.5487 | 1.2153 | 13.5610 |

### confidence

| split | segment | games | accuracy | error_rate | logloss | brier | actual_home_win_rate | mean_predicted_home_win_probability | calibration_gap_pp | mean_abs_margin |
|---|---|---|---|---|---|---|---|---|---|---|
| test | [0.5, 0.55) | 195 | 0.5026 | 0.4974 | 0.6897 | 0.2483 | 0.5128 | 0.5044 | -0.8431 | 11.6564 |
| test | [0.6, 0.65) | 176 | 0.6023 | 0.3977 | 0.6739 | 0.2404 | 0.4773 | 0.5156 | 3.8323 | 12.5568 |
| test | [0.55, 0.6) | 187 | 0.6471 | 0.3529 | 0.6582 | 0.2326 | 0.4866 | 0.4992 | 1.2520 | 13.0321 |
| test | [0.65, 0.7) | 158 | 0.6772 | 0.3228 | 0.6296 | 0.2188 | 0.5190 | 0.5685 | 4.9512 | 12.4747 |
| test | [0.7, 0.75) | 149 | 0.7181 | 0.2819 | 0.5946 | 0.2024 | 0.6242 | 0.5561 | -6.8075 | 11.8725 |
| test | [0.75, 0.8) | 144 | 0.8056 | 0.1944 | 0.4988 | 0.1588 | 0.5625 | 0.6260 | 6.3533 | 13.4167 |
| test | [0.8, 0.9) | 183 | 0.8361 | 0.1639 | 0.4448 | 0.1367 | 0.6612 | 0.6860 | 2.4766 | 16.8142 |
| test | [0.9, 1.0) | 33 | 0.9091 | 0.0909 | 0.3047 | 0.0827 | 0.8182 | 0.8462 | 2.8035 | 18.4242 |
| val | [0.55, 0.6) | 193 | 0.5440 | 0.4560 | 0.6917 | 0.2493 | 0.4767 | 0.5168 | 4.0143 | 12.0984 |
| val | [0.5, 0.55) | 180 | 0.5778 | 0.4222 | 0.6911 | 0.2490 | 0.4556 | 0.5017 | 4.6115 | 11.0167 |
| val | [0.65, 0.7) | 179 | 0.6089 | 0.3911 | 0.6783 | 0.2423 | 0.5587 | 0.5478 | -1.0837 | 12.4078 |
| val | [0.6, 0.65) | 179 | 0.6480 | 0.3520 | 0.6540 | 0.2306 | 0.4972 | 0.5218 | 2.4618 | 10.6034 |
| val | [0.7, 0.75) | 156 | 0.7372 | 0.2628 | 0.5762 | 0.1939 | 0.5449 | 0.5642 | 1.9343 | 12.1410 |
| val | [0.75, 0.8) | 125 | 0.7920 | 0.2080 | 0.5133 | 0.1655 | 0.5600 | 0.6035 | 4.3543 | 15.0960 |
| val | [0.8, 0.9) | 179 | 0.8268 | 0.1732 | 0.4632 | 0.1438 | 0.6648 | 0.7160 | 5.1233 | 15.2291 |
| val | [0.9, 1.0) | 34 | 0.9706 | 0.0294 | 0.1606 | 0.0320 | 0.8824 | 0.8522 | -3.0163 | 18.3824 |

### Feature-uri asociate descriptiv cu erorile – val

| split | feature | games_non_missing | missing_rate | mean_when_wrong | mean_when_correct | standardized_mean_difference_wrong_minus_correct | abs_standardized_difference | median_when_wrong | median_when_correct |
|---|---|---|---|---|---|---|---|---|---|
| val | D_PREV_SRS | 1225 | 0.0000 | -0.6481 | 0.3328 | -0.1320 | 0.1320 | -0.5150 | 0.4500 |
| val | D_EW15_EFG | 1225 | 0.0000 | -0.0024 | 0.0013 | -0.1277 | 0.1277 | -0.0036 | 0.0022 |
| val | D_ELO | 1225 | 0.0000 | -10.8740 | 8.5190 | -0.1211 | 0.1211 | -6.4783 | 18.3106 |
| val | D_R5_DEF_RTG | 1225 | 0.0000 | 0.8120 | -0.2132 | 0.1201 | 0.1201 | 0.6607 | -0.1014 |
| val | D_R10_PTS_OPP | 1225 | 0.0000 | 0.4944 | -0.4248 | 0.1169 | 0.1169 | 0.3000 | -0.8000 |
| val | D_EW15_NET_RTG | 1225 | 0.0000 | -0.6417 | 0.2369 | -0.1131 | 0.1131 | -0.6904 | 0.7703 |
| val | D_R5_PTS_OPP | 1225 | 0.0000 | 0.7081 | -0.3865 | 0.1123 | 0.1123 | 0.4000 | -0.4000 |
| val | D_PREV_ORTG | 1225 | 0.0000 | -0.4088 | 0.1995 | -0.1116 | 0.1116 | -0.6500 | 0.3000 |
| val | D_EW5_DEF_RTG | 1225 | 0.0000 | 0.4847 | -0.1576 | 0.1098 | 0.1098 | 0.7001 | -0.3448 |
| val | D_SEASON_NET_RTG | 1225 | 0.0000 | -0.5057 | 0.2312 | -0.1083 | 0.1083 | -0.4350 | 0.4368 |
| val | D_R10_DEF_RTG | 1225 | 0.0000 | 0.4528 | -0.2527 | 0.1079 | 0.1079 | 0.3618 | -0.3903 |
| val | D_REST_DAYS | 1225 | 0.0000 | -0.0126 | 0.0856 | -0.1037 | 0.1037 | 0.0000 | 0.0000 |
| val | D_PREV_DRTG | 1225 | 0.0000 | 0.2705 | -0.1489 | 0.1037 | 0.1037 | 0.2000 | -0.1000 |
| val | D_EW15_OFF_RTG | 1225 | 0.0000 | -0.3636 | 0.1541 | -0.0947 | 0.0947 | -0.3620 | 0.4708 |
| val | D_R5_TOV_RATE | 1225 | 0.0000 | -0.0017 | 0.0005 | -0.0854 | 0.0854 | -0.0007 | 0.0018 |

### Feature-uri asociate descriptiv cu erorile – test

| split | feature | games_non_missing | missing_rate | mean_when_wrong | mean_when_correct | standardized_mean_difference_wrong_minus_correct | abs_standardized_difference | median_when_wrong | median_when_correct |
|---|---|---|---|---|---|---|---|---|---|
| test | D_R10_NET_RTG | 1225 | 0.0000 | -1.0773 | 0.5281 | -0.1558 | 0.1558 | -1.3535 | 0.7742 |
| test | D_R10_PTS_OPP | 1225 | 0.0000 | 0.6214 | -0.6704 | 0.1545 | 0.1545 | 0.7000 | -0.8500 |
| test | D_EW5_NET_RTG | 1225 | 0.0000 | -0.9310 | 0.5227 | -0.1525 | 0.1525 | -1.2375 | 0.6159 |
| test | D_EW5_DEF_RTG | 1225 | 0.0000 | 0.4807 | -0.4535 | 0.1513 | 0.1513 | 0.9308 | -0.7362 |
| test | D_R5_PTS_OPP | 1225 | 0.0000 | 0.7457 | -0.7072 | 0.1448 | 0.1448 | 0.6000 | -0.8000 |
| test | D_PREV_DRTG | 1225 | 0.0000 | 0.4235 | -0.2093 | 0.1417 | 0.1417 | 0.5000 | -0.2500 |
| test | D_EW15_DEF_RTG | 1225 | 0.0000 | 0.4058 | -0.2606 | 0.1385 | 0.1385 | 0.3505 | -0.5028 |
| test | D_R10_DEF_RTG | 1225 | 0.0000 | 0.4185 | -0.5202 | 0.1368 | 0.1368 | 0.3288 | -0.7928 |
| test | D_SEASON_NET_RTG | 1225 | 0.0000 | -0.6615 | 0.2662 | -0.1365 | 0.1365 | -0.7001 | 0.2748 |
| test | D_EW15_NET_RTG | 1225 | 0.0000 | -0.7519 | 0.3212 | -0.1340 | 0.1340 | -1.3341 | 0.5171 |
| test | D_R5_DEF_RTG | 1225 | 0.0000 | 0.4683 | -0.6172 | 0.1274 | 0.1274 | 0.7999 | -0.7002 |
| test | D_ELO | 1225 | 0.0000 | -11.1722 | 8.6149 | -0.1230 | 0.1230 | -18.9354 | 15.3724 |
| test | D_R5_NET_RTG | 1225 | 0.0000 | -0.7816 | 0.6380 | -0.1144 | 0.1144 | -1.8195 | 0.9626 |
| test | D_R10_EFG | 1225 | 0.0000 | -0.0033 | 0.0004 | -0.1057 | 0.1057 | -0.0046 | 0.0017 |
| test | D_R10_OFF_RTG | 1225 | 0.0000 | -0.6587 | 0.0079 | -0.1044 | 0.1044 | -0.7975 | 0.1098 |

## Grafice

Pentru fiecare split sunt generate distributia probabilitatilor corecte/gresite, reliability diagram, accuracy in functie de incredere si accuracy pe sezoane.

## Fisiere generate

- `selected_candidate_metrics.csv`
- `highest_loss_errors.csv`, `overconfident_wrong_predictions.csv`, `wrong_predictions_near_threshold.csv`
- `game_level_diagnostics_val.csv` / `game_level_diagnostics_test.csv`
- `reliability_by_probability_bin.csv`
- `segments_*.csv`
- `feature_error_associations.csv` si `feature_error_buckets.csv`
- `candidate_comparison_from_model_run.csv`
- `data_join_audit.json` si grafice PNG

## Cum se foloseste analiza pentru imbunatatiri

1. Verifica mai intai ca `data_join_audit.json` arata zero mismatch-uri si aproape zero meciuri neasociate.
2. Foloseste VALIDATION pentru a formula o singura ipoteza clara (de exemplu, modelul subperformeaza la diferente mici de ELO sau la back-to-back).
3. Modifica feature engineering/modelul si confirma castigul in walk-forward; nu introduce reguli bazate pe identitatea meciurilor gresite din validation.
4. Dupa ce metodologia este inghetata, foloseste TEST doar ca evaluare finala. Nu alege feature-uri sau praguri dupa rezultate pe TEST.

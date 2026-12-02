# NBA – diagrame si matrice de confuzie

- Candidat: **torch_logreg_raw**
- Prag citit din OOF TRAIN: **0.535**

> Matricele pentru TEST sunt raportare out-of-time. Nu ajusta pragul, features sau modelul pe baza curbelor TEST. Curba de sensibilitate a pragului este produsa numai pentru VALIDATION.

## Metrici pe split

| split | games | threshold | accuracy | balanced_accuracy | recall_home_win | recall_away_win | precision_home_win | f1_home_win | AUC | logloss | brier | MCC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1225 | 0.5350 | 0.6841 | 0.6786 | 0.7290 | 0.6282 | 0.7092 | 0.7190 | 0.7420 | 0.5939 | 0.2037 | 0.3586 | 343 | 203 | 184 | 495 |
| val | 1225 | 0.5350 | 0.6767 | 0.6695 | 0.7511 | 0.5878 | 0.6854 | 0.7167 | 0.7314 | 0.6031 | 0.2084 | 0.3441 | 328 | 230 | 166 | 501 |

## Matrice de confuzie

| split | threshold_label | threshold | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| test | selected | 0.5350 | 343 | 203 | 184 | 495 |
| test | 0_50 | 0.5000 | 308 | 238 | 139 | 540 |
| val | selected | 0.5350 | 328 | 230 | 166 | 501 |
| val | 0_50 | 0.5000 | 288 | 270 | 136 | 531 |

## Grafice generate

- Matrice de confuzie bruta si normalizata la pragul OOF selectat, plus matrice la pragul 0.50.
- Curbe ROC si Precision–Recall.
- Reliability/calibration diagram si distributia probabilitatilor pe clase reale.
- Sensibilitatea accuracy, balanced accuracy, precision si recall la praguri diferite pe VALIDATION.
- Accuracy pe sezoane si performanta rolling cronologica.
- Comparatia candidatilor pe VALIDATION, daca metrics.csv este disponibil.
- Accuracy in functie de marja finala, doar ca diagnostic descriptiv post-meci.

## Cum se interpreteaza matricea

- TN: modelul a prezis AWAY_WIN, iar echipa oaspete a castigat.
- FP: modelul a prezis HOME_WIN, dar a castigat echipa oaspete.
- FN: modelul a prezis AWAY_WIN, dar a castigat echipa gazda.
- TP: modelul a prezis HOME_WIN, iar echipa gazda a castigat.
- Recall HOME_WIN arata cate victorii ale gazdelor au fost detectate; recall AWAY_WIN arata cate victorii ale oaspetilor au fost detectate.
- Matricea normalizata pe randuri arata procentul de predictii pe fiecare rezultat real.

## Nota metodologica

Pragul de 0.535 (sau valoarea din selected_model.json) a fost estimat din predicțiile OOF TRAIN în timpul rularii models.py. Scriptul nu cauta alt prag. Comparatia cu 0.50 este doar un reper. Nu folosi testul pentru alegerea pragului sau pentru noi modificari ale modelului.

# Prezicerea rezultatelor meciurilor NBA — Etapa 2

Proiect de analiză și modelare a rezultatelor meciurilor din sezonul regulat NBA. Etapa a doua extinde pipeline-ul de colectare și construire a datasetului din [Etapa 1](https://github.com/Dragos112358/Prezicere_meciuri_NBA/tree/etapa1) cu analiză exploratorie, feature engineering pre-meci, antrenarea și compararea modelelor de clasificare și analiza erorilor.

**Autori:** Boncan Dragoș-Eduard-Gabriel și Mihăilă Ștefan-Alexandru  
**Program:** Master Știința Datelor

> README-ul descrie implementarea din ramura `etapa2`. Datasetul `games_clean2.csv` este necesar pentru reproducerea analizelor și modelării, dar nu este inclus în repository din cauza dimensiunii sale. Unele rezultate detaliate sunt generate local.

---

## 1. Obiectivul proiectului

Problema este formulată ca o clasificare binară:

- **Variabila țintă:** `HOME_WIN` — `1` dacă echipa gazdă câștigă, `0` dacă pierde.
- **Unitatea de observație:** un meci din sezonul regulat NBA.
- **Obiectiv:** estimarea probabilității unei victorii a echipei gazdă folosind informații care pot fi cunoscute înainte de începerea meciului.

Pentru a limita *data leakage*, caracteristicile sunt construite din istoricul disponibil înaintea meciului. Statisticile din box score-ul meciului curent nu sunt folosite ca predictori.

## 2. Dataset și protocol temporal

Pipeline-ul principal construiește date începând cu sezonul **1985–86**. În rularea documentată în artefactele EDA și modelare au fost obținute:

| Indicator | Valoare |
|---|---:|
| Meciuri | 47.161 |
| Coloane în datasetul construit | 201 |
| Sezoane | 41 |
| Baze de features H/A/D | 60 |
| Train | 44.711 |
| Validation | 1.225 |
| Test | 1.225 |
| Interval calendaristic | 31 octombrie 1985 – 12 aprilie 2026 |

Împărțirea este cronologică, pe sezoane, nu aleatorie:

| Subset | Perioadă | Meciuri |
|---|---|---:|
| Train | până la sezonul 2023–24 | 44.711 |
| Validation | sezonul 2024–25 | 1.225 |
| Test | sezonul 2025–26 | 1.225 |

Valorile descriu rularea salvată în `results/eda/eda_report.md` și `results/models_optimized/summary.md`. O regenerare a datelor poate produce alte dimensiuni dacă sursele locale sau codul se schimbă.

### Convenția coloanelor

- `H_*` — valoarea caracteristicii pentru echipa gazdă (*Home*).
- `A_*` — valoarea pentru echipa oaspete (*Away*).
- `D_*` — diferența dintre valoarea echipei gazdă și cea a echipei oaspete.

Datasetul conține identificatori, informații despre meci și split, ținta `HOME_WIN`, marja finală `MARGIN`, caracteristici numerice și metadate privind acoperirea rapoartelor de accidentări. **Nu toate cele 201 coloane sunt introduse în model.** Scriptul principal de modelare folosește caracteristici numerice pre-meci de forma `D_*`; diferențele de accidentări `D_INJ_*` sunt excluse din modelul principal din cauza acoperirii rare și neuniforme a rapoartelor istorice.

### Familii de caracteristici

Implementarea construiește caracteristici din mai multe familii:

- formă recentă pe ferestre de 5 și 10 meciuri (`R5_*`, `R10_*`);
- medii exponențiale (`EW*`);
- ratinguri și statistici la nivel de sezon;
- rating ELO;
- informații din sezonul precedent (`PREV_*`);
- odihnă și context (`REST_DAYS`, `B2B`);
- densitatea programului (`SCHED_*`);
- caracteristici de accidentări, acolo unde rapoartele istorice permit construirea lor.

Listele și gruparea caracteristicilor analizate sunt salvate în `results/eda/feature_lists.json`.

## 3. Construirea datasetului

Scripturile din `extraction/` asigură colectarea și transformarea datelor.

| Script | Rol |
|---|---|
| `Fetch_games.py` | descarcă logurile de meciuri NBA |
| `Fetch_players.py` | descarcă logurile individuale ale jucătorilor |
| `Scrape_bref.py` | colectează ratinguri istorice de echipă din Basketball-Reference |
| `Scrape_bref_players.py` | colectează statistici avansate ale jucătorilor |
| `Fetch_injuries.py` | colectează rapoarte istorice de accidentări |
| `Build_dataset.py` | construiește datasetul cu features pre-meci |
| `Clean_dataset.py` | generează o variantă curățată a datasetului `games.csv` |
| `Roaster_features.py` | conține logică suplimentară pentru caracteristici legate de lot; nu este etapa centrală a pipeline-ului de modelare descris aici |

### Reguli importante în builder

`extraction/Build_dataset.py`:

- începe de la sezonul 1985–86, deoarece anumite statistici necesare pentru eficiență și posesii nu sunt disponibile uniform înainte de această perioadă;
- construiește ferestre rolling și statistici de sezon folosind valori anterioare meciului curent;
- calculează ratingurile ELO în snapshot-uri la începutul fiecărei zile, astfel încât meciurile din aceeași zi să nu folosească rezultatele celorlalte meciuri din acea zi;
- folosește pentru accidentări raportul din ziua anterioară meciului (`D-1`), validând data raportului și matchup-ul;
- estimează impactul accidentărilor folosind minute jucate înainte de data meciului;
- salvează rapoarte de calitate în `results/data_quality/`.

**Fișierul de ieșire al builderului este `data/processed/games_clean2.csv`.** Acesta este fișierul folosit implicit de EDA și de scriptul principal de modelare. Fișierul este ignorat de Git din cauza dimensiunii și trebuie generat local sau obținut separat.

`Clean_dataset.py` este un flux separat: citește implicit `data/processed/games.csv` și generează `data/processed/games_clean.csv`. Acest fișier nu trebuie confundat cu `games_clean2.csv`; cele două provin din fluxuri diferite.

## 4. Structura repository-ului

```text
Prezicere_meciuri_NBA/
├── analysis/
│   ├── EDA.py
│   ├── models.py
│   ├── Error_analysis.py
│   ├── Error_visualization.py
│   └── elo_simple_rule.py
├── extraction/
│   ├── Build_dataset.py
│   ├── Clean_dataset.py
│   ├── Fetch_games.py
│   ├── Fetch_injuries.py
│   ├── Fetch_players.py
│   ├── Roaster_features.py
│   ├── Scrape_bref.py
│   └── Scrape_bref_players.py
├── data/
│   ├── raw/                 # surse brute colectate
│   └── processed/           # dataseturi procesate; unele sunt locale
├── results/
│   ├── data_quality/
│   ├── eda/
│   ├── elo_simple_rule/
│   ├── error_analysis/
│   ├── error_visualizations/
│   ├── models/
│   └── models_optimized/
├── docs/
│   └── Etapa_1/             # prezentările etapei 1
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Instalare

Este recomandată utilizarea Python 3.10+ într-un mediu virtual. Comenzile de mai jos sunt pentru Linux/WSL și se execută din rădăcina repository-ului.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Pachetele din `requirements.txt` acoperă în principal colectarea și construirea datasetului. Pentru scripturile de analiză și modelare sunt necesare și pachetele folosite de acestea:

```bash
pip install scikit-learn scipy matplotlib seaborn joblib tabulate
```

Unele estimatoare sunt opționale. Pentru a le activa, instalează separat pachetele dorite:

```bash
pip install torch
pip install catboost
pip install lightgbm
pip install xgboost
```

Disponibilitatea CUDA depinde de versiunea bibliotecilor, drivere și hardware. Modul `mixed` verifică dacă backend-ul GPU poate efectua efectiv o operație de antrenare; modelele pentru care testul eșuează rulează pe CPU. Instalarea unui pachet nu garantează automat folosirea GPU-ului.

Pentru colectarea rapoartelor de accidentări, `nbainjuries` poate necesita un Java Runtime Environment disponibil în sistem.

## 6. Rularea pipeline-ului

Toate comenzile se execută din directorul rădăcină al repository-ului.

### 6.1. Colectarea datelor

Rulează scripturile de colectare dacă dorești să reconstruiești sursele brute. Scripturile pot sări peste fișierele care există deja.

```bash
python extraction/Fetch_games.py
python extraction/Fetch_players.py
python extraction/Scrape_bref.py
python extraction/Scrape_bref_players.py
python extraction/Fetch_injuries.py
```

### 6.2. Construirea datasetului principal

```bash
python extraction/Build_dataset.py
```

Rezultate principale:
- `data/processed/games_clean2.csv`
- rapoarte CSV de calitate în `results/data_quality/`

### 6.3. Analiză exploratorie (EDA)

```bash
python analysis/EDA.py
```

Pentru a indica explicit datasetul sau directorul de rezultate:

```bash
python analysis/EDA.py --data data/processed/games_clean2.csv --output results/eda
```

Opțiuni disponibile:
- `--no-models` — rulează partea descriptivă fără baseline-urile și evaluările walk-forward incluse în EDA;
- `--bootstrap N` — setează numărul de replicări bootstrap pentru intervalele de încredere;
- `--walk-forward-seasons N` — setează numărul de sezoane TRAIN folosite în evaluarea walk-forward.

EDA generează raportul `results/eda/eda_report.md`, inventarul `feature_lists.json`, tabele CSV și grafice.

### 6.4. Antrenarea și compararea modelelor

Comanda implicită folosește `games_clean2.csv` și salvează rezultatele în `results/models_optimized/`:

```bash
python analysis/models.py
```

Câteva variante utile:

```bash
# Test rapid al pipeline-ului (mai puține fold-uri/trial-uri)
python analysis/models.py --quick

# Rulează numai anumite modele
python analysis/models.py --device cpu --models logreg rf et hgb

# Cere execuție strict pe CUDA pentru modelele GPU selectate
python analysis/models.py --device cuda --models torch_logreg catboost

# Selectează candidatul după log-loss în loc de accuracy
python analysis/models.py --selection-metric logloss

# Refă tuning-ul chiar dacă există parametri salvați
python analysis/models.py --retune
```

Modele suportate de cod, în funcție de dependențele instalate: Logistic Regression, MLP, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, LightGBM, CatBoost, logistic regression în PyTorch și MLP în PyTorch.

Protocolul implementat:

1. Hiperparametrii sunt optimizați pe TRAIN prin fold-uri temporale walk-forward, folosind log-loss mediu drept obiectiv.
2. Imputarea și scalarea sunt învățate separat în fiecare fold.
3. Calibrarea Platt și pragurile de clasificare sunt estimate din predicții OOF (*out-of-fold*) ale TRAIN.
4. Candidatul final este ales pe VALIDATION, implicit după accuracy.
5. Pipeline-urile finale sunt refit pe TRAIN + VALIDATION.
6. TEST este folosit pentru raportarea finală, nu pentru alegerea modelului sau a pragului.

Modelarea exclude diferențele de accidentări `D_INJ_*` din predictorii principali, din cauza caracterului rar și selectiv al datelor istorice de injury reports.

### 6.5. Regula ELO simplă

Pe lângă modelele ML există un script separat care nu antrenează un model. Acesta prezice echipa câștigătoare comparând ratingurile ELO ajustate:

```bash
python analysis/elo_simple_rule.py
```

Regula este:

```text
ELO_home_adjusted = H_ELO + B
ELO_away_adjusted = A_ELO - B
Predicție = echipa cu ELO ajustat mai mare
```

Bonusurile implicite sunt `0, 25, 37.5, 50, 75`. Se pot specifica altele:

```bash
python analysis/elo_simple_rule.py --bonuses 25 30 35 36 40
```

Rezultatele sunt salvate în `results/elo_simple_rule/`. Bonusul trebuie ales pe VALIDATION; rezultatele TEST sunt doar raportate.

### 6.6. Analiza erorilor și vizualizări

După antrenarea modelelor:

```bash
python analysis/Error_analysis.py
python analysis/Error_visualization.py
```

Analiza erorilor investighează predicțiile greșite, predicțiile cu încredere excesivă, cazurile apropiate de prag și performanța pe segmente (sezoane, echipe, luni, zile și categorii de încredere). Vizualizările produc matrice de confuzie, ROC, Precision–Recall, diagrame de calibrare și evoluții ale performanței.

Aceste scripturi citesc implicit artefactele din `results/models_optimized/`; verifică existența fișierelor de predicții și a datasetului înainte de rulare.

## 7. Rezultatele modelării documentate

În raportul salvat în `results/models_optimized/summary.md`, candidatul selectat pe VALIDATION este `torch_logreg_raw`, cu pragul estimat din OOF TRAIN de **0,535**.

| Metrică | Validation | Test |
|---|---:|---:|
| Accuracy la pragul selectat | 67,67% | 68,41% |
| ROC-AUC | 0,7314 | 0,7420 |
| Log-loss | 0,6031 | 0,5939 |
| Brier score | 0,2084 | 0,2037 |

Aceste valori sunt cele din raportul existent în repository, nu o garanție privind rezultatele unei noi rulări. În raport, testul 2025–26 este marcat ca fiind consultat anterior în EDA; prin urmare, nu mai reprezintă un holdout complet neatins la nivelul întregului proiect. Testul nu trebuie folosit pentru ajustarea ulterioară a modelului sau a pragului.

### Rezultatele ELO ca referință

În experimentul separat din `results/elo_simple_rule/summary.md`, cel mai bun bonus din grila testată pe VALIDATION este **Home +36 / Away -36**, cu accuracy **66,69%**. Acest experiment este o regulă deterministă bazată pe ELO, nu un model ML antrenat. Valorile de pe TEST nu trebuie folosite pentru alegerea bonusului.

## 8. Interpretarea rezultatelor și limitări

- **Home court advantage:** rata victoriilor gazdelor este un reper important, dar poate varia între sezoane și perioade istorice.
- **Drift temporal:** performanța și distribuția caracteristicilor pot varia între sezoane; spliturile cronologice oferă o evaluare mai realistă decât o împărțire aleatorie.
- **Accidentări:** rapoartele istorice nu acoperă toate sezoanele și nu sunt disponibile pentru fiecare echipă sau meci. Lipsa unui raport nu trebuie interpretată automat ca absența accidentărilor.
- **Corelație vs. cauzalitate:** asocierile din EDA și analiza erorilor sunt descriptive.
- **Test inspectat anterior:** deși scriptul de modelare nu optimizează pe TEST în rularea documentată, EDA a inspectat deja splitul 2025–26. O evaluare complet oarbă ar necesita un set temporal nou, neconsultat.

## 9. Artefacte și rezultate

| Director | Conținut |
|---|---|
| `results/data_quality/` | rapoarte de integritate, acoperire și missingness |
| `results/eda/` | raport EDA, inventar features, tabele și grafice |
| `results/models_optimized/` | comparația modelelor, parametri, praguri, predicții și artefacte salvate |
| `results/elo_simple_rule/` | evaluarea regulii ELO simple |
| `results/error_analysis/` | raport și tabele de investigare a predicțiilor |
| `results/error_visualizations/` | matrici de confuzie și grafice de diagnostic |
| `docs/Etapa_1/` | prezentările realizate în etapa anterioară |

Dataseturile, predicțiile la nivel de meci și fișierele de audit pot fi voluminoase. Unele fișiere sunt păstrate local și ignorate de Git; pentru versionare sunt preferate codul, rapoartele compacte și rezultatele relevante.

## 10. Surse de date și biblioteci

- [NBA Stats](https://www.nba.com/stats)
- [nba_api](https://github.com/swar/nba_api)
- [Basketball-Reference](https://www.basketball-reference.com/)
- [nbainjuries](https://pypi.org/project/nbainjuries/)
- [scikit-learn](https://scikit-learn.org/)
- [PyTorch](https://pytorch.org/)
- [CatBoost](https://catboost.ai/)
- [LightGBM](https://lightgbm.readthedocs.io/)
- [XGBoost](https://xgboost.readthedocs.io/)

---

**Etapa 2** — extinderea proiectului de la colectarea și pregătirea datelor la analiza și evaluarea sistematică a modelelor de predicție a rezultatelor NBA.

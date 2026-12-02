# EDA COMPLET – Predictia rezultatelor meciurilor NBA

Sursa: C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\data\processed\games_clean2.csv
Dataset incarcat: 47,161 meciuri x 201 coloane; 60 baze H/A/D identificate.
Perioada: 1985-10-31 00:00:00 – 2026-04-12 00:00:00
Nota metodologica: EDA nu modifica CSV-ul sursa. Corelatiile si asocierile descriu datele, nu demonstreaza cauzalitate.

## 1. Prezentare generala a datasetului


```text
              metric      value
               games      47161
             columns        201
             seasons         41
paired_feature_bases         60
     numeric_columns        193
          date_start 1985-10-31
            date_end 2026-04-12
       home_win_rate   0.599012
           home_wins      28250
           away_wins      18911
         train_games      44711
    validation_games       1225
          test_games       1225
```

Intervalele cronologice si distributia tintei pe split:

```text
split  games date_start   date_end  seasons  home_win_rate  mean_margin  std_margin
train  44711 1985-10-31 2024-04-14       39         0.6017       3.2675     13.3896
  val   1225 2024-10-22 2025-04-13        1         0.5445       1.6922     15.8341
 test   1225 2025-10-21 2026-04-12        1         0.5543       1.7265     16.4323
```

Inventar: 60 baze de features, fiecare disponibila in H_/A_/D_ unde este definita.

```text
         column  base_feature family            role   dtype  missing_n  missing_pct  unique_nonmissing      mean      std
          A_ELO           ELO    ELO away team level float64          0          0.0              47161 1500.0560 109.2327
          D_ELO           ELO    ELO home minus away float64          0          0.0              47161    0.2566 156.5183
          H_ELO           ELO    ELO home team level float64          0          0.0              47161 1500.3126 109.0413
 A_EW15_DEF_RTG  EW15_DEF_RTG     EW away team level float64          0          0.0              47161  105.0985   4.4284
     A_EW15_EFG      EW15_EFG     EW away team level float64          0          0.0              47161    0.5014   0.0287
 A_EW15_NET_RTG  EW15_NET_RTG     EW away team level float64          0          0.0              47161    0.0577   4.9873
 A_EW15_OFF_RTG  EW15_OFF_RTG     EW away team level float64          0          0.0              47161  105.1562   4.8201
     A_EW15_PTS      EW15_PTS     EW away team level float64          0          0.0              47161  103.1440   7.8011
A_EW15_TOV_RATE EW15_TOV_RATE     EW away team level float64          0          0.0              47161    0.1515   0.0148
  A_EW5_DEF_RTG   EW5_DEF_RTG     EW away team level float64          0          0.0              47161  105.1256   5.1374
      A_EW5_EFG       EW5_EFG     EW away team level float64          0          0.0              47161    0.5018   0.0323
  A_EW5_NET_RTG   EW5_NET_RTG     EW away team level float64          0          0.0              47161    0.0977   5.9004
  A_EW5_OFF_RTG   EW5_OFF_RTG     EW away team level float64          0          0.0              47161  105.2233   5.5108
      A_EW5_PTS       EW5_PTS     EW away team level float64          0          0.0              47161  103.2054   8.3736
 A_EW5_TOV_RATE  EW5_TOV_RATE     EW away team level float64          0          0.0              47161    0.1513   0.0173
 D_EW15_DEF_RTG  EW15_DEF_RTG     EW home minus away float64          0          0.0              47161    0.0451   4.2667
     D_EW15_EFG      EW15_EFG     EW home minus away float64          0          0.0              47161   -0.0001   0.0270
 D_EW15_NET_RTG  EW15_NET_RTG     EW home minus away float64          0          0.0              47161   -0.0916   7.1089
 D_EW15_OFF_RTG  EW15_OFF_RTG     EW home minus away float64          0          0.0              47161   -0.0465   5.0410
     D_EW15_PTS      EW15_PTS     EW home minus away float64          0          0.0              47161   -0.0526   6.1309
D_EW15_TOV_RATE EW15_TOV_RATE     EW home minus away float64          0          0.0              47161    0.0001   0.0163
  D_EW5_DEF_RTG   EW5_DEF_RTG     EW home minus away float64          0          0.0              47161    0.0756   5.4735
      D_EW5_EFG       EW5_EFG     EW home minus away float64          0          0.0              47161   -0.0002   0.0335
  D_EW5_NET_RTG   EW5_NET_RTG     EW home minus away float64          0          0.0              47161   -0.1576   8.3714
  D_EW5_OFF_RTG   EW5_OFF_RTG     EW home minus away float64          0          0.0              47161   -0.0819   6.1324
      D_EW5_PTS       EW5_PTS     EW home minus away float64          0          0.0              47161   -0.1035   7.2978
 D_EW5_TOV_RATE  EW5_TOV_RATE     EW home minus away float64          0          0.0              47161    0.0001   0.0204
 H_EW15_DEF_RTG  EW15_DEF_RTG     EW home team level float64          0          0.0              47161  105.1436   4.4209
     H_EW15_EFG      EW15_EFG     EW home team level float64          0          0.0              47161    0.5013   0.0286
 H_EW15_NET_RTG  EW15_NET_RTG     EW home team level float64          0          0.0              47161   -0.0339   4.9772
 H_EW15_OFF_RTG  EW15_OFF_RTG     EW home team level float64          0          0.0              47161  105.1098   4.8063
     H_EW15_PTS      EW15_PTS     EW home team level float64          0          0.0              47161  103.0913   7.7880
H_EW15_TOV_RATE EW15_TOV_RATE     EW home team level float64          0          0.0              47161    0.1515   0.0148
  H_EW5_DEF_RTG   EW5_DEF_RTG     EW home team level float64          0          0.0              47161  105.2013   5.1219
      H_EW5_EFG       EW5_EFG     EW home team level float64          0          0.0              47161    0.5016   0.0321
```

... 150 randuri suplimentare in tables/feature_inventory.csv
Acoperirea pe sezon este un diagnostic orientativ: numarul de meciuri poate fi redus de sezonalitate speciala, meciuri fara istoric R5/R10 sau pierderi de extractie.

```text
 season split  games_in_dataset  teams  expected_games_reference  coverage_vs_reference_pct  games_below_reference  home_win_rate  mean_margin date_start   date_end  known_shortened_or_interrupted
1985-86 train               904     23                     943.0                    95.8643                   39.0         0.6538       4.6228 1985-10-31 1986-04-13                           False
1986-87 train               943     23                     943.0                   100.0000                    0.0         0.6649       5.1686 1986-10-31 1987-04-19                           False
1987-88 train               943     23                     943.0                   100.0000                    0.0         0.6787       5.8356 1987-11-06 1988-04-24                           False
1988-89 train              1019     25                    1025.0                    99.4146                    6.0         0.6771       5.6408 1988-11-04 1989-04-23                           False
1989-90 train              1101     27                    1107.0                    99.4580                    6.0         0.6449       5.0391 1989-11-03 1990-04-22                           False
1990-91 train              1107     27                    1107.0                   100.0000                    0.0         0.6594       4.7281 1990-11-02 1991-04-21                           False
1991-92 train              1107     27                    1107.0                   100.0000                    0.0         0.6314       4.4625 1991-11-01 1992-04-19                           False
1992-93 train              1107     27                    1107.0                   100.0000                    0.0         0.6107       4.0244 1992-11-06 1993-04-25                           False
1993-94 train              1107     27                    1107.0                   100.0000                    0.0         0.6116       4.0172 1993-11-05 1994-04-24                           False
1994-95 train              1107     27                    1107.0                   100.0000                    0.0         0.5971       3.1725 1994-11-04 1995-04-23                           False
1995-96 train              1183     29                    1189.0                    99.4954                    6.0         0.6027       3.2156 1995-11-03 1996-04-21                           False
1996-97 train              1189     29                    1189.0                   100.0000                    0.0         0.5753       2.5610 1996-11-01 1997-04-20                           False
1997-98 train              1189     29                    1189.0                   100.0000                    0.0         0.5955       2.9462 1997-10-31 1998-04-19                           False
1998-99 train               725     29                     725.0                   100.0000                    0.0         0.6234       3.4400 1999-02-05 1999-05-05                            True
1999-00 train              1189     29                    1189.0                   100.0000                    0.0         0.6106       3.5399 1999-11-02 2000-04-19                           False
2000-01 train              1189     29                    1189.0                   100.0000                    0.0         0.5980       2.9159 2000-10-31 2001-04-18                           False
2001-02 train              1189     29                    1189.0                   100.0000                    0.0         0.5913       3.3987 2001-10-30 2002-04-17                           False
2002-03 train              1186     29                    1189.0                    99.7477                    3.0         0.6273       3.8642 2002-10-29 2003-04-16                           False
2003-04 train              1189     29                    1189.0                   100.0000                    0.0         0.6140       3.5988 2003-10-28 2004-04-14                           False
2004-05 train              1230     30                    1230.0                   100.0000                    0.0         0.6049       3.1260 2004-11-02 2005-04-20                           False
2005-06 train              1230     30                    1230.0                   100.0000                    0.0         0.6033       3.3683 2005-11-01 2006-04-19                           False
2006-07 train              1230     30                    1230.0                   100.0000                    0.0         0.5911       2.9862 2006-10-31 2007-04-18                           False
2007-08 train              1230     30                    1230.0                   100.0000                    0.0         0.6008       3.4057 2007-10-30 2008-04-16                           False
2008-09 train              1230     30                    1230.0                   100.0000                    0.0         0.6081       3.2512 2008-10-28 2009-04-15                           False
2009-10 train              1230     30                    1230.0                   100.0000                    0.0         0.5943       2.7317 2009-10-27 2010-04-14                           False
2010-11 train              1230     30                    1230.0                   100.0000                    0.0         0.6041       3.1675 2010-10-26 2011-04-13                           False
2011-12 train               990     30                     990.0                   100.0000                    0.0         0.5859       2.8202 2011-12-25 2012-04-26                            True
2012-13 train              1229     30                    1230.0                    99.9187                    1.0         0.6119       3.2262 2012-10-30 2013-04-17                           False
2013-14 train              1230     30                    1230.0                   100.0000                    0.0         0.5805       2.5967 2013-10-29 2014-04-16                           False
2014-15 train              1230     30                    1230.0                   100.0000                    0.0         0.5748       2.4073 2014-10-28 2015-04-15                           False
```

... 11 randuri suplimentare in tables/season_coverage.csv

## 2. Verificari de integritate si cronologie


```text
                                               check status severity                                                                       detail
                                        GAME_ID unic   PASS     high                                                                  duplicate=0
                          fara valori lipsa: GAME_ID   PASS     high                                                                    missing=0
                        fara valori lipsa: GAME_DATE   PASS     high                                                                    missing=0
                           fara valori lipsa: SEASON   PASS     high                                                                    missing=0
                            fara valori lipsa: SPLIT   PASS     high                                                                    missing=0
                         fara valori lipsa: HOME_WIN   PASS     high                                                                    missing=0
                           fara valori lipsa: MARGIN   PASS     high                                                                    missing=0
                                      HOME_WIN binar   PASS     high                                                                valori=[0, 1]
                     HOME_WIN concorda cu MARGIN > 0   PASS     high                                                       mismatch=0; MARGIN=0=0
                                        fara egaluri   PASS   medium                                                                    egaluri=0
                           SPLIT doar train/val/test   PASS     high                                              valori=['test', 'train', 'val']
                  fiecare sezon intr-un singur split   PASS     high                                           sezoane impartite intre splituri=0
                   home si away sunt echipe diferite   PASS     high                                                             aceeasi echipa=0
                           ID-uri home/away complete   PASS     high                                                            randuri fara ID=0
                                fara valori infinite   PASS     high                                                                   infinite=0
                         splituri strict cronologice   PASS     high                          train.max < val.min: True; val.max < test.min: True
      INJ_BOTH_TEAMS_SUBMITTED concorda cu H/A flags   PASS   medium                                                                   mismatch=0
    ambele echipe raportate numai dupa matchup exact   PASS     high                                          both-submitted fara exact matchup=0
              matchup exact implica fisier D-1 gasit   PASS     high                                                  exact matchup fara fisier=0
                                     D_* = H_* - A_*   PASS     high features verificate=60, esecuri=0; detalii in difference_identity_checks.csv
D_INJ_OUT_N disponibil cand ambele echipe raporteaza   PASS   medium                                            missing in both-submitted games=0
 D_INJ_QD_N disponibil cand ambele echipe raporteaza   PASS   medium                                            missing in both-submitted games=0
                            raportul injury este D-1   PASS     high                             rapoarte verificate=7558, date diferite de D-1=0
        nu apar box-score features din meciul curent   PASS     high                                                     coloane suspecte=niciuna
```

Nu au fost detectate esecuri in verificarile principale de integritate.

```text
SPLIT   date_min   date_max  games
 test 2025-10-21 2026-04-12   1225
train 1985-10-31 2024-04-14  44711
  val 2024-10-22 2025-04-13   1225
```


## 3. Cronologia fiecarei echipe in fiecare sezon


```text
                             metric  value                                                                                      interpretation
               team/date duplicates      0                      O echipa apare de mai multe ori in aceeasi zi; verifica datele calendaristice.
                 team-season groups   1177                                                             Numar de serii echipa-sezon verificate.
      groups with non-unit GP steps     15    Poate indica meciuri filtrate/lipsa; builder-ul elimina intentionat partide fara istoric R5/R10.
groups whose first GP is above zero     35 Poate fi asteptat dupa filtrarea meciurilor initiale fara R5/R10; nu este singur dovada de leakage.
```


```text
   TEAM_ID  SEASON  games_in_dataset  first_games_played  last_games_played  non_unit_gp_steps  max_gp_step
1610612739 1989-90                81                 0.0               81.0                  1          2.0
1610612741 1989-90                81                 0.0               81.0                  1          2.0
1610612741 1995-96                81                 0.0               81.0                  1          2.0
1610612741 2002-03                81                 0.0               81.0                  1          2.0
1610612742 1988-89                81                 0.0               81.0                  1          2.0
1610612742 1995-96                81                 0.0               81.0                  1          2.0
1610612746 1988-89                80                 0.0               81.0                  1          3.0
1610612748 2002-03                81                 0.0               81.0                  1          2.0
1610612750 1995-96                81                 0.0               81.0                  1          2.0
1610612751 1989-90                81                 0.0               81.0                  1          2.0
1610612752 1989-90                81                 0.0               81.0                  1          2.0
1610612754 1995-96                81                 0.0               81.0                  1          2.0
1610612757 1989-90                81                 0.0               81.0                  1          2.0
1610612759 1988-89                81                 0.0               81.0                  1          2.0
1610612765 1988-89                81                 0.0               81.0                  1          2.0
1610612765 1985-86                77                 5.0               81.0                  0          1.0
1610612739 1985-86                78                 4.0               81.0                  0          1.0
1610612743 1985-86                78                 4.0               81.0                  0          1.0
1610612744 1985-86                78                 4.0               81.0                  0          1.0
1610612745 1985-86                78                 4.0               81.0                  0          1.0
1610612749 1985-86                78                 4.0               81.0                  0          1.0
1610612751 1985-86                78                 4.0               81.0                  0          1.0
1610612759 1985-86                78                 4.0               81.0                  0          1.0
1610612737 1985-86                79                 3.0               81.0                  0          1.0
1610612738 1985-86                79                 3.0               81.0                  0          1.0
```

... 1152 randuri suplimentare in tables/team_season_timeline_top_issues.csv

## 4. Valori lipsa: global, pe split si pe sezon


```text
                column  missing_n  missing_pct   dtype
           D_INJ_OUT_N      44622      94.6163 float64
            D_INJ_QD_N      44622      94.6163 float64
D_INJ_OUT_PREV_MIN_SUM      44622      94.6163 float64
 D_INJ_QD_PREV_MIN_SUM      44622      94.6163 float64
           A_INJ_OUT_N      43513      92.2648 float64
            A_INJ_QD_N      43513      92.2648 float64
A_INJ_OUT_PREV_MIN_SUM      43513      92.2648 float64
 A_INJ_QD_PREV_MIN_SUM      43513      92.2648 float64
           H_INJ_OUT_N      43417      92.0612 float64
            H_INJ_QD_N      43417      92.0612 float64
H_INJ_OUT_PREV_MIN_SUM      43417      92.0612 float64
 H_INJ_QD_PREV_MIN_SUM      43417      92.0612 float64
   INJ_REPORT_AGE_DAYS      39603      83.9740 float64
       INJ_REPORT_DATE      39603      83.9740     str
            D_PREV_SRS        550       1.1662 float64
           D_PREV_ORTG        550       1.1662 float64
           D_PREV_DRTG        550       1.1662 float64
           D_PREV_PACE        550       1.1662 float64
            H_PREV_SRS        279       0.5916 float64
           H_PREV_ORTG        279       0.5916 float64
           H_PREV_DRTG        279       0.5916 float64
           H_PREV_PACE        279       0.5916 float64
            A_PREV_SRS        277       0.5873 float64
           A_PREV_ORTG        277       0.5873 float64
           A_PREV_DRTG        277       0.5873 float64
           A_PREV_PACE        277       0.5873 float64
               GAME_ID          0       0.0000   int64
             H_TEAM_ID          0       0.0000   int64
   H_TEAM_ABBREVIATION          0       0.0000  string
           H_TEAM_NAME          0       0.0000  string
```

... 171 randuri suplimentare in tables/missingness_all_columns.csv

```text
             feature         family  home_missing_pct  away_missing_pct  difference_missing_pct  any_side_missing_pct
INJ_OUT_PREV_MIN_SUM         INJURY           92.0612           92.2648                 94.6163               94.6163
            INJ_QD_N         INJURY           92.0612           92.2648                 94.6163               94.6163
 INJ_QD_PREV_MIN_SUM         INJURY           92.0612           92.2648                 94.6163               94.6163
           INJ_OUT_N         INJURY           92.0612           92.2648                 94.6163               94.6163
           PREV_ORTG           PREV            0.5916            0.5873                  1.1662                1.1662
           PREV_PACE           PREV            0.5916            0.5873                  1.1662                1.1662
            PREV_SRS           PREV            0.5916            0.5873                  1.1662                1.1662
           PREV_DRTG           PREV            0.5916            0.5873                  1.1662                1.1662
                 B2B REST / CONTEXT            0.0000            0.0000                  0.0000                0.0000
                 ELO            ELO            0.0000            0.0000                  0.0000                0.0000
        EW15_DEF_RTG             EW            0.0000            0.0000                  0.0000                0.0000
            EW15_EFG             EW            0.0000            0.0000                  0.0000                0.0000
         EW5_OFF_RTG             EW            0.0000            0.0000                  0.0000                0.0000
         EW5_NET_RTG             EW            0.0000            0.0000                  0.0000                0.0000
             EW5_EFG             EW            0.0000            0.0000                  0.0000                0.0000
         EW5_DEF_RTG             EW            0.0000            0.0000                  0.0000                0.0000
       EW15_TOV_RATE             EW            0.0000            0.0000                  0.0000                0.0000
            EW15_PTS             EW            0.0000            0.0000                  0.0000                0.0000
        EW15_OFF_RTG             EW            0.0000            0.0000                  0.0000                0.0000
        EW15_NET_RTG             EW            0.0000            0.0000                  0.0000                0.0000
        EW5_TOV_RATE             EW            0.0000            0.0000                  0.0000                0.0000
             EW5_PTS             EW            0.0000            0.0000                  0.0000                0.0000
        GAMES_PLAYED REST / CONTEXT            0.0000            0.0000                  0.0000                0.0000
             R10_AST            R10            0.0000            0.0000                  0.0000                0.0000
         R10_DEF_RTG            R10            0.0000            0.0000                  0.0000                0.0000
             R10_EFG            R10            0.0000            0.0000                  0.0000                0.0000
         R10_FG3_PCT            R10            0.0000            0.0000                  0.0000                0.0000
          R10_FG_PCT            R10            0.0000            0.0000                  0.0000                0.0000
          R10_FT_PCT            R10            0.0000            0.0000                  0.0000                0.0000
         R10_FT_RATE            R10            0.0000            0.0000                  0.0000                0.0000
         R10_NET_RTG            R10            0.0000            0.0000                  0.0000                0.0000
         R10_OFF_RTG            R10            0.0000            0.0000                  0.0000                0.0000
            R10_POSS            R10            0.0000            0.0000                  0.0000                0.0000
             R10_PTS            R10            0.0000            0.0000                  0.0000                0.0000
         R10_PTS_OPP            R10            0.0000            0.0000                  0.0000                0.0000
             R10_REB            R10            0.0000            0.0000                  0.0000                0.0000
             R10_TOV            R10            0.0000            0.0000                  0.0000                0.0000
        R10_TOV_RATE            R10            0.0000            0.0000                  0.0000                0.0000
              R5_AST             R5            0.0000            0.0000                  0.0000                0.0000
          R5_DEF_RTG             R5            0.0000            0.0000                  0.0000                0.0000
```

... 20 randuri suplimentare in tables/missingness_by_feature_family.csv
Lipsurile INJ_* sunt separate explicit: un raport neprezentat nu inseamna zero accidentari.

```text
               feature  missing_when_both_submitted_pct  missing_when_not_both_submitted_pct  n_both_submitted  n_not_both_submitted
           D_INJ_OUT_N                              0.0                                100.0              2539                 44622
            D_INJ_QD_N                              0.0                                100.0              2539                 44622
D_INJ_OUT_PREV_MIN_SUM                              0.0                                100.0              2539                 44622
 D_INJ_QD_PREV_MIN_SUM                              0.0                                100.0              2539                 44622
```


## 5. Acoperirea rapoartelor de accidentari D-1


```text
 SEASON  games  report_file_games  exact_matchup_games  both_teams_submitted_games  home_submitted_games  away_submitted_games  report_file_coverage_pct  exact_matchup_coverage_pct  both_submitted_coverage_pct  home_submitted_coverage_pct  away_submitted_coverage_pct
1985-86    904                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1986-87    943                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1987-88    943                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1988-89   1019                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1989-90   1101                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1990-91   1107                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1991-92   1107                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1992-93   1107                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1993-94   1107                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1994-95   1107                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1995-96   1183                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1996-97   1189                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1997-98   1189                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1998-99    725                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
1999-00   1189                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2000-01   1189                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2001-02   1189                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2002-03   1186                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2003-04   1189                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2004-05   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2005-06   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2006-07   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2007-08   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2008-09   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2009-10   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2010-11   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2011-12    990                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2012-13   1229                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2013-14   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
2014-15   1230                0.0                  0.0                           0                   0.0                   0.0                       0.0                         0.0                          0.0                          0.0                          0.0
```

... 11 randuri suplimentare in tables/injury_coverage_by_season.csv
Acoperirea in era rapoartelor incepe la primul meci cu fisier D-1: 2019-12-19.

```text
           period  games  D1_file_pct  exact_matchup_pct  both_teams_submitted_pct  home_team_submitted_pct  away_team_submitted_pct period_start
      all dataset  47161      16.0260            16.0175                    5.3837                   7.9388                   7.7352   1985-10-31
injury-report era   7864      96.1089            96.0580                   32.2864                  47.6094                  46.3886   2019-12-19
```


```text
 reports  mean_age_days  min_age_days  max_age_days  not_one_day_old
    7558            1.0           1.0           1.0                0
```

Asocierea descriptiva dintre dezechilibrul de absente si rezultat. Subsetul contine numai meciuri in care ambele echipe au trimis raport; nu este interpretare cauzala.

```text
               feature injury_balance  games  home_win_rate  mean_margin  mean_difference
           D_INJ_OUT_N     Home fewer   1140         0.6175       3.8167          -2.1904
           D_INJ_OUT_N          Equal    464         0.5453       1.3060           0.0000
           D_INJ_OUT_N      Home more    935         0.4449      -1.7936           2.0674
            D_INJ_QD_N     Home fewer    789         0.5716       2.1838          -1.7047
            D_INJ_QD_N          Equal    799         0.5257       1.0138           0.0000
            D_INJ_QD_N      Home more    951         0.5279       0.7855           1.7613
D_INJ_OUT_PREV_MIN_SUM     Home fewer   1303         0.6209       4.0829         -43.9742
D_INJ_OUT_PREV_MIN_SUM          Equal     22         0.5909       0.9545          -0.0120
D_INJ_OUT_PREV_MIN_SUM      Home more   1214         0.4539      -1.6977          43.1525
 D_INJ_QD_PREV_MIN_SUM     Home fewer    936         0.5812       2.4786         -35.0587
 D_INJ_QD_PREV_MIN_SUM          Equal    531         0.5292       0.9266           0.0012
 D_INJ_QD_PREV_MIN_SUM      Home more   1072         0.5112       0.4366          35.7898
```


## 6. Variabilele tinta: HOME_WIN si MARGIN


```text
                class  games  share_pct
Away win (HOME_WIN=0)  18911    40.0988
Home win (HOME_WIN=1)  28250    59.9012
```


```text
SPLIT  games  home_wins  home_win_rate  margin_mean  margin_median  margin_std  margin_q05  margin_q95
train  44711      26904         0.6017       3.2675            4.0     13.3896       -19.0        25.0
  val   1225        667         0.5445       1.6922            2.0     15.8341       -24.8        27.0
 test   1225        679         0.5543       1.7265            3.0     16.4323       -27.0        28.0
```


```text
 SEASON  games  home_wins  home_win_rate  mean_margin  median_margin  std_margin  home_win_ci95_low  home_win_ci95_high
1985-86    904        591         0.6538       4.6228            5.0     12.6193             0.6222              0.6841
1986-87    943        627         0.6649       5.1686            6.0     13.1733             0.6342              0.6943
1987-88    943        640         0.6787       5.8356            6.0     12.4534             0.6482              0.7077
1988-89   1019        690         0.6771       5.6408            6.0     13.5019             0.6478              0.7051
1989-90   1101        710         0.6449       5.0391            6.0     12.9008             0.6161              0.6726
1990-91   1107        730         0.6594       4.7281            6.0     13.2085             0.6310              0.6868
1991-92   1107        699         0.6314       4.4625            5.0     13.2447             0.6026              0.6594
1992-93   1107        676         0.6107       4.0244            4.0     13.5049             0.5816              0.6390
1993-94   1107        677         0.6116       4.0172            5.0     13.6114             0.5825              0.6398
1994-95   1107        661         0.5971       3.1725            4.0     13.3835             0.5679              0.6256
1995-96   1183        713         0.6027       3.2156            4.0     13.1511             0.5745              0.6302
1996-97   1189        684         0.5753       2.5610            3.0     13.2795             0.5470              0.6031
1997-98   1189        708         0.5955       2.9462            4.0     13.3507             0.5673              0.6230
1998-99    725        452         0.6234       3.4400            4.0     12.3021             0.5876              0.6580
1999-00   1189        726         0.6106       3.5399            4.0     13.0220             0.5826              0.6379
2000-01   1189        711         0.5980       2.9159            4.0     12.6330             0.5698              0.6255
2001-02   1189        703         0.5913       3.3987            4.0     13.0568             0.5631              0.6189
2002-03   1186        744         0.6273       3.8642            5.0     12.6990             0.5994              0.6544
2003-04   1189        730         0.6140       3.5988            5.0     12.0334             0.5860              0.6412
2004-05   1230        744         0.6049       3.1260            4.0     12.2628             0.5773              0.6318
2005-06   1230        742         0.6033       3.3683            4.0     12.3634             0.5756              0.6302
2006-07   1230        727         0.5911       2.9862            4.0     12.8088             0.5633              0.6182
2007-08   1230        739         0.6008       3.4057            4.0     13.6294             0.5732              0.6278
2008-09   1230        748         0.6081       3.2512            5.0     13.0557             0.5806              0.6350
2009-10   1230        731         0.5943       2.7317            4.0     13.2352             0.5666              0.6214
2010-11   1230        743         0.6041       3.1675            4.0     12.6694             0.5765              0.6310
2011-12    990        580         0.5859       2.8202            4.0     13.4363             0.5549              0.6162
2012-13   1229        752         0.6119       3.2262            4.0     13.1700             0.5843              0.6387
2013-14   1230        714         0.5805       2.5967            3.0     13.2529             0.5527              0.6078
2014-15   1230        707         0.5748       2.4073            4.0     13.4711             0.5470              0.6021
2015-16   1230        724         0.5886       2.6748            4.0     13.3390             0.5609              0.6158
2016-17   1230        718         0.5837       3.1488            4.0     13.6862             0.5560              0.6110
2017-18   1230        712         0.5789       2.1057            3.0     13.6555             0.5511              0.6062
2018-19   1230        729         0.5927       2.7244            4.0     14.4067             0.5650              0.6198
2019-20   1059        584         0.5515       2.1303            3.0     14.0955             0.5214              0.5812
```

... 6 randuri suplimentare in tables/target_by_season.csv

```text
    n   mean     std  median   skew  kurtosis_excess   q01   q05  q95  q99
44711 3.2675 13.3896     4.0 0.0012           0.2718 -29.0 -19.0 25.0 35.0
```


```text
      era  games  home_win_rate  mean_margin  std_margin
pana-1989   4910         0.6635       5.2652     12.9473
  1990-99  11010         0.6109       3.6006     13.2516
  2000-09  12133         0.6032       3.2621     12.7876
  2010-19  11888         0.5857       2.7059     13.5200
    2020+   7220         0.5518       1.8062     15.3737
```

Trend liniar descriptiv al home-win-rate: -0.0247 rata pe deceniu; p=1.99e-12, R²=0.723. Nu este relatie cauzala si poate fi influentat de COVID si schimbari de reguli.

## 7. Distributii, variabilitate si outlieri ai feature-urilor


```text
              feature         family     n  missing_train_pct    mean      std  median       q01       q05      q95      q99       min      max    skew  kurtosis_excess  pct_outside_1_5IQR  pct_outside_3IQR  pct_zero  unique
          D_REST_DAYS REST / CONTEXT 44711             0.0000  0.2567   1.1364  0.0000   -3.0000   -1.0000   2.0000   4.0000   -6.0000   6.0000  0.4455           4.5240              7.0654            0.9013   48.5697      13
        D_R10_FG3_PCT            R10 44711             0.0000 -0.0002   0.0754 -0.0005   -0.2057   -0.1175   0.1182   0.2086   -0.5197   0.4870  0.0344           2.6395              3.8961            0.4585    0.0358    9661
         D_R5_FG3_PCT             R5 44711             0.0000 -0.0001   0.0993 -0.0002   -0.2666   -0.1562   0.1578   0.2724   -0.6500   0.7084 -0.0123           2.2139              3.7932            0.3042    0.0626   10723
D_INJ_QD_PREV_MIN_SUM         INJURY  1756            96.0726  2.3581  36.8197  0.0000 -101.9300  -57.7500  62.2250  91.8800 -161.9000 172.5000 -0.2084           1.3678              1.9932            0.1139   22.4943     994
          D_PREV_PACE           PREV 44161             1.2301 -0.0005   3.3784  0.0000   -8.2000   -5.4000   5.4000   8.2000  -21.8000  21.8000  0.0029           1.3575              1.4674            0.0996    1.3202     473
           D_R10_POSS            R10 44711             0.0000 -0.0174   4.4424  0.0080  -10.5836   -7.2200   7.1720  10.6276  -28.5357  30.9720  0.0172           0.7625              1.2793            0.0582    0.0313   13247
            D_R5_POSS             R5 44711             0.0000 -0.0237   5.1188 -0.0160  -12.2080   -8.3600   8.2720  12.2640  -28.4320  37.5280 -0.0021           0.5351              1.1764            0.0201    0.0470    9443
      D_EW15_TOV_RATE             EW 44711             0.0000  0.0001   0.0163 -0.0000   -0.0383   -0.0268   0.0267   0.0384   -0.0835   0.0777 -0.0056           0.2877              1.0221            0.0157    0.0000   44711
        D_R10_PTS_OPP            R10 44711             0.0000  0.0865   7.9588  0.0000  -18.2000  -12.9000  13.2000  18.8000  -40.8000  45.5000  0.0232           0.1538              0.7828            0.0112    0.5368    1042
           D_EW15_PTS             EW 44711             0.0000 -0.0515   6.1491 -0.0320  -14.5903  -10.1680  10.0454  14.4962  -30.5178  27.2898 -0.0043           0.1884              0.9349            0.0089    0.0000   44711
            D_R10_TOV            R10 44711             0.0000  0.0087   2.3587  0.0000   -5.5000   -3.9000   3.9000   5.6000  -14.0714  10.8000 -0.0053           0.1710              0.8186            0.0067    1.7490     575
         D_R5_FT_RATE             R5 44711             0.0000 -0.0006   0.0770 -0.0005   -0.1857   -0.1270   0.1254   0.1826   -0.3732   0.3374 -0.0124           0.2263              1.1026            0.0045    0.0000   44711
         D_R5_PTS_OPP             R5 44711             0.0000  0.0803   9.5249  0.0000  -21.6000  -15.6000  15.8000  22.4000  -48.2000  65.4000  0.0242           0.1006              0.7627            0.0045    0.7962     664
   D_SCHED_ROAD_GAMES          SCHED 44711             0.0000 -0.9678   1.2783 -1.0000   -5.0000   -4.0000   0.0000   0.0000  -10.0000   0.0000 -1.5592           2.4956              0.6732            0.0045   49.7171      11
          D_R5_FG_PCT             R5 44711             0.0000 -0.0004   0.0402 -0.0002   -0.0942   -0.0664   0.0656   0.0936   -0.1672   0.1976  0.0023           0.0219              0.7381            0.0022    0.0828    5530
            D_R10_PTS            R10 44711             0.0000 -0.1076   7.9552 -0.1000  -18.8000  -13.2000  13.0000  18.5000  -38.3000  36.7000 -0.0018           0.0836              0.7649            0.0022    0.5256    1025
        D_R5_TOV_RATE             R5 44711             0.0000  0.0001   0.0282  0.0001   -0.0658   -0.0463   0.0463   0.0656   -0.1438   0.1173 -0.0085           0.0531              0.7806            0.0022    0.0000   44711
 D_SCHED_GAMES_PREV7D          SCHED 44711             0.0000 -0.0701   0.8715  0.0000   -2.0000   -1.0000   1.0000   2.0000   -4.0000   4.0000 -0.0289           0.0649              2.9366            0.0022   46.0088       9
             D_R5_TOV             R5 44711             0.0000  0.0057   2.9180  0.0000   -6.8000   -4.8000   4.8000   6.8000  -15.0000  12.2000 -0.0093           0.0802              0.6508            0.0022    2.7040     330
             D_R5_AST             R5 44711             0.0000 -0.0689   4.1207  0.0000   -9.6000   -6.8000   6.8000   9.6000  -21.2000  18.8000  0.0103           0.0941              0.9371            0.0022    2.0353     461
       D_EW5_TOV_RATE             EW 44711             0.0000  0.0001   0.0204  0.0000   -0.0481   -0.0333   0.0335   0.0485   -0.0953   0.0933  0.0027           0.1336              0.8566            0.0022    0.0000   44711
        D_EW5_OFF_RTG             EW 44711             0.0000 -0.0845   6.1119 -0.0752  -14.3497  -10.2006   9.9744  14.0739  -24.5685  22.8013 -0.0067          -0.0379              0.6933            0.0000    0.0000   44711
       D_EW15_OFF_RTG             EW 44711             0.0000 -0.0468   5.0287 -0.0421  -11.7137   -8.3139   8.2772  11.5746  -21.2727  21.5305 -0.0033          -0.0395              0.6553            0.0000    0.0000   44711
       D_EW15_NET_RTG             EW 44711             0.0000 -0.0948   7.0380 -0.0999  -16.0120  -11.7260  11.5832  15.7441  -26.3322  25.2345 -0.0001          -0.2172              0.3310            0.0000    0.0000   44711
           D_EW15_EFG             EW 44711             0.0000 -0.0001   0.0270 -0.0001   -0.0634   -0.0445   0.0440   0.0630   -0.1202   0.1175 -0.0094           0.0387              0.7537            0.0000    0.0000   44711
       D_EW15_DEF_RTG             EW 44711             0.0000  0.0480   4.2384  0.0387   -9.6054   -6.9668   7.0520   9.7227  -17.8386  18.7157  0.0001          -0.1510              0.4138            0.0000    0.0000   44711
                D_B2B REST / CONTEXT 44711             0.0000 -0.1508   0.5333  0.0000   -1.0000   -1.0000   1.0000   1.0000   -1.0000   1.0000 -0.1235           0.1717              0.0000            0.0000   69.2872       3
                D_ELO            ELO 44711             0.0000  0.1443 155.8022  0.5319 -351.4501 -258.0825 258.7051 350.5769 -553.9425 583.7784  0.0027          -0.1995              0.3914            0.0000    0.0000   44711
         D_R10_FG_PCT            R10 44711             0.0000 -0.0002   0.0320 -0.0002   -0.0751   -0.0530   0.0522   0.0741   -0.1310   0.1304 -0.0066           0.0209              0.7291            0.0000    0.0895    5620
            D_R10_EFG            R10 44711             0.0000 -0.0002   0.0370 -0.0002   -0.0870   -0.0612   0.0610   0.0857   -0.1582   0.1348 -0.0140          -0.0115              0.7090            0.0000    0.0000   44711
```

... 30 randuri suplimentare in tables/feature_distribution_stats.csv

## 8. Evolutia jocului NBA si drift pe sezoane


```text
 SEASON  games  R10_PTS  R10_FG3_PCT  R10_POSS  R10_EFG  R10_TOV_RATE  R10_FT_RATE  R10_NET_RTG  R10_OFF_RTG  R10_DEF_RTG
1985-86    904 110.2258       0.2347  105.5007   0.4937        0.1668       0.3486       0.0026     104.5699     104.5672
1986-87    943 109.8022       0.2605  104.2111   0.4891        0.1604       0.3479      -0.0050     105.4547     105.4597
1987-88    943 108.2326       0.2864  102.8499   0.4908        0.1599       0.3381       0.0343     105.3156     105.2814
1988-89   1019 109.2990       0.2945  104.0569   0.4912        0.1616       0.3295       0.0039     105.1560     105.1521
1989-90   1101 106.9356       0.3020  101.5116   0.4899        0.1538       0.3320      -0.0097     105.4286     105.4383
1990-91   1107 106.3735       0.3001  101.0984   0.4892        0.1540       0.3244       0.0178     105.2622     105.2444
1991-92   1107 105.5285       0.3156  100.0379   0.4884        0.1509       0.3125       0.0152     105.5460     105.5308
1992-93   1107 105.2981       0.3251   99.7514   0.4924        0.1540       0.3266       0.0442     105.6614     105.6172
1993-94   1107 101.5064       0.3267   97.7220   0.4865        0.1580       0.3217       0.0106     103.9235     103.9129
1994-95   1107 101.5730       0.3560   95.9767   0.5006        0.1604       0.3370       0.0348     105.8783     105.8435
1995-96   1183  99.6739       0.3614   94.5980   0.5000        0.1612       0.3378      -0.0111     105.4217     105.4329
1996-97   1189  96.8182       0.3591   93.4246   0.4946        0.1673       0.3239       0.0354     103.6879     103.6524
1997-98   1189  95.7913       0.3407   93.7625   0.4804        0.1649       0.3350       0.0150     102.2153     102.2003
1998-99    725  91.9319       0.3339   92.3969   0.4683        0.1658       0.3383       0.0288      99.5638      99.5350
1999-00   1189  97.1518       0.3494   96.0670   0.4790        0.1608       0.3140       0.0228     101.2012     101.1784
2000-01   1189  94.9368       0.3494   94.5972   0.4749        0.1588       0.3148       0.0197     100.4243     100.4046
2001-02   1189  95.4892       0.3500   94.0986   0.4776        0.1539       0.2984       0.0297     101.5433     101.5137
2002-03   1186  95.1452       0.3439   94.3535   0.4757        0.1577       0.3074       0.0484     100.8733     100.8248
2003-04   1189  93.4748       0.3437   93.3624   0.4718        0.1594       0.3061       0.0328     100.1193     100.0865
2004-05   1230  96.8591       0.3513   94.2049   0.4825        0.1544       0.3294       0.0291     102.8693     102.8402
2005-06   1230  97.1941       0.3544   93.8767   0.4909        0.1530       0.3387       0.0284     103.5647     103.5363
2006-07   1230  98.5322       0.3527   95.1458   0.4966        0.1589       0.3321       0.0160     103.5856     103.5696
2007-08   1230  99.8167       0.3580   95.3060   0.4985        0.1486       0.3134       0.0263     104.7551     104.7288
2008-09   1230 100.0319       0.3625   94.8959   0.5009        0.1477       0.3089       0.0272     105.4349     105.4077
2009-10   1230 100.2650       0.3511   95.6751   0.5011        0.1481       0.3051       0.0370     104.8497     104.8127
2010-11   1230  99.7323       0.3548   95.2872   0.5005        0.1489       0.3045       0.0169     104.6968     104.6799
2011-12    990  96.5515       0.3438   94.5553   0.4896        0.1538       0.2825       0.0296     102.1768     102.1472
2012-13   1229  97.9974       0.3548   95.1189   0.4971        0.1529       0.2744       0.0269     103.1050     103.0781
2013-14   1230 100.7338       0.3571   97.0142   0.5019        0.1509       0.2865       0.0399     103.9057     103.8658
2014-15   1230 100.1265       0.3484   97.0584   0.4979        0.1476       0.2780       0.0198     103.2465     103.2267
2015-16   1230 102.5234       0.3513   98.7321   0.5033        0.1453       0.2810       0.0223     103.9242     103.9019
2016-17   1230 105.4458       0.3568   99.3734   0.5146        0.1405       0.2746       0.0169     106.1952     106.1783
2017-18   1230 106.3043       0.3611  100.0316   0.5223        0.1423       0.2562       0.0322     106.3301     106.2979
2018-19   1230 110.7427       0.3548  102.9488   0.5244        0.1372       0.2617       0.0157     107.6260     107.6103
2019-20   1059 111.7066       0.3572  103.3519   0.5297        0.1392       0.2603       0.1022     108.1680     108.0659
```

... 6 randuri suplimentare in tables/league_feature_trends.csv
Trendurile de volum/eficienta variaza intre ere. Distributiile din trecut nu sunt automat identice cu cele din sezonul test; evaluarea out-of-time este obligatorie.

## 9. Relatia dintre feature-uri si HOME_WIN / MARGIN (fit diagnostic pe TRAIN)

AUC univariat este orientat in directia favorabila (max(AUC, 1-AUC)); 0.50 = fara separare. AUC si MI sunt univariate, nu reprezinta performanta unui model multivariabil.

```text
               feature family  n_nonmissing  coverage_train_pct  pearson_margin  spearman_margin  auc_raw  auc_oriented  direction  auc_lift_over_random  mutual_information
                 D_ELO    ELO         44711            100.0000          0.4223           0.4238   0.7213        0.7213          1                0.2213              0.0709
        D_EW15_NET_RTG     EW         44711            100.0000          0.4214           0.4226   0.7198        0.7198          1                0.2198              0.0731
      D_SEASON_NET_RTG SEASON         44711            100.0000          0.4087           0.4069   0.7116        0.7116          1                0.2116              0.0663
         D_EW5_NET_RTG     EW         44711            100.0000          0.3853           0.3855   0.7006        0.7006          1                0.2006              0.0660
      D_SEASON_WIN_PCT SEASON         44711            100.0000          0.3544           0.3778   0.6994        0.6994          1                0.1994              0.0597
         D_R10_NET_RTG    R10         44711            100.0000          0.3611           0.3618   0.6887        0.6887          1                0.1887              0.0548
        D_EW15_OFF_RTG     EW         44711            100.0000          0.3446           0.3416   0.6778        0.6778          1                0.1778              0.0474
            D_PREV_SRS   PREV         44161             98.7699          0.3204           0.3230   0.6692        0.6692          1                0.1692              0.0454
         D_EW5_OFF_RTG     EW         44711            100.0000          0.3051           0.3012   0.6578        0.6578          1                0.1578              0.0398
          D_R5_NET_RTG     R5         44711            100.0000          0.3045           0.3029   0.6573        0.6573          1                0.1573              0.0325
            D_EW15_EFG     EW         44711            100.0000          0.2973           0.2974   0.6557        0.6557          1                0.1557              0.0389
        D_EW15_DEF_RTG     EW         44711            100.0000         -0.2909          -0.2934   0.3483        0.6517         -1                0.1517              0.0314
         D_R10_OFF_RTG    R10         44711            100.0000          0.2825           0.2790   0.6464        0.6464          1                0.1464              0.0309
           D_PREV_ORTG   PREV         44161             98.7699          0.2572           0.2576   0.6355        0.6355          1                0.1355              0.0230
             D_EW5_EFG     EW         44711            100.0000          0.2564           0.2547   0.6346        0.6346          1                0.1346              0.0245
           D_PREV_DRTG   PREV         44161             98.7699         -0.2392          -0.2430   0.3732        0.6268         -1                0.1268              0.0179
         D_EW5_DEF_RTG     EW         44711            100.0000         -0.2436          -0.2448   0.3740        0.6260         -1                0.1260              0.0167
             D_R10_EFG    R10         44711            100.0000          0.2351           0.2341   0.6242        0.6242          1                0.1242              0.0252
          D_R5_OFF_RTG     R5         44711            100.0000          0.2356           0.2315   0.6214        0.6214          1                0.1214              0.0224
            D_EW15_PTS     EW         44711            100.0000          0.2325           0.2287   0.6181        0.6181          1                0.1181              0.0205
         D_R10_DEF_RTG    R10         44711            100.0000         -0.2208          -0.2223   0.3853        0.6147         -1                0.1147              0.0209
          D_R10_FG_PCT    R10         44711            100.0000          0.2120           0.2116   0.6126        0.6126          1                0.1126              0.0228
         D_R10_PTS_OPP    R10         44711            100.0000         -0.2054          -0.2062   0.3933        0.6067         -1                0.1067              0.0219
             D_EW5_PTS     EW         44711            100.0000          0.2077           0.2034   0.6056        0.6056          1                0.1056              0.0160
D_INJ_OUT_PREV_MIN_SUM INJURY          1756              3.9274         -0.2172          -0.2103   0.3957        0.6043         -1                0.1043              0.0011
              D_R5_EFG     R5         44711            100.0000          0.1937           0.1924   0.6021        0.6021          1                0.1021              0.0157
             D_R10_PTS    R10         44711            100.0000          0.1940           0.1902   0.5986        0.5986          1                0.0986              0.0149
           D_INJ_OUT_N INJURY          1756              3.9274         -0.1871          -0.1973   0.4052        0.5948         -1                0.0948              0.0008
           D_R5_FG_PCT     R5         44711            100.0000          0.1735           0.1724   0.5913        0.5913          1                0.0913              0.0097
          D_R5_DEF_RTG     R5         44711            100.0000         -0.1749          -0.1755   0.4100        0.5900         -1                0.0900              0.0115
```

... 30 randuri suplimentare in tables/feature_target_relationships.csv

```text
        family  features  best_auc  median_auc  best_mi  median_coverage_pct
           ELO         1    0.7213      0.7213   0.0709             100.0000
            EW        12    0.7198      0.6431   0.0731             100.0000
        SEASON         2    0.7116      0.7055   0.0663             100.0000
           R10        15    0.6887      0.5816   0.0548             100.0000
          PREV         4    0.6692      0.6312   0.0454              98.7699
            R5        15    0.6573      0.5683   0.0325             100.0000
        INJURY         4    0.6043      0.5538   0.0022               3.9274
REST / CONTEXT         3    0.5264      0.5211   0.0091             100.0000
         SCHED         4    0.5135      0.5128   0.0033             100.0000
```

Perechi cu |Pearson r| >= 0.95 in TRAIN: 6. Raportul este diagnostic; nu sterge automat variabile.

```text
    feature_1      feature_2  abs_pearson_r family_1 family_2
        D_ELO D_EW15_NET_RTG         0.9690      ELO       EW
     D_R5_TOV  D_R5_TOV_RATE         0.9618       R5       R5
    D_EW5_PTS      D_R10_PTS         0.9579       EW      R10
    D_R10_TOV D_R10_TOV_RATE         0.9564      R10      R10
D_EW5_NET_RTG  D_R10_NET_RTG         0.9560       EW      R10
D_EW5_OFF_RTG  D_R10_OFF_RTG         0.9502       EW      R10
```


## 10. Stabilitatea semnalului pe train / validation / test

AUC-urile din validation/test pastreaza directia invatata in TRAIN. O inversare de semnal este vizibila ca AUC sub 0.50.

```text
               feature family  train_auc_oriented  train_auc_same_direction  train_n  val_auc_same_direction  val_n  test_auc_same_direction  test_n  test_auc_delta_vs_train
                 D_ELO    ELO              0.7213                    0.7213    44711                  0.7219   1225                   0.7384    1225                   0.0170
        D_EW15_NET_RTG     EW              0.7198                    0.7198    44711                  0.7255   1225                   0.7364    1225                   0.0166
      D_SEASON_NET_RTG SEASON              0.7116                    0.7116    44711                  0.7167   1225                   0.7416    1225                   0.0301
         D_EW5_NET_RTG     EW              0.7006                    0.7006    44711                  0.7183   1225                   0.7271    1225                   0.0265
      D_SEASON_WIN_PCT SEASON              0.6994                    0.6994    44711                  0.6932   1225                   0.7179    1225                   0.0186
         D_R10_NET_RTG    R10              0.6887                    0.6887    44711                  0.7083   1225                   0.7141    1225                   0.0254
        D_EW15_OFF_RTG     EW              0.6778                    0.6778    44711                  0.6888   1225                   0.7012    1225                   0.0233
            D_PREV_SRS   PREV              0.6692                    0.6692    44161                  0.6475   1225                   0.6358    1225                  -0.0334
         D_EW5_OFF_RTG     EW              0.6578                    0.6578    44711                  0.6820   1225                   0.6769    1225                   0.0192
          D_R5_NET_RTG     R5              0.6573                    0.6573    44711                  0.6834   1225                   0.6903    1225                   0.0330
            D_EW15_EFG     EW              0.6557                    0.6557    44711                  0.6671   1225                   0.6310    1225                  -0.0247
        D_EW15_DEF_RTG     EW              0.6517                    0.6517    44711                  0.6694   1225                   0.7008    1225                   0.0491
         D_R10_OFF_RTG    R10              0.6464                    0.6464    44711                  0.6730   1225                   0.6547    1225                   0.0083
           D_PREV_ORTG   PREV              0.6355                    0.6355    44161                  0.6144   1225                   0.6143    1225                  -0.0212
             D_EW5_EFG     EW              0.6346                    0.6346    44711                  0.6535   1225                   0.6114    1225                  -0.0231
           D_PREV_DRTG   PREV              0.6268                    0.6268    44161                  0.6406   1225                   0.6199    1225                  -0.0069
         D_EW5_DEF_RTG     EW              0.6260                    0.6260    44711                  0.6452   1225                   0.6886    1225                   0.0626
             D_R10_EFG    R10              0.6242                    0.6242    44711                  0.6419   1225                   0.5919    1225                  -0.0324
          D_R5_OFF_RTG     R5              0.6214                    0.6214    44711                  0.6575   1225                   0.6400    1225                   0.0185
            D_EW15_PTS     EW              0.6181                    0.6181    44711                  0.6610   1225                   0.6401    1225                   0.0220
         D_R10_DEF_RTG    R10              0.6147                    0.6147    44711                  0.6363   1225                   0.6821    1225                   0.0674
          D_R10_FG_PCT    R10              0.6126                    0.6126    44711                  0.6410   1225                   0.5887    1225                  -0.0239
         D_R10_PTS_OPP    R10              0.6067                    0.6067    44711                  0.6272   1225                   0.7016    1225                   0.0950
             D_EW5_PTS     EW              0.6056                    0.6056    44711                  0.6550   1225                   0.6172    1225                   0.0115
D_INJ_OUT_PREV_MIN_SUM INJURY              0.6043                    0.6043     1756                  0.7137    381                   0.6065     402                   0.0022
              D_R5_EFG     R5              0.6021                    0.6021    44711                  0.6307   1225                   0.5903    1225                  -0.0118
             D_R10_PTS    R10              0.5986                    0.5986    44711                  0.6451   1225                   0.5921    1225                  -0.0065
           D_INJ_OUT_N INJURY              0.5948                    0.5948     1756                  0.6318    381                   0.5604     402                  -0.0344
           D_R5_FG_PCT     R5              0.5913                    0.5913    44711                  0.6325   1225                   0.5871    1225                  -0.0042
          D_R5_DEF_RTG     R5              0.5900                    0.5900    44711                  0.6095   1225                   0.6463    1225                   0.0562
```

... 30 randuri suplimentare in tables/feature_stability_by_split.csv

## 11. Drift train versus validation / test

Train versus test: top 20 dupa statistica KS.

```text
split               feature         family  train_n  split_n  train_missing_pct  split_missing_pct  missing_rate_delta_pp     KS   KS_p     SMD  STD_ratio    PSI
 test         D_R10_FG3_PCT            R10    44711     1225             0.0000             0.0000                 0.0000 0.1254 0.0000 -0.0155     0.5231 0.4200
 test          D_R5_FG3_PCT             R5    44711     1225             0.0000             0.0000                 0.0000 0.1153 0.0000 -0.0097     0.5482 0.3789
 test                 D_B2B REST / CONTEXT    44711     1225             0.0000             0.0000                 0.0000 0.1016 0.0000  0.2660     0.9298 0.0722
 test           D_REST_DAYS REST / CONTEXT    44711     1225             0.0000             0.0000                 0.0000 0.0975 0.0000 -0.1878     0.8664 0.0511
 test            D_INJ_QD_N         INJURY     1756      402            96.0726            67.1837               -28.8889 0.0937 0.0059  0.0188     1.3895 0.1276
 test         D_EW5_NET_RTG             EW    44711     1225             0.0000             0.0000                 0.0000 0.0749 0.0000  0.0279     1.2161 0.0646
 test            D_PREV_SRS           PREV    44161     1225             1.2301             0.0000                -1.2301 0.0720 0.0000  0.0014     1.2653 0.0825
 test  D_SCHED_GAMES_PREV3D          SCHED    44711     1225             0.0000             0.0000                 0.0000 0.0718 0.0000  0.1654     0.9260 0.0398
 test         D_EW5_DEF_RTG             EW    44711     1225             0.0000             0.0000                 0.0000 0.0688 0.0000 -0.0444     1.1825 0.0550
 test D_INJ_QD_PREV_MIN_SUM         INJURY     1756      402            96.0726            67.1837               -28.8889 0.0646 0.1237 -0.0680     1.1859 0.0770
 test         D_R10_DEF_RTG            R10    44711     1225             0.0000             0.0000                 0.0000 0.0612 0.0003 -0.0545     1.1713 0.0405
 test          D_R5_NET_RTG             R5    44711     1225             0.0000             0.0000                 0.0000 0.0606 0.0003  0.0406     1.1971 0.0541
 test         D_R10_NET_RTG            R10    44711     1225             0.0000             0.0000                 0.0000 0.0594 0.0004  0.0242     1.2107 0.0600
 test        D_EW15_DEF_RTG             EW    44711     1225             0.0000             0.0000                 0.0000 0.0583 0.0006 -0.0231     1.1796 0.0529
 test  D_SCHED_GAMES_PREV7D          SCHED    44711     1225             0.0000             0.0000                 0.0000 0.0562 0.0010  0.0710     0.9017 0.0283
 test             D_R10_REB            R10    44711     1225             0.0000             0.0000                 0.0000 0.0558 0.0012  0.0182     1.1153 0.0505
 test        D_EW15_NET_RTG             EW    44711     1225             0.0000             0.0000                 0.0000 0.0554 0.0013  0.0109     1.1962 0.0443
 test          D_R5_DEF_RTG             R5    44711     1225             0.0000             0.0000                 0.0000 0.0533 0.0022 -0.0497     1.1342 0.0360
 test      D_SEASON_NET_RTG         SEASON    44711     1225             0.0000             0.0000                 0.0000 0.0526 0.0027  0.0107     1.1732 0.0350
 test          D_SCHED_3IN4          SCHED    44711     1225             0.0000             0.0000                 0.0000 0.0525 0.0027  0.1579     0.9967 0.0172
```

Train versus val: top 20 dupa statistica KS.

```text
split                feature         family  train_n  split_n  train_missing_pct  split_missing_pct  missing_rate_delta_pp     KS   KS_p     SMD  STD_ratio    PSI
  val           D_R5_FG3_PCT             R5    44711     1225             0.0000              0.000                 0.0000 0.1116 0.0000 -0.0083     0.5613 0.3456
  val            D_REST_DAYS REST / CONTEXT    44711     1225             0.0000              0.000                 0.0000 0.1056 0.0000 -0.1785     0.8634 0.0555
  val          D_R10_FG3_PCT            R10    44711     1225             0.0000              0.000                 0.0000 0.1017 0.0000 -0.0074     0.5640 0.2932
  val                  D_B2B REST / CONTEXT    44711     1225             0.0000              0.000                 0.0000 0.1000 0.0000  0.2706     0.9406 0.0696
  val          D_R10_FT_RATE            R10    44711     1225             0.0000              0.000                 0.0000 0.0985 0.0000 -0.0325     0.6912 0.2076
  val           D_R5_FT_RATE             R5    44711     1225             0.0000              0.000                 0.0000 0.0870 0.0000 -0.0323     0.7383 0.1313
  val D_INJ_OUT_PREV_MIN_SUM         INJURY     1756      381            96.0726             68.898               -27.1746 0.0681 0.1039  0.0848     1.1820 0.0836
  val   D_SCHED_GAMES_PREV7D          SCHED    44711     1225             0.0000              0.000                 0.0000 0.0676 0.0000  0.1141     0.9212 0.0293
  val             D_INJ_QD_N         INJURY     1756      381            96.0726             68.898               -27.1746 0.0664 0.1198  0.1083     1.1126 0.0503
  val  D_INJ_QD_PREV_MIN_SUM         INJURY     1756      381            96.0726             68.898               -27.1746 0.0664 0.1204  0.0407     1.1030 0.0600
  val           D_R5_NET_RTG             R5    44711     1225             0.0000              0.000                 0.0000 0.0647 0.0001  0.0267     1.1951 0.0626
  val   D_SCHED_GAMES_PREV3D          SCHED    44711     1225             0.0000              0.000                 0.0000 0.0620 0.0002  0.1220     0.9113 0.0332
  val          D_EW5_NET_RTG             EW    44711     1225             0.0000              0.000                 0.0000 0.0617 0.0002  0.0174     1.2021 0.0621
  val             D_PREV_SRS           PREV    44161     1225             1.2301              0.000                -1.2301 0.0609 0.0003  0.0027     1.1755 0.0763
  val             D_R10_POSS            R10    44711     1225             0.0000              0.000                 0.0000 0.0605 0.0003 -0.0186     0.8153 0.0584
  val            D_PREV_PACE           PREV    44161     1225             1.2301              0.000                -1.2301 0.0601 0.0003 -0.0018     0.7598 0.0804
  val          D_R10_NET_RTG            R10    44711     1225             0.0000              0.000                 0.0000 0.0577 0.0007  0.0285     1.2021 0.0567
  val           D_SCHED_3IN4          SCHED    44711     1225             0.0000              0.000                 0.0000 0.0565 0.0009  0.1388     0.9689 0.0202
  val              D_R5_POSS             R5    44711     1225             0.0000              0.000                 0.0000 0.0548 0.0015 -0.0249     0.8368 0.0537
  val         D_EW15_NET_RTG             EW    44711     1225             0.0000              0.000                 0.0000 0.0530 0.0024  0.0068     1.1621 0.0412
```


```text
   comparison  median_KS  mean_KS  median_abs_SMD  median_STD_ratio  features_missing_rate_delta_gt_10pp
train_vs_test     0.0376   0.0452          0.0158            0.9846                                    4
 train_vs_val     0.0411   0.0467          0.0150            1.0499                                    4
```

Interpretare orientativa: KS masoara diferenta de distributie; SMD masoara schimbarea mediei in unitati de deviatie standard; PSI este un indicator suplimentar. P-value KS poate deveni foarte mic la volume mari, deci conteaza si marimea efectului.

## 12. Diagnostic ELO si probabilitate directa


```text
 SEASON      mean      std       min    median       max    n
1985-86 1500.5297  75.7285 1324.8884 1489.0596 1764.9019 1808
1986-87 1500.2674  99.8848 1207.8703 1492.5137 1730.3826 1886
1987-88 1499.8173 105.6533 1213.7255 1515.8664 1743.8049 1886
1988-89 1500.5826 111.1494 1209.6501 1526.2759 1732.2211 2038
1989-90 1500.3272 111.8962 1233.0126 1514.9490 1755.5140 2202
1990-91 1500.2023 120.2212 1252.4327 1509.0163 1734.2901 2214
1991-92 1499.7651 109.9912 1240.9435 1504.9948 1778.9433 2214
1992-93 1500.1194 116.2649 1118.1953 1508.5128 1737.6176 2214
1993-94 1500.2209 121.3774 1183.5615 1527.0980 1710.0658 2214
1994-95 1500.1760 117.9283 1235.1512 1522.4462 1725.3573 2214
1995-96 1500.0939 116.7070 1216.3357 1499.2722 1805.3820 2366
1996-97 1499.9207 127.4856 1198.0955 1508.3411 1811.7254 2378
1997-98 1500.1269 130.8056 1168.7427 1523.8062 1764.4969 2378
1998-99 1500.1925 110.5198 1223.3054 1520.0248 1720.9216 1450
1999-00 1500.2300 107.3378 1175.4185 1512.0162 1782.7017 2378
2000-01 1499.7749 110.1374 1217.3938 1525.0654 1734.5636 2378
2001-02 1500.1812 100.7763 1246.9182 1510.6745 1720.5669 2378
2002-03 1499.1449 100.6957 1223.0727 1503.8244 1726.8606 2372
2003-04 1498.7826  95.0783 1263.6461 1492.8773 1719.7051 2378
2004-05 1500.1682  98.9183 1206.8037 1492.2540 1771.7908 2460
2005-06 1500.4558  98.5368 1256.1364 1498.7519 1729.9863 2460
2006-07 1500.1416  89.5991 1316.0328 1487.6006 1767.0723 2460
2007-08 1500.2859 109.2927 1240.4332 1496.5935 1730.0740 2460
2008-09 1500.0581 117.0850 1246.5801 1489.9268 1758.0956 2460
2009-10 1500.1184 114.6118 1227.3225 1504.2039 1754.0169 2460
2010-11 1500.0804 112.3901 1262.3684 1509.1788 1719.9199 2460
2011-12 1500.2228 108.6286 1152.2422 1516.2459 1717.4203 1980
2012-13 1500.1404 108.4623 1213.6969 1502.1022 1755.5493 2458
2013-14 1500.2148 111.7738 1170.7477 1502.2691 1749.3207 2460
2014-15 1500.5032 113.9253 1230.5680 1498.3664 1783.0188 2460
```

... 11 randuri suplimentare in tables/elo_distribution_by_season.csv
Probabilitate Elo directa: p = 1 / (1 + 10^(-(D_ELO + 100) / 400)). ELO_HFA este constanta configurata in builder, nu este recalibrata aici.

```text
split  games  accuracy_at_0_5    AUC  logloss  brier  mean_predicted_home_win  actual_home_win_rate
train  44711           0.6752 0.7213   0.5973 0.2057                   0.6204                0.6017
  val   1225           0.6539 0.7219   0.6232 0.2168                   0.6205                0.5445
 test   1225           0.6767 0.7384   0.6066 0.2087                   0.6197                0.5543
```


```text
SPLIT probability_bin  games  mean_probability  actual_rate
 test   (-0.001, 0.1]      1            0.0963       0.0000
 test      (0.1, 0.2]     21            0.1678       0.0000
 test      (0.2, 0.3]     72            0.2580       0.1667
 test      (0.3, 0.4]     99            0.3531       0.3535
 test      (0.4, 0.5]    155            0.4504       0.3355
 test      (0.5, 0.6]    183            0.5524       0.4645
 test      (0.6, 0.7]    208            0.6540       0.6442
 test      (0.7, 0.8]    226            0.7501       0.6460
 test      (0.8, 0.9]    196            0.8492       0.8112
 test      (0.9, 1.0]     64            0.9240       0.8750
train   (-0.001, 0.1]     19            0.0896       0.0526
train      (0.1, 0.2]    542            0.1673       0.1900
train      (0.2, 0.3]   2030            0.2572       0.2379
train      (0.3, 0.4]   3764            0.3533       0.3374
train      (0.4, 0.5]   5372            0.4529       0.4401
train      (0.5, 0.6]   7226            0.5518       0.5221
train      (0.6, 0.7]   8719            0.6508       0.6244
train      (0.7, 0.8]   8653            0.7494       0.7323
train      (0.8, 0.9]   6806            0.8460       0.8350
train      (0.9, 1.0]   1580            0.9225       0.9152
  val   (-0.001, 0.1]      2            0.0847       0.0000
  val      (0.1, 0.2]     21            0.1594       0.0476
  val      (0.2, 0.3]     58            0.2512       0.1724
  val      (0.3, 0.4]    120            0.3514       0.3250
  val      (0.4, 0.5]    127            0.4495       0.3701
  val      (0.5, 0.6]    183            0.5463       0.4645
  val      (0.6, 0.7]    231            0.6534       0.5541
  val      (0.7, 0.8]    219            0.7493       0.6575
  val      (0.8, 0.9]    206            0.8452       0.7913
  val      (0.9, 1.0]     58            0.9263       0.8621
```


## 13. Context de program: odihna, back-to-back si aglomerarea calendarului


```text
 H_B2B  A_B2B  games  home_win_rate  mean_margin
     0      0  29015         0.5891       2.8108
     0      1  10552         0.6445       4.7582
     1      0   3789         0.5432       1.2824
     1      1   3805         0.6037       3.5900
```


```text
 D_REST_DAYS  games  home_win_rate  mean_margin
        -5.0    100         0.5200       1.0900
        -4.0     60         0.6000       2.7667
        -3.0    321         0.5701       1.9969
        -2.0   1359         0.5688       1.9529
        -1.0   6545         0.5751       2.2911
         0.0  23071         0.5901       2.9447
         1.0  11140         0.6241       3.9733
         2.0   3118         0.6366       4.4471
         3.0    974         0.6191       4.2495
         4.0    209         0.6316       3.2584
         5.0    264         0.5871       3.1515
```


```text
             feature  bucket  games  home_win_rate  mean_margin
D_SCHED_GAMES_PREV3D      -2    746         0.6193       4.3190
D_SCHED_GAMES_PREV3D      -1  11716         0.6203       3.9622
D_SCHED_GAMES_PREV3D       0  26895         0.5929       3.0097
D_SCHED_GAMES_PREV3D       1   7549         0.5874       2.5569
D_SCHED_GAMES_PREV3D       2    255         0.5529       1.5333
D_SCHED_GAMES_PREV7D      -4      5         0.6000       0.2000
D_SCHED_GAMES_PREV7D      -3     90         0.6778       5.2333
D_SCHED_GAMES_PREV7D      -2   1847         0.6378       4.6665
D_SCHED_GAMES_PREV7D      -1  11914         0.6092       3.5660
D_SCHED_GAMES_PREV7D       0  21838         0.5982       3.1322
D_SCHED_GAMES_PREV7D       1  10189         0.5874       2.8058
D_SCHED_GAMES_PREV7D       2   1233         0.5515       1.4266
D_SCHED_GAMES_PREV7D       3     44         0.4773      -0.9773
D_SCHED_GAMES_PREV7D       4      1         1.0000       3.0000
        D_SCHED_3IN4      -1  10579         0.6250       4.1452
        D_SCHED_3IN4       0  29937         0.5932       3.0088
        D_SCHED_3IN4       1   6645         0.5836       2.4617
  D_SCHED_ROAD_GAMES     -10      1         1.0000      13.0000
  D_SCHED_ROAD_GAMES      -9      1         1.0000      11.0000
  D_SCHED_ROAD_GAMES      -8     21         0.6190       3.0476
  D_SCHED_ROAD_GAMES      -7     69         0.5652       2.0000
  D_SCHED_ROAD_GAMES      -6    221         0.6063       4.0860
  D_SCHED_ROAD_GAMES      -5    656         0.5701       2.6753
  D_SCHED_ROAD_GAMES      -4   1607         0.5756       2.8058
  D_SCHED_ROAD_GAMES      -3   3368         0.5992       3.3898
  D_SCHED_ROAD_GAMES      -2   6162         0.5878       3.1512
  D_SCHED_ROAD_GAMES      -1  11718         0.5996       3.0279
  D_SCHED_ROAD_GAMES       0  23337         0.6041       3.2812
```

Efectele de odihna si program sunt descriptive si pot fi confundate cu forta echipelor, deplasarile si era NBA. Modelul trebuie sa le evalueze out-of-time.

## 14. Diagnostic de selectie si coliniaritate (doar TRAIN)


```text
               feature         family  coverage_train_pct  unique_observed  dominant_value_share_observed near_constant_reason  abs_corr_margin_train  kept_after_corr  vif_removed  vif_at_removal  vif_final  kept_reduced                                              selection_reason
                 D_ELO            ELO            100.0000            44711                         0.0000                                      0.4223             True        False             NaN    13.1740          True                                                       pastrat
      D_SEASON_NET_RTG         SEASON            100.0000            44236                         0.0106                                      0.4087             True        False             NaN     9.4641          True                                                       pastrat
         D_R10_NET_RTG            R10            100.0000            44711                         0.0000                                      0.3611             True        False             NaN     8.9126          True                                                       pastrat
      D_SEASON_WIN_PCT         SEASON            100.0000            22847                         0.0387                                      0.3544             True        False             NaN     4.2978          True                                                       pastrat
            D_PREV_SRS           PREV             98.7699             5694                         0.0010                                      0.3183             True        False             NaN     5.3705          True                                                       pastrat
          D_R5_NET_RTG             R5            100.0000            44711                         0.0000                                      0.3045             True        False             NaN     1.4199          True                                                       pastrat
            D_EW15_EFG             EW            100.0000            44711                         0.0000                                      0.2973             True        False             NaN     6.1166          True                                                       pastrat
           D_PREV_ORTG           PREV             98.7699              553                         0.0087                                      0.2555             True        False             NaN     3.8424          True                                                       pastrat
          D_R5_OFF_RTG             R5            100.0000            44711                         0.0000                                      0.2356             True        False             NaN     2.0545          True                                                       pastrat
            D_EW15_PTS             EW            100.0000            44711                         0.0000                                      0.2325             True        False             NaN     5.7942          True                                                       pastrat
          D_R10_FG_PCT            R10            100.0000             5620                         0.0011                                      0.2120             True        False             NaN     4.3541          True                                                       pastrat
          D_R5_DEF_RTG             R5            100.0000            44711                         0.0000                                      0.1749             True        False             NaN     1.4888          True                                                       pastrat
             D_R10_AST            R10            100.0000              631                         0.0122                                      0.1563             True        False             NaN     5.5227          True                                                       pastrat
       D_EW15_TOV_RATE             EW            100.0000            44711                         0.0000                                      0.1429             True        False             NaN     4.3389          True                                                       pastrat
              D_R5_AST             R5            100.0000              461                         0.0208                                      0.1327             True        False             NaN     5.1814          True                                                       pastrat
             D_R10_TOV            R10            100.0000              575                         0.0175                                      0.1299             True        False             NaN     4.0553          True                                                       pastrat
         D_R10_FG3_PCT            R10            100.0000             9661                         0.0007                                      0.1013             True        False             NaN     2.7634          True                                                       pastrat
             D_R10_REB            R10            100.0000              582                         0.0111                                      0.0966             True        False             NaN     4.2693          True                                                       pastrat
              D_R5_REB             R5            100.0000              367                         0.0168                                      0.0776             True        False             NaN     3.4160          True                                                       pastrat
          D_R5_FG3_PCT             R5            100.0000            10723                         0.0006                                      0.0761             True        False             NaN     2.7557          True                                                       pastrat
         D_R10_FT_RATE            R10            100.0000            44711                         0.0000                                      0.0745             True        False             NaN     3.3408          True                                                       pastrat
          D_R10_FT_PCT            R10            100.0000             8598                         0.0008                                      0.0704             True        False             NaN     3.0218          True                                                       pastrat
                 D_B2B REST / CONTEXT            100.0000                3                         0.6929                                      0.0685             True        False             NaN     2.0506          True                                                       pastrat
          D_R5_FT_RATE             R5            100.0000            44711                         0.0000                                      0.0612             True        False             NaN     3.2117          True                                                       pastrat
           D_R5_FT_PCT             R5            100.0000             7120                         0.0008                                      0.0564             True        False             NaN     2.9605          True                                                       pastrat
D_INJ_OUT_PREV_MIN_SUM         INJURY              3.9274             1588                         0.0023                                      0.0468             True        False             NaN     2.7989          True                                                       pastrat
           D_REST_DAYS REST / CONTEXT            100.0000               13                         0.4857                                      0.0422             True        False             NaN     2.2405          True                                                       pastrat
          D_SCHED_3IN4          SCHED            100.0000                3                         0.6337                                      0.0376             True        False             NaN     1.4148          True                                                       pastrat
           D_INJ_OUT_N         INJURY              3.9274               19                         0.1822                                      0.0370             True        False             NaN     2.9048          True                                                       pastrat
  D_SCHED_GAMES_PREV7D          SCHED            100.0000                9                         0.4601                                      0.0336             True        False             NaN     1.4983          True                                                       pastrat
           D_PREV_PACE           PREV             98.7699              473                         0.0132                                      0.0288             True        False             NaN     1.8347          True                                                       pastrat
 D_INJ_QD_PREV_MIN_SUM         INJURY              3.9274              994                         0.2249                                      0.0076             True        False             NaN     6.1634          True                                                       pastrat
    D_SCHED_ROAD_GAMES          SCHED            100.0000               11                         0.4972                                      0.0058             True        False             NaN     1.0486          True                                                       pastrat
            D_INJ_QD_N         INJURY              3.9274               13                         0.3354                                      0.0035             True        False             NaN     6.3316          True                                                       pastrat
        D_GAMES_PLAYED REST / CONTEXT            100.0000               15                         0.3217                                      0.0018             True        False             NaN     1.0829          True                                                       pastrat
        D_EW15_NET_RTG             EW            100.0000            44711                         0.0000                                      0.4214            False        False             NaN        NaN         False                      corelatie |r|=0.969 cu D_ELO (prag 0.95)
         D_EW5_NET_RTG             EW            100.0000            44711                         0.0000                                      0.3853            False        False             NaN        NaN         False              corelatie |r|=0.956 cu D_R10_NET_RTG (prag 0.95)
        D_EW15_OFF_RTG             EW            100.0000            44711                         0.0000                                      0.3446             True         True         19.2699        NaN         False VIF=19.27 (>10); semnal univariat mai slab in grupul coliniar
         D_EW5_OFF_RTG             EW            100.0000            44711                         0.0000                                      0.3051             True         True         38.2619        NaN         False VIF=38.26 (>10); semnal univariat mai slab in grupul coliniar
        D_EW15_DEF_RTG             EW            100.0000            44711                         0.0000                                      0.2909             True         True         12.5228        NaN         False VIF=12.52 (>10); semnal univariat mai slab in grupul coliniar
         D_R10_OFF_RTG            R10            100.0000            44711                         0.0000                                      0.2825            False        False             NaN        NaN         False              corelatie |r|=0.950 cu D_EW5_OFF_RTG (prag 0.95)
             D_EW5_EFG             EW            100.0000            44711                         0.0000                                      0.2564             True         True         35.5591        NaN         False VIF=35.56 (>10); semnal univariat mai slab in grupul coliniar
         D_EW5_DEF_RTG             EW            100.0000            44711                         0.0000                                      0.2436             True         True         38.4077        NaN         False VIF=38.41 (>10); semnal univariat mai slab in grupul coliniar
           D_PREV_DRTG           PREV             98.7699              489                         0.0098                                      0.2376             True         True         62.3561        NaN         False VIF=62.36 (>10); semnal univariat mai slab in grupul coliniar
             D_R10_EFG            R10            100.0000            44711                         0.0000                                      0.2351             True         True         29.5541        NaN         False VIF=29.55 (>10); semnal univariat mai slab in grupul coliniar
```

... 15 randuri suplimentare in tables/feature_selection_diagnostics.csv
Candidate features: 60 | dupa near-constant: 60 | dupa filtru de corelatie: 54 | set liniar redus dupa VIF: 35.
Aceasta este o propunere de selectie pentru comparatii. Setul full trebuie pastrat pentru modele tree/boosting; VIF este relevant in special pentru interpretarea regresiilor liniare.

## 15. Baseline-uri predictive si calibrare


```text
split                                 model  games  accuracy    AUC    AUC_IC95  logloss  brier  mean_predicted_probability  actual_home_win_rate  calibration_gap_pp
 test logit_elo_season_prev_recent_weighted   1225    0.6955 0.7436 0.713–0.770   0.5948 0.2038                      0.5796                0.5543              2.5312
 test                    logit_core_context   1225    0.6971 0.7438 0.714–0.771   0.5963 0.2044                      0.5932                0.5543              3.8892
 test                 logit_elo_season_prev   1225    0.6890 0.7437 0.714–0.770   0.5985 0.2051                      0.6005                0.5543              4.6187
 test                            elo_direct   1225    0.6767 0.7384 0.707–0.763   0.6066 0.2087                      0.6197                0.5543              6.5453
 test                     logit_recent_prev   1225    0.6588 0.7177 0.689–0.744   0.6180 0.2137                      0.5994                0.5543              4.5152
 test      baseline_always_home_train_prior   1225    0.5543 0.5000 0.500–0.500   0.6919 0.2493                      0.6017                0.5543              4.7445
train                    logit_core_context  44711    0.6787 0.7261               0.5930 0.2039                      0.6017                0.6017             -0.0018
train                 logit_elo_season_prev  44711    0.6773 0.7229               0.5954 0.2049                      0.6018                0.6017              0.0028
train logit_elo_season_prev_recent_weighted  44711    0.6777 0.7229               0.5967 0.2054                      0.5802                0.6017             -2.1513
train                            elo_direct  44711    0.6752 0.7213               0.5973 0.2057                      0.6204                0.6017              1.8688
train                     logit_recent_prev  44711    0.6668 0.7070               0.6068 0.2098                      0.6017                0.6017             -0.0022
train      baseline_always_home_train_prior  44711    0.6017 0.5000               0.6723 0.2397                      0.6017                0.6017             -0.0000
  val                    logit_core_context   1225    0.6653 0.7316               0.6067 0.2098                      0.5934                0.5445              4.8953
  val logit_elo_season_prev_recent_weighted   1225    0.6571 0.7246               0.6092 0.2111                      0.5804                0.5445              3.5951
  val                 logit_elo_season_prev   1225    0.6547 0.7249               0.6144 0.2131                      0.6015                0.5445              5.7016
  val                            elo_direct   1225    0.6539 0.7219               0.6232 0.2168                      0.6205                0.5445              7.6056
  val                     logit_recent_prev   1225    0.6539 0.7139               0.6239 0.2166                      0.6012                0.5445              5.6697
  val      baseline_always_home_train_prior   1225    0.5445 0.5000               0.6959 0.2513                      0.6017                0.5445              5.7241
```

Nu selecta modelul final dupa test. Compara modelele pe validation si foloseste test numai pentru evaluarea finala, dupa ce ai fixat configuratia.

## 16. Walk-forward validation in interiorul TRAIN


```text
            split                 model  games  accuracy    AUC AUC_IC95  logloss  brier  mean_predicted_probability  actual_home_win_rate  calibration_gap_pp  fit_games  fit_seasons
walk_forward_2016 logit_ELO_SEASON_PREV   1230    0.6480 0.6876            0.6296 0.2194                      0.6126                0.5837              2.8820      35192           31
walk_forward_2017 logit_ELO_SEASON_PREV   1230    0.6553 0.6984            0.6202 0.2153                      0.6164                0.5789              3.7586      36422           32
walk_forward_2018 logit_ELO_SEASON_PREV   1230    0.6593 0.7031            0.6141 0.2127                      0.6092                0.5927              1.6528      37652           33
walk_forward_2019 logit_ELO_SEASON_PREV   1059    0.6506 0.7013            0.6307 0.2201                      0.6057                0.5515              5.4193      38882           34
walk_forward_2020 logit_ELO_SEASON_PREV   1080    0.6074 0.6739            0.6575 0.2324                      0.6121                0.5435              6.8569      39941           35
walk_forward_2021 logit_ELO_SEASON_PREV   1230    0.6390 0.6935            0.6455 0.2256                      0.6107                0.5439              6.6787      41021           36
walk_forward_2022 logit_ELO_SEASON_PREV   1230    0.6317 0.6536            0.6483 0.2277                      0.6096                0.5805              2.9091      42251           37
walk_forward_2023 logit_ELO_SEASON_PREV   1230    0.6512 0.7157            0.6189 0.2157                      0.6015                0.5431              5.8441      43481           38
```


```text
  metric  mean_across_folds
accuracy             0.6428
     AUC             0.6909
 logloss             0.6331
   brier             0.2211
```

Walk-forward foloseste numai sezoane din TRAIN: fiecare sezon este prezis de un model fitat pe sezoanele anterioare. Validation si test nu participa la acest exercitiu.

## 17. Ablatie pe familii de features – walk-forward numai in TRAIN


```text
 season         family_set  features  fit_games  eval_games  logloss    AUC  brier
2016-17                OLD        38      35192        1230   0.6241 0.6935 0.2174
2016-17            OLD+ELO        39      35192        1230   0.6226 0.6938 0.2168
2016-17     OLD+SEASON_NET        39      35192        1230   0.6253 0.6932 0.2176
2016-17             OLD+EW        50      35192        1230   0.6213 0.6971 0.2161
2016-17          OLD+SCHED        42      35192        1230   0.6233 0.6946 0.2171
2016-17 OLD+ALL_NON_INJURY        56      35192        1230   0.6222 0.6966 0.2164
2016-17           ELO_ONLY         1      35192        1230   0.6261 0.6881 0.2183
2017-18                OLD        38      36422        1230   0.6243 0.6892 0.2176
2017-18            OLD+ELO        39      36422        1230   0.6158 0.7009 0.2138
2017-18     OLD+SEASON_NET        39      36422        1230   0.6234 0.6896 0.2171
2017-18             OLD+EW        50      36422        1230   0.6206 0.6942 0.2158
2017-18          OLD+SCHED        42      36422        1230   0.6236 0.6908 0.2172
2017-18 OLD+ALL_NON_INJURY        56      36422        1230   0.6177 0.6980 0.2146
2017-18           ELO_ONLY         1      36422        1230   0.6161 0.7019 0.2137
2018-19                OLD        38      37652        1230   0.6145 0.7001 0.2131
2018-19            OLD+ELO        39      37652        1230   0.6113 0.7061 0.2117
2018-19     OLD+SEASON_NET        39      37652        1230   0.6109 0.7055 0.2116
2018-19             OLD+EW        50      37652        1230   0.6106 0.7060 0.2113
2018-19          OLD+SCHED        42      37652        1230   0.6152 0.6993 0.2134
2018-19 OLD+ALL_NON_INJURY        56      37652        1230   0.6103 0.7068 0.2113
2018-19           ELO_ONLY         1      37652        1230   0.6144 0.7018 0.2130
2019-20                OLD        38      38882        1059   0.6310 0.6949 0.2206
2019-20            OLD+ELO        39      38882        1059   0.6286 0.6976 0.2194
2019-20     OLD+SEASON_NET        39      38882        1059   0.6264 0.7004 0.2186
2019-20             OLD+EW        50      38882        1059   0.6313 0.6942 0.2207
2019-20          OLD+SCHED        42      38882        1059   0.6310 0.6953 0.2206
2019-20 OLD+ALL_NON_INJURY        56      38882        1059   0.6263 0.7020 0.2184
2019-20           ELO_ONLY         1      38882        1059   0.6301 0.6956 0.2201
2020-21                OLD        38      39941        1080   0.6644 0.6532 0.2352
2020-21            OLD+ELO        39      39941        1080   0.6499 0.6766 0.2290
2020-21     OLD+SEASON_NET        39      39941        1080   0.6615 0.6615 0.2338
2020-21             OLD+EW        50      39941        1080   0.6523 0.6747 0.2298
2020-21          OLD+SCHED        42      39941        1080   0.6635 0.6550 0.2347
2020-21 OLD+ALL_NON_INJURY        56      39941        1080   0.6516 0.6754 0.2296
2020-21           ELO_ONLY         1      39941        1080   0.6500 0.6771 0.2292
2021-22                OLD        38      41021        1230   0.6456 0.6819 0.2259
2021-22            OLD+ELO        39      41021        1230   0.6356 0.6972 0.2216
2021-22     OLD+SEASON_NET        39      41021        1230   0.6420 0.6873 0.2245
2021-22             OLD+EW        50      41021        1230   0.6382 0.6954 0.2223
2021-22          OLD+SCHED        42      41021        1230   0.6445 0.6837 0.2254
```

... 16 randuri suplimentare in tables/family_ablation_by_season.csv

```text
        family_set  folds  mean_logloss  std_logloss  mean_auc  mean_brier  features
OLD+ALL_NON_INJURY      8        0.6272       0.0153    0.6945      0.2187      56.0
           OLD+ELO      8        0.6274       0.0149    0.6939      0.2188      39.0
            OLD+EW      8        0.6291       0.0155    0.6924      0.2194      50.0
          ELO_ONLY      8        0.6296       0.0143    0.6907      0.2198       1.0
    OLD+SEASON_NET      8        0.6307       0.0171    0.6895      0.2202      39.0
         OLD+SCHED      8        0.6338       0.0171    0.6852      0.2216      42.0
               OLD      8        0.6341       0.0173    0.6846      0.2217      38.0
```

Ablatia este comparata numai in fold-uri temporale din TRAIN. Diferentele mici intre seturi trebuie tratate ca zgomot; nu alege familia castigatoare dupa test.

## 18. Grila de ponderare recenta (half-life) – numai TRAIN


```text
 season half_life_seasons  fit_games  eval_games  logloss    AUC  brier
2016-17               2.0      35192        1230   0.6275 0.6876 0.2187
2016-17               4.0      35192        1230   0.6274 0.6874 0.2187
2016-17               8.0      35192        1230   0.6279 0.6874 0.2188
2016-17              16.0      35192        1230   0.6285 0.6875 0.2190
2016-17          infinite      35192        1230   0.6296 0.6876 0.2194
2017-18               2.0      36422        1230   0.6167 0.6986 0.2141
2017-18               4.0      36422        1230   0.6171 0.6988 0.2142
2017-18               8.0      36422        1230   0.6178 0.6987 0.2145
2017-18              16.0      36422        1230   0.6187 0.6986 0.2148
2017-18          infinite      36422        1230   0.6202 0.6984 0.2153
2018-19               2.0      37652        1230   0.6132 0.7028 0.2125
2018-19               4.0      37652        1230   0.6131 0.7027 0.2124
2018-19               8.0      37652        1230   0.6131 0.7027 0.2124
2018-19              16.0      37652        1230   0.6134 0.7029 0.2125
2018-19          infinite      37652        1230   0.6141 0.7031 0.2127
2019-20               2.0      38882        1059   0.6257 0.7001 0.2182
2019-20               4.0      38882        1059   0.6262 0.7007 0.2184
2019-20               8.0      38882        1059   0.6273 0.7010 0.2188
2019-20              16.0      38882        1059   0.6286 0.7011 0.2193
2019-20          infinite      38882        1059   0.6307 0.7013 0.2201
2020-21               2.0      39941        1080   0.6495 0.6720 0.2289
2020-21               4.0      39941        1080   0.6503 0.6734 0.2293
2020-21               8.0      39941        1080   0.6520 0.6740 0.2300
2020-21              16.0      39941        1080   0.6541 0.6740 0.2309
2020-21          infinite      39941        1080   0.6575 0.6739 0.2324
2021-22               2.0      41021        1230   0.6347 0.6944 0.2215
2021-22               4.0      41021        1230   0.6367 0.6940 0.2223
2021-22               8.0      41021        1230   0.6393 0.6938 0.2233
2021-22              16.0      41021        1230   0.6418 0.6936 0.2242
2021-22          infinite      41021        1230   0.6455 0.6935 0.2256
2022-23               2.0      42251        1230   0.6463 0.6520 0.2273
2022-23               4.0      42251        1230   0.6456 0.6527 0.2268
2022-23               8.0      42251        1230   0.6459 0.6531 0.2269
2022-23              16.0      42251        1230   0.6466 0.6533 0.2271
2022-23          infinite      42251        1230   0.6483 0.6536 0.2277
2023-24               2.0      43481        1230   0.6122 0.7155 0.2126
2023-24               4.0      43481        1230   0.6126 0.7155 0.2129
2023-24               8.0      43481        1230   0.6141 0.7156 0.2136
2023-24              16.0      43481        1230   0.6159 0.7157 0.2144
2023-24          infinite      43481        1230   0.6189 0.7157 0.2157
```


```text
half_life_seasons  folds  mean_logloss  std_logloss  mean_auc  mean_brier
              2.0      8        0.6282       0.0144    0.6904      0.2192
              4.0      8        0.6286       0.0145    0.6906      0.2194
              8.0      8        0.6297       0.0147    0.6908      0.2198
             16.0      8        0.6309       0.0151    0.6908      0.2203
         infinite      8        0.6331       0.0157    0.6909      0.2211
```

Cel mai mic log-loss mediu walk-forward: half-life=2.0 sezoane. Acesta este un indiciu pentru experimentul de modelare, nu o selectie finala; confirma pe validation.

## 19. Contributia accidentarilor pe cohorta comparabila


```text
split            model  train_both_reports_games  evaluation_both_reports_games  features    AUC  logloss  brier  accuracy
  val   base_no_injury                      1756                            381         4 0.7377   0.5984 0.2064    0.6693
  val base_plus_injury                      1756                            381         8 0.7609   0.5795 0.1980    0.7034
 test   base_no_injury                      1756                            402         4 0.7292   0.6084 0.2090    0.7065
 test base_plus_injury                      1756                            402         8 0.7275   0.6042 0.2082    0.6766
```

Comparatia este corecta ca esantion: ambele modele sunt antrenate si evaluate numai pe meciurile in care ambele echipe au trimis raport. Volumul poate fi mic; rezultatul este exploratoriu, nu concluzie cauzala.
Am preluat si raportul builder-ului: results\data_quality\quality_by_season.csv (41 randuri).
Am preluat si raportul builder-ului: results\data_quality\excluded_games.csv (11 randuri).
Am preluat si raportul builder-ului: results\data_quality\input_missingness_by_season.csv (41 randuri).

## Diagnostic suplimentar: meciuri eliminate de Build_dataset.py


```text
 SEASON                          REASON  excluded_games
2012-13 missing_required_boxscore_stats               1
2024-25     invalid_home_away_structure               5
2025-26     invalid_home_away_structure               5
```

Total meciuri din excluded_games.csv: 11. Verifica in special sezoanele validation si test; pierderile din aceste sezoane afecteaza direct evaluarea.
Auditul de missingness pentru fisierele raw a fost copiat in tables/builder_input_missingness_by_season.csv.

## 20. Concluzii automate si verificari inainte de modelare


```text
priority                topic                                                                                                               finding                                                                                                                                         action
     LOW          Integritate                                                                                    Verificarile principale au trecut.                                                                                           Pastreaza aceasta versiune ca snapshot de referinta.
  MEDIUM          Accidentari                    Ambele echipe au trimis raportul in 5.4% din toate meciurile (include era istorica fara rapoarte).           Raporteaza separat acoperirea dupa primul raport D-1 si pastreaza NaN cand echipa nu a trimis raportul; nu transforma lipsa in zero.
  MEDIUM Model cu accidentari Features injury sunt observate numai cand raportarea este suficienta; acoperirea poate fi selectionata, nu aleatoare.       Compara modelul fara injury pe tot testul cu modelul injury doar pe cohorta cu ambele rapoarte. Pastreaza indicatorii de submit separat.
     LOW             PREV_SRS                                                                                    D_PREV_SRS are 1.17% valori lipsa. Inspecteaza missing_prev pe echipa/sezon; verifica aliasurile si echipele de expansiune. Imputarea si indicatorul de lipsa se fitaza pe train.
    INFO        Baseline test           Cel mai mic log-loss dintre baseline-urile diagnostice este logit_elo_season_prev_recent_weighted (0.5948).                            Nu selecta modelul final dupa test; foloseste validation/walk-forward pentru selectie si test doar o data la final.
```


## 21. Fisiere generate

Raport Markdown: C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\results\eda\eda_report.md
Grafice: C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\results\eda\figures
Tabele CSV: C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\results\eda\tables
Inventar features: C:\Users\Gaby\Desktop\Prezicere_meciuri_NBA\results\eda\feature_lists.json
CSV-ul original nu a fost modificat si nu s-a generat automat un dataset imputat. Imputarea/scalarea din baseline-uri este fitata numai pe TRAIN.
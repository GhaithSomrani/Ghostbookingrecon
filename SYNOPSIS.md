# FICHE DE CADRAGE DU PROJET MLOPS - 2026/2027

## 1. Informations Équipe

- **Titre du Projet :** Plateforme MLOps de prédiction d'annulation des réservations hôtelières
- **Membres (binôme) :**
  1. [Nom Prénom] — Data / ML Lead (DVC, features, MLflow, moteur de dérive KS / χ² / PSI)
  2. [Nom Prénom] — Serving / Ops Lead (FastAPI, Docker, GitHub Actions + CML, Prefect, simulateur)
- **Dépôt GitHub :** https://github.com/[organisation]/hotel-cancel-mlops

## 2. Problématique Métier & Cas d'Usage

- **Contexte :** dans le jeu de données, 37 % des réservations sont annulées. Chaque annulation tardive
  laisse une chambre vide qui aurait pu être revendue. L'hôtel doit décider, au moment de la
  réservation, quelles réservations sécuriser.
- **Décision déclenchée par la prédiction :**
  - risque élevé (p ≥ 0,5) : demander un acompte ou confirmer par téléphone, autoriser un surbooking contrôlé
  - risque moyen (0,3 ≤ p < 0,5) : relance automatique 7 jours avant l'arrivée
  - risque faible : confirmation standard
- **Objectif métier quantifié (KPI) :** détecter au moins 75 % des annulations avec moins de 10 % de
  fausses alertes parmi les réservations honorées, et garder ce niveau dans le temps grâce au
  monitoring (réentraînement dès que la dérive dépasse le seuil).

## 3. Formulation Machine Learning & Choix du Dataset

- **Type de tâche :** classification binaire
- **Variable cible :** `is_canceled` (1 = réservation annulée, 0 = séjour honoré)
- **Source du Dataset & Licence :** *Hotel Booking Demand* (Antonio, Almeida & Nunes, *Data in Brief*,
  2019), Kaggle / TidyTuesday —
  https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand — licence CC BY 4.0.
  Le pipeline télécharge le fichier public et vérifie son empreinte SHA-256.
- **Dimensions :** 119 390 réservations, 32 colonnes (deux hôtels portugais, juillet 2015 – août 2017).
  Après nettoyage : 119 208 lignes.
  - 12 variables numériques utilisées (`lead_time`, `adr`, `stays_in_week_nights`, `adults`,
    `previous_cancellations`, `days_in_waiting_list`, …) + 4 construites (`total_nights`,
    `total_guests`, `has_agent`, `has_company`)
  - 9 variables catégorielles (`hotel`, `market_segment`, `deposit_type`, `customer_type`, `country`,
    `meal`, `distribution_channel`, `reserved_room_type`, `arrival_date_month`)
- **Fuite de cible évitée :** `reservation_status`, `reservation_status_date`, `assigned_room_type`,
  `booking_changes` et `required_car_parking_spaces` ne sont connues qu'après l'annulation ou
  l'arrivée : elles sont retirées.
- **Découpage temporel :** arrivées 2015–2016 = période de référence (train 80 % / test 20 %
  stratifié) ; arrivées 2017 = trafic de production rejoué mois par mois.
- **Métriques ML cibles :** F1 ≥ 0,80 et ROC-AUC ≥ 0,90 sur le test, latence d'inférence p95 < 150 ms.
- **Résultats obtenus (XGBoost, champion) :** F1 = 0,837, ROC-AUC = 0,952, rappel = 0,80, taux de
  faux positifs = 6,2 %, latence p95 ≈ 13 ms. Hors période (2017) le F1 chute à 0,667 (0,52 en
  juillet), ce qui justifie le monitoring.

## 4. Architecture MLOps Prévisionnelle

- DVC (5 étapes `ingest → prepare → train → evaluate → drift_baseline`, remote local ou DagsHub)
  | MLflow Tracking Server & Model Registry (alias `champion` / `challenger` / `previous`)
- Microservice FastAPI avec validation Pydantic (`/predict`, `/predict/batch`, `/health`, `/reload`,
  `/metrics`) | Image Docker multi-stage, utilisateur non-root, `HEALTHCHECK`
- GitHub Actions CI (flake8 / black + Pytest, couverture ≥ 75 %) | Rapport automatique CML sur PR
  (tableau de métriques vs `main`, courbes ROC, matrice de confusion, F1 par mois)
- Orchestration Prefect 3.x (flows `train-pipeline` et `drift-monitoring`, tâches avec retries,
  Work Pool `hotel-pool` de type process, CRON `0 2 * * *` fuseau Africa/Tunis) | Déploiement
  **Shadow** : le challenger score le même trafic que le champion, seules ses divergences sont mesurées
- Observabilité : tests statistiques (KS, χ², PSI) + Prometheus OpenMetrics + règles d'alerte + Grafana

## 5. Scénario de Data Drift Simulé

- **Dérive naturelle :** chaque mois de 2017 est comparé aux mêmes mois de 2015–2016 (référence
  saisonnière). Variables qui dérivent : `adr` (prix en hausse), `market_segment` (montée des agences
  en ligne), `country`, `previous_cancellations`, `lead_time`.
- **Dérive injectée (simulateur) :** scénario `crisis` = prix +30 %, réservations beaucoup plus
  anticipées, bascule vers les agences en ligne, part accrue de tarifs non remboursables. Autres
  scénarios : `price_inflation`, `longer_lead`, `online_shift`, `strict_deposits`.
- **Seuil d'alerte critique :** une variable est en dérive si le test est significatif (p < 0,05)
  **et** PSI ≥ 0,1 (PSI ≥ 0,2 = critique). Le lot est en dérive si **≥ 30 %** des 16 variables
  surveillées dérivent.
- **Validation du seuil :** l'alerte se déclenche sur janvier, février, juillet et août 2017 — les
  4 mois où le F1 du modèle est le plus bas (0,52 à 0,68) — et reste muette sur mars à juin
  (F1 0,69 à 0,74).
- **Action corrective automatique :** le flow Prefect `drift-monitoring` lance le déploiement
  `train-pipeline/hotel-retrain`, qui réentraîne sur la référence + les lots de production étiquetés,
  compare challenger et champion sur un holdout récent, promeut le meilleur dans le Registry
  (alias `champion`) et recharge l'API sans interruption (`POST /reload`).
  Mesuré sur le lot « mai 2017 + crise » : F1 holdout 0,799 pour le nouveau modèle contre 0,672 pour
  l'ancien champion → promotion automatique.

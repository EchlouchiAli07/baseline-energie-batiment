# Modèle de référence de la consommation énergétique d'un bâtiment

Exercice technique Machine Learning, Luseo Group · Ali Echlouchi

![Tests](https://github.com/EchlouchiAli07/baseline-energie-batiment/actions/workflows/tests.yml/badge.svg)

Prédire la consommation électrique **horaire** d'un immeuble de bureaux à Fès, à partir de la météo, de l'occupation et du calendrier. On analyse ensuite les erreurs du modèle et on l'utilise pour **détecter des dérives** (pannes, erreurs de programmation).

Le projet compte quatre notebooks, tous avec le même protocole (découpage chronologique, test utilisé une seule fois) :

| Notebook | Question |
|---|---|
| `notebook.ipynb` | Quel modèle de référence, comment le valider, où se trompe-t-il, comment détecter les dérives ? |
| `notebook_modeles_avances.ipynb` | Des modèles plus avancés font-ils mieux ? (forêt aléatoire, LightGBM, XGBoost, Optuna, réseau de neurones, modèle hybride, ensembles) |
| `notebook_incertitude_detection.ipynb` | Avec quelle marge d'erreur ? Comment détecter les petites dérives ? Pourquoi le modèle attend-il cette valeur ? (prédiction conforme, CUSUM, EWMA, Isolation Forest, SHAP) |
| `notebook_prevision_j1.ipynb` | Peut-on prévoir la consommation du lendemain ? (entrées prévues, retards de consommation) |

## Résultats en bref

Test sur les 6 derniers mois (juillet → décembre 2025), utilisé une seule fois. Consommation moyenne ≈ 79 kWh/h.

| Modèle | MAE heures normales (kWh/h) | Biais au-delà de 40 °C (kWh/h) | Jours d'alerte à tort |
|---|---|---|---|
| Profil moyen (référence naïve) | 22,1 (test global) | – | – |
| Régression degrés-heures (référence physique) | 10,8 (test global) | +92,8 | – |
| Gradient boosting (notebook principal) | 4,87 | +43,0 | 3 (dont 2 dus à la canicule) |
| LightGBM réglé par Optuna | 4,43 | +36,7 | 2 (canicule) |
| **Hybride physique + LightGBM (retenu)** | **4,43** | **−10,2** | **0** |
| Ensemble : hybride + 5 réseaux de neurones | 4,38 | +1,4 | 0 |
| *Plancher théorique (oracle sans bruit)* | *4,10* | | |

- Les modèles avancés battent la référence de façon **significative** (bootstrap par journées), et le gain se confirme sur **5 autres jeux de données**.
- Le modèle **hybride** corrige la principale limite du gradient boosting, qui **plafonne** aux températures jamais vues : la canicule ne déclenche plus de fausse alerte.
- **Intervalles de prédiction à 90 %** réellement à 90 %, de jour comme de nuit et chaque mois, grâce à la prédiction conforme adaptative.
- **Détection** : à taux de fausses alertes égal, la carte **CUSUM** signale les pannes de 2025 dès le 1er jour et détecte 86 % des surconsommations de +4 %, contre 14 % pour une règle de seuil.
- **Explicabilité** : chaque prédiction se décompose exactement en contributions en kWh (physique + valeurs SHAP).
- **Prévision du lendemain** : 6,1 kWh/h d'erreur horaire (≈ 5 % sur l'énergie du jour), 2,5 fois mieux qu'une prévision naïve ; la météo coûte presque toute l'erreur.

## Contenu

| Fichier | Rôle |
|---|---|
| `notebook.ipynb` | Notebook principal, exécuté : problème, nettoyage, exploration, 3 modèles, validation, analyse des erreurs, détection de dérives, robustesse |
| `notebook_modeles_avances.ipynb` | Modèles avancés, exécuté : plancher d'erreur, variables physiques, forêt aléatoire, LightGBM et XGBoost (Optuna), réseau de neurones, modèle hybride, ensembles, tests statistiques |
| `notebook_incertitude_detection.ipynb` | Intervalles de prédiction (conforme simple, par régime, adaptatif ; régression quantile, CQR), détection (CUSUM, EWMA, Isolation Forest) comparée à taux de fausses alertes égal, explicabilité (SHAP) |
| `notebook_prevision_j1.ipynb` | Prévision du lendemain : prévisions météo simulées, occupation prévue, retards de consommation, références naïves |
| `CONCLUSION.md` | Page de conclusion : usages concrets et limites, pour un lecteur non technique |
| `energie/` | Code partagé par les deux notebooks (données, variables, évaluation, modèles, détection) |
| `tests/` | 29 tests automatiques (`pytest`), dont l'absence de fuite d'information du futur |
| `.github/workflows/tests.yml` | Intégration continue : tests et exécution des notebooks rapides à chaque envoi sur GitHub |
| `generate_data.py` | Script de génération des données simulées |
| `data/building_energy.csv` | Données « vues par l'exploitant », avec défauts de capteurs |
| `data/ground_truth.csv` | Vérité cachée, utilisée **uniquement** pour vérifier, jamais pour apprendre |
| `resultats/` | Hyperparamètres trouvés par Optuna et tableaux de comparaison |
| `requirements.txt` | Dépendances |

## Lancer le projet

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux, macOS : source .venv/bin/activate)
pip install -r requirements.txt

python generate_data.py           # régénère data/ (graine 42 par défaut ; les CSV fournis sont identiques)
pytest                            # 29 tests, environ 10 s
jupyter notebook                  # ouvrir les notebooks dans l'ordre du tableau ci-dessus
```

Options du générateur : `--seed`, `--bruit` (bruit de mesure relatif), `--sans-anomalies` (jeu propre, pour tester le pipeline).

Durée d'exécution : environ 1 minute pour le notebook principal ; environ 10 minutes pour le notebook des modèles avancés (6 minutes avec `REGLER = False`, qui relit les hyperparamètres de `resultats/hyperparametres.json` au lieu de relancer Optuna) ; moins d'une minute pour chacun des deux derniers, qui relisent ces hyperparamètres.

## Démarche du notebook principal

1. **Problème** : modèle de référence (« baseline énergétique », approche IPMVP / ASHRAE Guideline 14). Il **n'utilise pas** la consommation passée comme variable, sinon il suivrait les dérives au lieu de les révéler.
2. **Nettoyage** : règle physique pour les pertes de communication du compteur (0 kWh puis rattrapage cumulé). Pour la température, imputation **causale** par la valeur de la veille à la même heure, choisie après comparaison sur des coupures simulées.
3. **Modèles** :
   - profil moyen (référence naïve) ;
   - régression linéaire degrés-heures (référence physique, températures d'équilibre estimées sur les données) ;
   - gradient boosting d'arbres.
4. **Métrique** : MAE en kWh (unité métier). Métriques secondaires : CV(RMSE) et NMBE, avec les seuils ASHRAE. La MAPE est écartée.
5. **Validation** : découpage **chronologique**. Validation croisée à fenêtre croissante (≥ 12 mois d'apprentissage par pli), puis test final sur les 6 derniers mois, utilisé une seule fois. Une démonstration montre qu'un KFold mélangé donne un score environ 7 % trop flatteur, sur les mêmes heures.
6. **Analyse des erreurs** : épisodes anormaux, limites d'extrapolation, effet des pannes de capteurs, erreurs par heure, par type de jour (dont le Ramadan, mesuré sur la validation) et par température.
7. **Usage** : détection de dérives par deux indicateurs (écart journalier et talon de nuit), avec des seuils robustes calibrés sur la validation et une règle de persistance **causale** (alerte si le seuil est dépassé le jour J et le jour J−1).
8. **Robustesse** : le pipeline complet est rejoué sur 5 autres jeux générés avec d'autres graines. Le classement des modèles, la précision et la détection restent stables.

## Démarche du notebook des modèles avancés

1. **Plancher d'erreur** : un « oracle » (vraies équations, sans bruit) mesure l'erreur irréductible, soit environ 3,95 kWh/h en validation. La référence n'en est qu'à 0,85 kWh/h : les gains possibles sont réels mais limités.
2. **Variables physiques enrichies** : inertie thermique (constante de temps choisie par validation), degrés-heures, courbure de la clim, programmation théorique du CVC. Une ablation montre que la programmation apporte l'essentiel du gain.
3. **Modèles** : forêt aléatoire ; LightGBM et XGBoost réglés par **optimisation bayésienne** (Optuna) ; **réseau de neurones** (moyenne de 5 réseaux, car le score dépend de la graine) ; **modèle hybride** (régression physique + LightGBM sur le résidu) ; ensembles.
4. **Évaluation** : validation temporelle, test unique, intervalles de confiance par **bootstrap par journées**, extrapolation au-delà de 40 °C, effet sur la détection, courbe d'apprentissage, robustesse sur 5 autres jeux.
5. **Choix** : l'hybride, aussi précis que les meilleurs, interprétable (coefficients en kWh par °C), utilisable avec 6 mois d'historique, et le seul à bien extrapoler parmi les modèles rapides.

## Démarche du notebook incertitude, détection et explicabilité

1. **Intervalles de prédiction** : la prédiction conforme simple atteint 89 % en moyenne mais seulement 74 % en journée ; la calibration par régime (jour/nuit) corrige cela mais tombe à 77 % en juillet (changement de distribution) ; la régression quantile corrigée (CQR) tient la couverture avec des intervalles larges ; la **prédiction conforme adaptative en ligne (ACI)** tient 90 % chaque mois avec des intervalles 30 % plus étroits.
2. **Détection** : 5 détecteurs (règle de seuil avec et sans persistance, CUSUM, EWMA, Isolation Forest) réglés au **même taux de fausses alertes** sur la validation, puis comparés sur les pannes réelles et sur des **défauts injectés** de taille croissante. La CUSUM est la plus sensible aux petites dérives persistantes.
3. **Explicabilité** : décomposition exacte de chaque prédiction de l'hybride (contributions linéaires de la partie physique + valeurs SHAP du correctif, calculées par TreeSHAP) ; importance globale, effet de la température, explication d'une alerte en cascade.

## Démarche du notebook de prévision J+1

1. **Entrées prévues** : prévision météo simulée (erreur moyenne ≈ 1,2 °C), occupation prévue depuis le calendrier ; les modèles apprennent sur ces prévisions archivées.
2. **Retards de consommation** (veille, semaine précédente, moyennes), connus à minuit : permis pour prévoir, alors qu'ils sont exclus du modèle de surveillance.
3. **Modèles** : références naïves, LightGBM et hybride, avec et sans retards ; erreur horaire, sur l'énergie du jour et sur le pic du jour.
4. **Analyse** : la météo coûte presque toute l'erreur (≈ 1,9 kWh/h par degré d'erreur de prévision) ; les retards absorbent environ un quart d'une panne, ce qui justifie de les exclure du modèle de surveillance.

## Hypothèses de génération des données

Toutes les valeurs chiffrées sont dans le dictionnaire `PARAMS` en tête de `generate_data.py` et peuvent être modifiées.

### Variables produites

| Colonne | Unité | Description |
|---|---|---|
| `timestamp` | heure locale | du 2024-01-01 00:00 au 2025-12-31 23:00, pas horaire (17 544 lignes) |
| `temp_ext_c` | °C | température extérieure **mesurée** (avec trous) |
| `irradiance_wm2` | W/m² | rayonnement solaire global horizontal |
| `occupancy` | personnes | occupation **mesurée** par badges (erreur de comptage ±6 %), dont 2 agents de sécurité 24h/24 |
| `is_holiday` | 0/1 | jour férié marocain |
| `is_ramadan` | 0/1 | période de Ramadan |
| `energy_kwh` | kWh | consommation électrique de l'heure (**cible**), telle que relevée par le compteur |

### Relations

- **Température** : moyenne annuelle 18,5 °C, saison sinusoïdale d'amplitude 9,5 °C (minimum fin janvier, maximum fin juillet). Cycle jour/nuit avec un pic à 15 h, plus ample l'été (±7,5 °C) que l'hiver (±5 °C). Écart météo persistant AR(1) (φ = 0,98 par heure, écart-type stationnaire ≈ 2 °C).
- **Rayonnement** : position du soleil à 34° N (déclinaison et angle horaire), multipliée par une nébulosité journalière aléatoire (loi Beta), plus forte en hiver.
- **Occupation** (220 places) :
  - profils horaires distincts pour lun-jeu, vendredi (pause de midi plus longue), samedi (matin seulement) ;
  - dimanche et jours fériés : sécurité seule ;
  - Ramadan : horaires continus 9 h-15 h ;
  - août : −40 % (congés) ;
  - facteur aléatoire par jour (±7 %) et bruit horaire (±5 %) ;
  - le **capteur** ajoute une erreur de comptage de ±6 % : le modèle reçoit l'occupation mesurée, pas la vraie (fournie dans `ground_truth.csv`).
- **Programmation du CVC** : mode occupé de 6 h à 19 h en semaine, de 8 h à 16 h pendant le Ramadan et de 8 h à 13 h le samedi. Le reste du temps, mode réduit à 25 %.
- **Consommation** = charge de base 38 kWh
  - \+ 0,32 kWh par personne (postes de travail)
  - \+ éclairage d'appoint quand il fait sombre et que le bâtiment est occupé
  - \+ chauffage 9 kWh/°C sous 16 °C
  - \+ climatisation 11 kWh/°C au-dessus de 22 °C

  Le CVC réagit à une température **lissée** (inertie, constante de temps ≈ 6 h) augmentée des apports solaires (1000 W/m² ≈ +3 °C). La climatisation perd 2 % de rendement par degré au-delà de 30 °C, ce qui introduit une non-linéarité.
- **Bruit de mesure** : 4 % multiplicatif + 1,5 kWh additif, indépendant d'une heure à l'autre.
- **Effets non mesurés** : écart relatif persistant AR(1) (écart-type 5 %, demi-vie ≈ 23 h). Il représente ce qu'aucun capteur ne voit : équipements ponctuels, fenêtres ouvertes, comportement des occupants. Sur de vraies données, les erreurs d'un modèle de bâtiment sont autocorrélées.

### Cas atypiques injectés

| Cas | Période | Mécanisme | Ce que le notebook doit montrer |
|---|---|---|---|
| Coupures de la sonde de température | 12 coupures de 3 à 48 h | `temp_ext_c` manquante | Imputation, et dégradation mesurée pendant les coupures |
| Pertes de communication du compteur | 10 épisodes de 1 à 6 h | 0 kWh, puis cumul dans l'heure suivante | Règle de nettoyage physique |
| Panne de climatisation | 14 → 25 juillet 2025 | Consommation de clim ×1,4 | Surconsommation détectée |
| Dérive de programmation | 17 → 21 novembre 2025 | CVC en mode occupé la nuit | Détectée par le talon de nuit |
| Canicule | 4 → 10 août 2025 | +6 °C, jusqu'à 44 °C, hors plage d'apprentissage | Limite d'extrapolation, corrigée par le modèle hybride |

### Simplifications assumées

- Jours fériés religieux et Ramadan placés à des dates **approximatives** (calendrier lunaire).
- Une seule zone thermique. Pas d'humidité ni de vent. Consignes de chauffage et de clim fixes.
- Pas de changement d'heure : au Maroc, le passage à GMT pendant le Ramadan n'est pas simulé.
- La période d'apprentissage (2024 → juin 2025) ne contient pas de panne de bâtiment : c'est une hypothèse forte, discutée dans les limites.

## Environnement testé

Python 3.13 ; pandas 3.0 ; scikit-learn 1.9 ; LightGBM 4.7 ; XGBoost 3.4 ; Optuna 5.1. Sur une autre machine, les résultats des modèles avancés peuvent différer légèrement (calcul parallèle), sans changer les conclusions.

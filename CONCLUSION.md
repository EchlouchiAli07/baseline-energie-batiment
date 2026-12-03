# Conclusion : ce que le modèle permet de faire, et ses limites

## En une phrase

Le modèle estime **combien un immeuble de bureaux devrait consommer**, heure par heure, compte tenu de la météo, de l'occupation et du calendrier. En comparant cette référence à la consommation réelle, on **détecte automatiquement les dérives** du bâtiment.

## Résultats clés

| | Erreur moyenne (MAE) | Biais (NMBE) | Seuils ASHRAE G14 horaires |
|---|---|---|---|
| Profil moyen (référence naïve) | 17,7 kWh/h | −3,5 % | non respectés |
| Régression degrés-heures (référence physique) | 9,1 kWh/h | −0,9 % | respectés |
| **Gradient boosting (retenu)** | **4,8 kWh/h** | **−0,3 %** | **respectés** |

*Validation croisée temporelle. Consommation moyenne ≈ 79 kWh/h.*

Sur les six mois de test, **hors périodes anormales**, l'erreur reste du même ordre : 4,9 kWh/h, soit un CV(RMSE) de 9,8 % pour un seuil de 30 % et un biais de −1,5 %. Le modèle généralise donc à une période qu'il n'a jamais vue.

**Robustesse.** On a régénéré 5 autres jeux de données avec des graines aléatoires différentes et rejoué le même pipeline. Le gradient boosting y obtient 4,7 ± 0,1 kWh/h sur les heures normales, le classement des trois modèles est le même à chaque fois, et les deux pannes sont toujours détectées. Les résultats ne dépendent donc pas d'un tirage favorable.

## Ce que le modèle permet de faire concrètement

1. **Surveiller le bâtiment au quotidien.** Deux indicateurs (écart journalier et écart de consommation de nuit) ont signalé les trois épisodes anormaux de 2025, avec seulement **2 fausses alertes sur 160 jours normaux** du test :
   - une **panne de climatisation**, rendement dégradé pendant 12 jours, signalée dès le premier jour ;
   - une **erreur de programmation horaire**, chauffage actif la nuit pendant 5 jours, signalée dès le premier jour ;
   - une **canicule** hors normes, qui est une limite du modèle et non une panne du bâtiment.
2. **Orienter le diagnostic.** La forme de l'écart indique où chercher :
   - un écart la nuit pointe vers la programmation horaire ;
   - un écart proportionnel à la chaleur pointe vers le rendement de la clim ;
   - un écart pendant une panne de capteur signale une donnée douteuse.
3. **Mesurer des économies.** Après une action (rénovation, nouvelle programmation), on compare la consommation réelle à ce que le modèle prévoit pour le bâtiment « d'avant ». Le faible biais rend cette comparaison fiable sur des cumuls mensuels.

## Ses limites

- **Pas d'extrapolation.** Au-delà de 40 °C, température jamais vue à l'apprentissage, le modèle sous-estime fortement, d'environ 43 kWh/h. Près de cette limite, il devient instable, car il dispose de trop peu d'exemples. Il ne doit pas servir à simuler des étés plus chauds que l'historique.
- **Dépendance aux capteurs.** L'occupation est la variable la plus importante, donc une erreur de comptage des badges se répercute directement. Les coupures de la sonde de température (jusqu'à 2 jours) sont bien compensées par l'imputation « même heure la veille » ; au-delà, il faut une source météo externe.
- **Historique supposé sain.** Si une panne était présente dans les données d'apprentissage sans être repérée, le modèle la considérerait comme normale.
- **Régimes rares peu évalués.** Avec 2 ans de données, le Ramadan n'apparaît pas dans la période de test : sa précision n'est pas mesurée.
- **Données simulées.** Les relations suivent un modèle physique simplifié (voir le README). Sur un vrai bâtiment, il faudrait d'autres variables (humidité, consignes réelles, sous-comptages) et un nettoyage plus lourd.
- **Pas de prévision de demain.** Le modèle utilise l'occupation et la météo *mesurées*. Pour prévoir la consommation du lendemain, il faudrait les prévoir elles aussi, avec une erreur plus grande.

## Pistes d'amélioration

1. **Modèle hybride** : une régression physique, avec un terme de rendement de la clim, porte la tendance et l'extrapolation ; le boosting apprend seulement le résidu.
2. **Contrôle du domaine de validité** : chaque alerte est qualifiée de « hors domaine » quand la température sort de la plage d'apprentissage.
3. **Intervalles de prédiction** (régression quantile) plutôt qu'un seuil fixe, pour adapter la tolérance aux heures plus incertaines.
4. **Ré-entraînement glissant** sur les 12 à 24 derniers mois, en excluant les périodes signalées comme anormales.

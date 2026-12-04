# Conclusion : ce que le modèle permet de faire, et ses limites

## En une phrase

Le modèle estime **combien un immeuble de bureaux devrait consommer**, heure par heure, compte tenu de la météo, de l'occupation et du calendrier. En comparant cette référence à la consommation réelle, on **détecte automatiquement les dérives** du bâtiment.

## Résultats clés

**Notebook principal** (validation croisée temporelle) :

| | Erreur moyenne (MAE) | Biais (NMBE) | Seuils ASHRAE G14 horaires |
|---|---|---|---|
| Profil moyen (référence naïve) | 17,7 kWh/h | −3,5 % | non respectés |
| Régression degrés-heures (référence physique) | 9,1 kWh/h | −0,9 % | respectés |
| Gradient boosting | 4,8 kWh/h | −0,3 % | respectés |

*Consommation moyenne ≈ 79 kWh/h.*

**Modèles avancés** (test sur 6 mois jamais vus, heures normales) :

| | Erreur moyenne (MAE) | Au-delà de 40 °C | Alertes à tort |
|---|---|---|---|
| Gradient boosting (notebook principal) | 4,87 kWh/h | sous-estime de 43 kWh/h | 3 jours |
| **Modèle hybride physique + boosting (retenu)** | **4,43 kWh/h** | **surestime de 10 kWh/h** | **aucune** |
| *Plancher : modèle parfait, sans bruit de mesure* | *4,10 kWh/h* | | |

Le modèle hybride réduit l'erreur de 9 %. L'écart est **statistiquement significatif** (intervalle de confiance par bootstrap) et se retrouve sur **5 autres jeux de données** générés avec d'autres graines. Il comble plus de la moitié de l'écart entre la référence et le plancher d'erreur : la marge restante est faible, car une grande partie de l'erreur vient du bruit de mesure et d'effets qu'aucun capteur ne voit.

## Ce que le modèle permet de faire concrètement

1. **Surveiller le bâtiment au quotidien.** Deux indicateurs (écart journalier et écart de consommation de nuit) signalent les pannes de 2025. La règle n'utilise que le passé : elle peut tourner en temps réel.
   - une **panne de climatisation**, rendement dégradé pendant 12 jours, signalée à la fin du 2e jour ;
   - une **erreur de programmation horaire**, chauffage actif la nuit pendant 5 jours, signalée à la fin du 2e jour ;
   - avec le modèle hybride, **aucune alerte à tort** : ni sur les 160 jours normaux, ni pendant la canicule, où le bâtiment fonctionnait normalement. Le gradient boosting du notebook principal comptait 3 jours d'alerte à tort (2 pendant la canicule, 1 jour normal).
2. **Orienter le diagnostic.** La forme de l'écart indique où chercher :
   - un écart la nuit pointe vers la programmation horaire ;
   - un écart proportionnel à la chaleur pointe vers le rendement de la clim ;
   - un écart pendant une panne de capteur signale une donnée douteuse.
3. **Mesurer des économies.** Après une action (rénovation, nouvelle programmation), on compare la consommation réelle à ce que le modèle prévoit pour le bâtiment « d'avant ». Le faible biais rend cette comparaison fiable sur des cumuls mensuels.
4. **Expliquer le bâtiment.** La partie physique du modèle hybride se lit en kWh : environ 10 kWh par degré de chauffage, 11 kWh par degré de climatisation, et davantage aux fortes chaleurs, quand la clim perd du rendement. Un gestionnaire peut discuter chaque chiffre.
5. **Démarrer vite sur un nouveau bâtiment.** Avec 6 mois d'historique, le modèle hybride est déjà plus précis que le gradient boosting avec 18 mois.
6. **Donner une marge d'erreur.** Chaque prévision horaire est accompagnée d'un intervalle à 90 % qui contient réellement la consommation 9 heures sur 10, de jour comme de nuit et en toute saison (prédiction conforme adaptative).
7. **Repérer les petites dérives.** Une carte de contrôle CUSUM, réglée pour ne pas faire plus de fausses alertes que la règle simple, détecte 86 % des surconsommations persistantes de +4 % (un équipement resté allumé), contre 14 % pour la règle simple, et signale les grosses pannes dès le 1er jour.
8. **Prévoir le lendemain.** Un second modèle, qui utilise la météo prévue et la consommation des jours précédents, prévoit la consommation du lendemain avec environ 5 % d'erreur sur l'énergie du jour : utile pour acheter l'énergie ou anticiper un pic de puissance.

## Ses limites

- **Extrapolation améliorée, pas parfaite.** Au-delà de 40 °C, température jamais vue à l'apprentissage, le gradient boosting plafonne et sous-estime d'environ 43 kWh/h. Le modèle hybride suit la tendance physique, mais garde une erreur moyenne d'environ 20 kWh/h. Il faut signaler les alertes « hors domaine » quand la température sort de la plage connue.
- **Dépendance aux capteurs.** L'occupation est la variable la plus importante : une erreur de comptage des badges se répercute directement. Les coupures de la sonde de température (jusqu'à 2 jours) sont bien compensées par l'imputation « même heure la veille » ; au-delà, il faut une source météo externe.
- **Programmation supposée connue.** Le modèle hybride utilise les horaires théoriques du chauffage et de la clim, paramétrés dans la GTB. Sur un vrai bâtiment, il faut les obtenir auprès de l'exploitant.
- **Historique supposé sain.** Si une panne était présente dans les données d'apprentissage sans être repérée, le modèle la considérerait comme normale.
- **Régimes rares peu évalués.** Le Ramadan est absent de la période de test. Il est bien prédit sur la période de validation (mars 2025), mais sur un seul mois.
- **Données simulées.** Les relations suivent un modèle physique simplifié (voir le README). Sur un vrai bâtiment, il faudrait d'autres variables (humidité, consignes réelles, sous-comptages) et un nettoyage plus lourd.
- **Deux modèles pour deux usages.** Le modèle de surveillance utilise l'occupation et la météo *mesurées*, et jamais la consommation passée. La prévision du lendemain est un modèle séparé, moins précis (6,1 kWh/h au lieu de 4,4) à cause de l'incertitude de la météo, et qui ne doit pas servir à détecter les pannes : il en absorbe environ un quart.

## Pistes d'amélioration

1. **Contrôle du domaine de validité** : chaque alerte est qualifiée de « hors domaine » quand la température sort de la plage d'apprentissage.
2. **Ré-entraînement glissant** sur les 12 à 24 derniers mois, en excluant les périodes signalées comme anormales.
3. **Prévisions météo réelles** archivées, pour remplacer les prévisions simulées.
4. **Validation sur un vrai bâtiment**, par exemple avec les données publiques *Building Data Genome 2*.

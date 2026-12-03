"""Modèle de référence de la consommation électrique d'un immeuble de bureaux.

Code partagé par les deux notebooks du projet :

- ``donnees``      : chargement, règle de nettoyage du compteur, imputation de la température ;
- ``variables``    : régimes de la journée et variables explicatives (toutes causales) ;
- ``evaluation``   : métriques, découpage chronologique, validation croisée temporelle, bootstrap ;
- ``modeles``      : références (profil moyen, régression degrés-heures) et gradient boosting ;
- ``avances``      : modèles avancés (forêt aléatoire, LightGBM, XGBoost, réseau de neurones,
                     modèle hybride physique + boosting, ensemble) ;
- ``detection``    : indicateurs de dérive, seuils robustes, règle de persistance.
"""

__version__ = "2.0.0"

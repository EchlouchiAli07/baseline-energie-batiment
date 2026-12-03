"""
Génération d'un jeu de données simulé : consommation électrique horaire
d'un immeuble de bureaux à Fès (Maroc), 2024-01-01 → 2025-12-31.

Usage
-----
    python generate_data.py                      # paramètres par défaut
    python generate_data.py --seed 7 --bruit 0.08 --sans-anomalies

Sorties (dossier data/)
-----------------------
- building_energy.csv     : ce que verrait un exploitant (variables mesurées
                            + compteur), AVEC défauts de capteurs et anomalies.
- ground_truth.csv        : la « vérité » cachée (température réelle,
                            consommation réelle, indicateurs d'anomalies).
                            Elle n'est JAMAIS utilisée pour entraîner :
                            seulement pour vérifier l'analyse des erreurs.

Toutes les hypothèses sont regroupées dans PARAMS ci-dessous et décrites
dans le README (section « Hypothèses de génération »).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. PARAMÈTRES (toutes les hypothèses chiffrées sont ici)
# ---------------------------------------------------------------------------
PARAMS = {
    # --- Période et site -------------------------------------------------
    "debut": "2024-01-01 00:00",
    "fin": "2025-12-31 23:00",
    "latitude_deg": 34.0,          # Fès
    "decalage_midi_solaire_h": 1.3,  # midi solaire ≈ 13h20 heure locale

    # --- Climat (température extérieure, °C) -----------------------------
    "temp_moyenne_annuelle": 18.5,
    "temp_amplitude_saison": 9.5,    # janv. ≈ 9 °C, juil. ≈ 28 °C (moyennes)
    "temp_amplitude_jour_hiver": 5.0,  # demi-amplitude jour/nuit
    "temp_amplitude_jour_ete": 7.5,
    "temp_heure_max": 15,            # pic de température à 15h
    "temp_ar_phi": 0.98,             # persistance horaire des écarts météo
    "temp_ar_sigma": 0.40,           # → écart-type stationnaire ≈ 2 °C

    # --- Rayonnement solaire (W/m²) ---------------------------------------
    "ghi_ciel_clair_max": 1050.0,
    "attenuation_nuages_max": 0.75,

    # --- Bâtiment et occupation --------------------------------------------
    "capacite_personnes": 220,
    "personnel_securite": 2,         # présent 24h/24
    "facteur_aout": 0.60,            # congés d'été
    "variabilite_jour": 0.07,        # écart-type du facteur d'occupation journalier
    "erreur_comptage": 0.06,         # comptage badges imparfait (±6 %) : la variable MESURÉE est bruitée

    # --- Modèle énergétique (kWh par heure) --------------------------------
    "charge_base_kwh": 38.0,         # serveurs, ventilation mini, veille
    "kwh_par_personne": 0.32,        # postes de travail + part d'éclairage
    "eclairage_appoint_kwh": 18.0,   # éclairage quand il fait sombre et occupé
    "consigne_chauffage": 16.0,      # température d'équilibre chauffage (°C)
    "consigne_clim": 22.0,           # température d'équilibre climatisation (°C)
    "k_chauffage": 9.0,              # kWh par °C sous la consigne
    "k_clim": 11.0,                  # kWh par °C au-dessus de la consigne
    "gain_solaire_degres": 3.0,      # 1000 W/m² ≈ +3 °C de température ressentie
    "perte_cop_par_degre": 0.02,     # au-delà de 30 °C, la clim perd 2 %/°C de rendement
    "constante_inertie_h": 6.0,      # inertie thermique du bâtiment
    "facteur_mode_reduit": 0.25,     # CVC en mode réduit (nuit, week-end)

    # --- Bruit ---------------------------------------------------------------
    "bruit_multiplicatif": 0.04,     # 4 % d'écart-type
    "bruit_additif_kwh": 1.5,
    # Effets NON mesurés et persistants (équipements ponctuels, fenêtres ouvertes,
    # comportement des occupants) : écart relatif AR(1) qui dure ≈ 1 journée.
    "effet_persistant_phi": 0.97,    # demi-vie ≈ 23 h
    "effet_persistant_sigma": 0.05,  # écart-type stationnaire : 5 % de la consommation

    # --- Cas atypiques -----------------------------------------------------
    "n_pannes_sonde_temp": 12,       # coupures de la sonde de température
    "duree_panne_sonde_h": (3, 48),
    "n_pertes_compteur": 10,         # pertes de communication du compteur
    "duree_perte_compteur_h": (1, 6),
    "panne_clim": ("2025-07-14", "2025-07-25", 1.40),     # rendement dégradé : +40 %
    "derive_programmation": ("2025-11-17", "2025-11-21"),  # CVC reste en mode occupé la nuit
    "canicule": ("2025-08-04", "2025-08-10", 6.0),        # +6 °C, hors plage d'apprentissage
}

# Jours fériés marocains 2024-2025.
# Fêtes civiles : dates fixes. Fêtes religieuses : dates approximatives
# (calendrier lunaire), suffisantes pour une simulation.
JOURS_FERIES = [
    # 2024
    "2024-01-01", "2024-01-11", "2024-01-14", "2024-04-10", "2024-04-11",
    "2024-05-01", "2024-06-17", "2024-06-18", "2024-07-08", "2024-07-30",
    "2024-08-14", "2024-08-20", "2024-08-21", "2024-09-16", "2024-09-17",
    "2024-11-06", "2024-11-18",
    # 2025
    "2025-01-01", "2025-01-11", "2025-01-14", "2025-03-31", "2025-04-01",
    "2025-05-01", "2025-06-07", "2025-06-08", "2025-06-27", "2025-07-30",
    "2025-08-14", "2025-08-20", "2025-08-21", "2025-09-05", "2025-09-06",
    "2025-11-06", "2025-11-18",
]

# Ramadan (approximatif) : horaires continus 9h-15h dans l'administration.
RAMADAN = [("2024-03-11", "2024-04-09"), ("2025-03-01", "2025-03-30")]

# Profils d'occupation horaire (fraction de la capacité), index = heure 0..23
PROFIL_SEMAINE = np.array([0, 0, 0, 0, 0, 0, 0, .05, .45, .85, .95, .95,
                           .80, .60, .85, .90, .85, .55, .20, .06, .02, 0, 0, 0])
PROFIL_VENDREDI = np.array([0, 0, 0, 0, 0, 0, 0, .05, .45, .85, .95, .90,
                            .60, .30, .70, .80, .75, .45, .15, .04, .01, 0, 0, 0])
PROFIL_SAMEDI = np.array([0, 0, 0, 0, 0, 0, 0, 0, .05, .15, .15, .15,
                          .12, .03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
PROFIL_RAMADAN = np.array([0, 0, 0, 0, 0, 0, 0, 0, .20, .70, .85, .85,
                           .85, .85, .80, .30, .05, 0, 0, 0, 0, 0, 0, 0])


# ---------------------------------------------------------------------------
# 2. FONCTIONS DE GÉNÉRATION
# ---------------------------------------------------------------------------
def calendrier(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Jours fériés, Ramadan et type de jour."""
    jours = idx.normalize()
    feries = pd.to_datetime(JOURS_FERIES)
    is_holiday = jours.isin(feries)
    is_ramadan = np.zeros(len(idx), dtype=bool)
    for d, f in RAMADAN:
        is_ramadan |= (jours >= pd.Timestamp(d)) & (jours <= pd.Timestamp(f))
    return pd.DataFrame({"is_holiday": is_holiday, "is_ramadan": is_ramadan}, index=idx)


def temperature(idx: pd.DatetimeIndex, p: dict, rng: np.random.Generator) -> np.ndarray:
    """Température = saison + cycle jour/nuit + écart météo persistant AR(1)."""
    doy = idx.day_of_year.to_numpy()
    h = idx.hour.to_numpy()
    saison = -np.cos(2 * np.pi * (doy - 20) / 365.25)        # -1 en janvier, +1 en juillet
    t_saison = p["temp_moyenne_annuelle"] + p["temp_amplitude_saison"] * saison
    amp_jour = (p["temp_amplitude_jour_hiver"]
                + (p["temp_amplitude_jour_ete"] - p["temp_amplitude_jour_hiver"]) * (saison + 1) / 2)
    t_jour = amp_jour * np.cos(2 * np.pi * (h - p["temp_heure_max"]) / 24)
    ecart = np.zeros(len(idx))
    eps = rng.normal(0, p["temp_ar_sigma"], len(idx))
    for i in range(1, len(idx)):
        ecart[i] = p["temp_ar_phi"] * ecart[i - 1] + eps[i]
    return t_saison + t_jour + ecart


def rayonnement(idx: pd.DatetimeIndex, p: dict, rng: np.random.Generator) -> np.ndarray:
    """Rayonnement global horizontal : position du soleil × nébulosité journalière."""
    doy = idx.day_of_year.to_numpy()
    h_solaire = idx.hour.to_numpy() + 0.5 - p["decalage_midi_solaire_h"]
    lat = np.radians(p["latitude_deg"])
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    angle_h = np.radians(15 * (h_solaire - 12))
    sin_elev = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(angle_h)
    ciel_clair = p["ghi_ciel_clair_max"] * np.clip(sin_elev, 0, None) ** 1.15
    # Nébulosité : plus de nuages en hiver (loi Beta dont la moyenne varie avec la saison)
    jours = idx.normalize()
    jours_uniques = jours.unique()
    saison_j = -np.cos(2 * np.pi * (jours_uniques.day_of_year - 20) / 365.25)
    a = 1.2 - 0.5 * saison_j   # hiver : a ≈ 1.7 → plus nuageux
    b = 2.5 + 2.0 * saison_j   # été   : b ≈ 4.5 → plus dégagé
    nuages_j = pd.Series(rng.beta(a, b), index=jours_uniques)
    nuages = nuages_j.reindex(jours).to_numpy()
    return ciel_clair * (1 - p["attenuation_nuages_max"] * nuages)


def occupation(idx: pd.DatetimeIndex, cal: pd.DataFrame, p: dict,
               rng: np.random.Generator) -> np.ndarray:
    """Nombre de personnes présentes selon le type de jour et des aléas."""
    h = idx.hour.to_numpy()
    dow = idx.day_of_week.to_numpy()      # 0 = lundi
    profil = np.where(dow == 4, PROFIL_VENDREDI[h], PROFIL_SEMAINE[h])
    profil = np.where(cal["is_ramadan"] & (dow < 5), PROFIL_RAMADAN[h], profil)
    profil = np.where(dow == 5, PROFIL_SAMEDI[h], profil)
    profil = np.where((dow == 6) | cal["is_holiday"], 0.0, profil)

    jours = idx.normalize()
    jours_uniques = jours.unique()
    facteur_j = pd.Series(np.clip(rng.normal(1, p["variabilite_jour"], len(jours_uniques)), 0.7, 1.2),
                          index=jours_uniques).reindex(jours).to_numpy()
    facteur_j = np.where(idx.month == 8, facteur_j * p["facteur_aout"], facteur_j)
    bruit = rng.normal(1, 0.05, len(idx))
    occ = p["capacite_personnes"] * profil * facteur_j * bruit
    return np.clip(np.round(occ), 0, p["capacite_personnes"]) + p["personnel_securite"]


def mode_cvc(idx: pd.DatetimeIndex, cal: pd.DataFrame, p: dict) -> np.ndarray:
    """Programmation horaire du chauffage/clim : 1 = mode occupé, sinon mode réduit."""
    h = idx.hour.to_numpy()
    dow = idx.day_of_week.to_numpy()
    occupe = (dow < 5) & (h >= 6) & (h < 19)                       # jours ouvrés 6h-19h
    occupe = np.where(cal["is_ramadan"] & (dow < 5), (h >= 8) & (h < 16), occupe)
    occupe = np.where(dow == 5, (h >= 8) & (h < 13), occupe)        # samedi matin
    occupe = np.where(cal["is_holiday"], False, occupe)
    return np.where(occupe, 1.0, p["facteur_mode_reduit"])


def inertie(temp: np.ndarray, tau: float) -> np.ndarray:
    """Température 'vue' par le bâtiment : moyenne exponentielle causale."""
    t_eff = np.empty_like(temp)
    t_eff[0] = temp[0]
    for i in range(1, len(temp)):
        t_eff[i] = t_eff[i - 1] + (temp[i] - t_eff[i - 1]) / tau
    return t_eff


def consommation(temp, ghi, occ, mode, p, panne_clim_mask, facteur_panne):
    """Décomposition physique simplifiée de la consommation horaire (kWh)."""
    t_eff = inertie(temp, p["constante_inertie_h"])
    t_ressentie = t_eff + p["gain_solaire_degres"] * ghi / 1000
    chauffage = p["k_chauffage"] * np.clip(p["consigne_chauffage"] - t_ressentie, 0, None)
    clim = p["k_clim"] * np.clip(t_ressentie - p["consigne_clim"], 0, None)
    clim *= 1 + p["perte_cop_par_degre"] * np.clip(temp - 30, 0, None)   # non-linéarité
    clim = np.where(panne_clim_mask, clim * facteur_panne, clim)
    cvc = (chauffage + clim) * mode
    taux_occ = occ / p["capacite_personnes"]
    eclairage = p["eclairage_appoint_kwh"] * (1 - np.minimum(1, ghi / 400)) * taux_occ
    usages = p["kwh_par_personne"] * occ
    return p["charge_base_kwh"] + usages + eclairage + cvc


def injecter_pannes_sonde(temp: np.ndarray, p: dict, rng) -> np.ndarray:
    """Coupures de la sonde de température extérieure → valeurs manquantes."""
    mesure = temp.copy()
    n = len(temp)
    for _ in range(p["n_pannes_sonde_temp"]):
        debut = rng.integers(0, n - 50)
        duree = rng.integers(*p["duree_panne_sonde_h"])
        mesure[debut:debut + duree] = np.nan
    return mesure


def injecter_pertes_compteur(energie: np.ndarray, p: dict, rng):
    """Perte de communication : k heures à 0, puis l'heure suivante contient le cumul."""
    mesure = energie.copy()
    flag = np.zeros(len(energie), dtype=bool)
    n = len(energie)
    for _ in range(p["n_pertes_compteur"]):
        debut = rng.integers(0, n - 10)
        k = rng.integers(*p["duree_perte_compteur_h"])
        cumul = energie[debut:debut + k + 1].sum()
        mesure[debut:debut + k] = 0.0
        mesure[debut + k] = cumul          # rattrapage
        flag[debut:debut + k + 1] = True
    return mesure, flag


# ---------------------------------------------------------------------------
# 3. ASSEMBLAGE
# ---------------------------------------------------------------------------
def generer(p: dict, seed: int = 42, avec_anomalies: bool = True):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(p["debut"], p["fin"], freq="h", name="timestamp")
    cal = calendrier(idx)

    temp = temperature(idx, p, rng)
    canicule = np.zeros(len(idx), dtype=bool)
    if avec_anomalies:
        d, f, delta = p["canicule"]
        canicule = (idx >= pd.Timestamp(d)) & (idx < pd.Timestamp(f) + pd.Timedelta(days=1))
        temp = temp + np.where(canicule, delta, 0.0)

    ghi = rayonnement(idx, p, rng)
    occ = occupation(idx, cal, p, rng)
    mode = mode_cvc(idx, cal, p)

    panne_clim = np.zeros(len(idx), dtype=bool)
    derive = np.zeros(len(idx), dtype=bool)
    facteur_panne = 1.0
    if avec_anomalies:
        d, f, facteur_panne = p["panne_clim"]
        panne_clim = (idx >= pd.Timestamp(d)) & (idx < pd.Timestamp(f) + pd.Timedelta(days=1))
        d, f = p["derive_programmation"]
        derive = (idx >= pd.Timestamp(d)) & (idx < pd.Timestamp(f) + pd.Timedelta(days=1))
        derive &= mode < 1                       # seulement les heures normalement en mode réduit
        mode = np.where(derive, 1.0, mode)

    energie_vraie = consommation(temp, ghi, occ, mode, p, panne_clim, facteur_panne)
    bruit = (rng.normal(0, p["bruit_multiplicatif"], len(idx)) * energie_vraie
             + rng.normal(0, p["bruit_additif_kwh"], len(idx)))
    phi, sig = p["effet_persistant_phi"], p["effet_persistant_sigma"]
    eps = rng.normal(0, sig * np.sqrt(1 - phi ** 2), len(idx))   # innovation → écart-type stationnaire = sig
    persistant = np.zeros(len(idx))
    for i in range(1, len(idx)):
        persistant[i] = phi * persistant[i - 1] + eps[i]
    energie_vraie = np.clip(energie_vraie * (1 + persistant) + bruit, 0, None)

    if avec_anomalies:
        temp_mesuree = injecter_pannes_sonde(temp, p, rng)
        energie_mesuree, flag_compteur = injecter_pertes_compteur(energie_vraie, p, rng)
    else:
        temp_mesuree, energie_mesuree = temp.copy(), energie_vraie.copy()
        flag_compteur = np.zeros(len(idx), dtype=bool)

    # Capteur d'occupation imparfait (oublis de badge, visiteurs). Générateur séparé
    # pour ne pas décaler les autres tirages aléatoires.
    rng_capteur = np.random.default_rng(seed + 1000)
    occ_mesuree = np.clip(np.round(occ * rng_capteur.normal(1, p["erreur_comptage"], len(idx))), 0, None)

    donnees = pd.DataFrame({
        "temp_ext_c": np.round(temp_mesuree, 1),
        "irradiance_wm2": np.round(ghi, 0),
        "occupancy": occ_mesuree.astype(int),
        "is_holiday": cal["is_holiday"].astype(int),
        "is_ramadan": cal["is_ramadan"].astype(int),
        "energy_kwh": np.round(energie_mesuree, 2),
    }, index=idx)

    verite = pd.DataFrame({
        "temp_ext_vraie_c": np.round(temp, 2),
        "occupancy_vraie": occ.astype(int),
        "energy_vraie_kwh": np.round(energie_vraie, 2),
        "flag_panne_clim": panne_clim.astype(int),
        "flag_derive_programmation": derive.astype(int),
        "flag_canicule": canicule.astype(int),
        "flag_perte_compteur": flag_compteur.astype(int),
        "flag_sonde_temp_hs": np.isnan(temp_mesuree).astype(int),
    }, index=idx)
    return donnees, verite


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bruit", type=float, default=PARAMS["bruit_multiplicatif"],
                        help="bruit multiplicatif (écart-type relatif)")
    parser.add_argument("--sans-anomalies", action="store_true",
                        help="génère un jeu 'propre' (utile pour tester le pipeline)")
    parser.add_argument("--sortie", default="data")
    args = parser.parse_args()

    p = dict(PARAMS, bruit_multiplicatif=args.bruit)
    donnees, verite = generer(p, seed=args.seed, avec_anomalies=not args.sans_anomalies)

    out = Path(args.sortie)
    out.mkdir(parents=True, exist_ok=True)
    donnees.to_csv(out / "building_energy.csv")
    verite.to_csv(out / "ground_truth.csv")
    print(f"{len(donnees)} lignes écrites dans {out}/")
    print(donnees.describe().round(1).T[["mean", "min", "max"]])


if __name__ == "__main__":
    main()

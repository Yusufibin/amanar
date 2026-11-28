# Amanar — BUILD IN PUBLIC

GEOINT satellitaire sur le Sahel.

Amanar, c'est Orion en tamasheq, l'étoile qui sert à naviguer au Sahara.

Amanar compare deux périodes d'imagerie satellite publique (optique, radar, thermique) et liste les
**anomalies de surface** apparues entre les deux : nouvelles structures, surfaces claires,
défrichements, pistes, activité thermique persistante. Chaque anomalie est accompagnée de ses
preuves capteur par capteur, d'un niveau de confiance et des explications alternatives à vérifier.

> ⚠️ **Une anomalie n'est pas un camp armé.** Un campement pastoral, un site d'orpaillage, un camp de
> déplacés ou un chantier produisent les mêmes signatures. Amanar n'attribue **jamais** une
> détection à un acteur. Toute conclusion exige une vérification humaine et des sources
> indépendantes. Les coordonnées précises (`detections.geojson`) sont à usage interne ; pour publier,
> utilisez `public.geojson` (agrégé sur une maille ≥ 1 km, sans contexte ACLED).

## Ce que fait le pipeline

| Étape | Données | Méthode |
|---|---|---|
| Recherche | STAC Earth Search (Sentinel-2), Planetary Computer (Sentinel-1 RTC, Landsat C2 L2) | pagination, signature SAS automatique |
| Lecture | Cloud-Optimized GeoTIFF | requêtes HTTP Range : seules les tuiles utiles sont lues (≈ 3 % d'un COG), cache disque |
| Optique | Sentinel-2 L2A, 6 bandes, 10 m | masque nuages SCL, composite médian, magnitude du vecteur de changement, score z robuste (médiane/MAD), ΔNDVI, Δbrillance |
| Radar | Sentinel-1 RTC VV/VH | même orbite relative avant/après, filtrage du chatoiement, rapport logarithmique en dB |
| Thermique | Landsat 8/9 bande 10 ; NASA FIRMS VIIRS/MODIS | ΔLST ; DBSCAN des points chauds, persistance nocturne vs feux de brousse |
| Pistes | composite optique | filtre de lignes orienté bilatéral, suppression des non-maxima, hystérésis, squelette, plus long chemin |
| Exclusions | MNDWI, VV < -20 dB, NDVI max | eau (fleuve, mares, rizières) et dynamique agricole écartées ou déclassées |
| Fusion | toutes les preuves + ACLED (contexte) | « OU bruité » pondéré ; confiance **élevée = au moins deux capteurs indépendants** ; ACLED ne compte jamais comme preuve |

## Installation

```sh
cargo build --release
./target/release/amanar --help
```

Rust ≥ 1.85 (édition 2024). Aucune dépendance système : pas de GDAL, pas de PROJ.

## Utilisation

```sh
# Scènes disponibles
amanar search --bbox 2.10,13.45,2.16,13.51 --from 2026-01-01 --to 2026-02-28 --sensor s2

# Analyse complète avant / après
export FIRMS_MAP_KEY=...            # clé gratuite : https://firms.modaps.eosdis.nasa.gov/api/map_key/
amanar scan \
  --bbox 2.10,13.45,2.16,13.51 \
  --before 2025-01-01:2025-02-28 \
  --after  2026-01-01:2026-02-28 \
  --acled-csv export_acled.csv \
  --cache ~/.cache/amanar \
  --out resultats/

# Points chauds seuls
amanar thermal --bbox 2.3,15.4,2.5,15.6 --from 2026-03-01 --to 2026-03-31 --out thermique.geojson

# Pistes sur un GeoTIFF local (nouvelles pistes seulement si --before)
amanar tracks --input apres.tif --before avant.tif --out pistes.geojson
```

Comparez des périodes de même saison (saison sèche contre saison sèche) : la végétation et
l'humidité des sols changent fortement entre juin et octobre.

### Sorties de `scan`

| Fichier | Contenu |
|---|---|
| `report.md` | synthèse, scènes utilisées, anomalies prioritaires, explications alternatives |
| `detections.geojson` / `.csv` | anomalies complètes (coordonnées précises, **ne pas diffuser**) |
| `public.geojson` | comptes agrégés par maille (`--public-cell-km`, 10 km par défaut) |
| `thermal_clusters.json` | groupes de points chauds FIRMS |
| `layers/*.tif` | couches GeoTIFF (score z optique, dB SAR, ΔLST, ΔNDVI, masques…) pour QGIS |
| `quicklooks/*.png` | aperçus avec contours des anomalies (rouge = élevée, orange = moyenne, jaune = faible) |
| `run.json` | provenance : paramètres, identifiants des scènes, volume téléchargé |

## Limites connues

- **Résolution** : 10 m en optique et en radar. Un véhicule isolé n'est pas visible ; un campement de
  quelques tentes est à la limite. Le suivi de convois exige de l'imagerie commerciale sous le mètre.
- **Thermique** : FIRMS détecte des feux (pixel de 375 m), pas des personnes ni des moteurs.
- **Relief et ombres** : dans l'Aïr ou l'Adrar des Ifoghas, les variations d'éclairement saisonnières
  produisent des anomalies optiques de confiance faible ou moyenne. Validation réelle sur 116 km²
  quasi inhabités de l'Aïr : 1 anomalie élevée, 23 moyennes, 651 faibles.
- **ACLED** : l'API demande un compte ; Amanar lit un export CSV.
- **Zone** : 2 500 km² maximum par analyse (mémoire et temps). Découpez au-delà.

## Tests

```sh
cargo test                          # unitaires, propriétés, CLI, bout en bout sur serveur simulé
AMANAR_LIVE=1 cargo test --release  # + tests réseau réels (COG Sentinel-2, S1, Landsat, scan Niamey)
```

Le test de bout en bout (`tests/scan_e2e.rs`) monte un serveur STAC/COG/FIRMS simulé avec une scène
sahélienne synthétique : un « camp » de 9 × 9 pixels visible en optique, en radar et en thermique,
une piste nouvelle, des nuages, une orbite SAR parasite, des pannes réseau transitoires. Il vérifie
que le camp sort en tête (confiance élevée, quatre capteurs concordants, à moins de 30 m de sa
position réelle), qu'il n'y a aucune autre alerte élevée, que la piste est retrouvée à la bonne
longueur, que la version publique ne divulgue aucune coordonnée précise, que les URL sont signées,
que les lectures sont partielles et que le cache disque évite les retéléchargements.

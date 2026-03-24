# Extraction d'indices satellitaires

Application Streamlit construite à partir de `sat_ind_GEE.ipynb`.

## Lancer l'application

```bash
cd "Extraction indices satellitaires"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
streamlit run app.py
```

## Dépendances principales

- `streamlit`
- `earthengine-api`
- `geemap`
- `geopandas`
- `pandas`
- `shapely`
- `pyogrio`

## Note sur Earth Engine

- Le module Python importé dans le code est `ee`.
- Le nom du package à installer est `earthengine-api`.
- Vérification rapide:

```bash
python3 -c "import ee; print(ee.__file__)"
```

## Notes

- Authentifiez Earth Engine avant le premier lancement avec `earthengine authenticate`.
- Si un import échoue au lancement, installez d'abord les dépendances avec `python3 -m pip install -r requirements.txt`.
- Si `ee` est introuvable, vérifiez que `earthengine-api` est bien installé dans le même interpréteur Python que celui utilisé pour lancer Streamlit.
- L'application accepte un AOI en `GeoJSON`, `GeoPackage`, `Shapefile` ou un `ZIP` contenant un shapefile.
- Si `Conserver les parcelles` est décoché, toutes les géométries sont fusionnées et le résumé est calculé sur l'AOI complète.
- Les exports de `polygon_summary_df` sont disponibles en `GeoJSON` et en `Shapefile` compressé.

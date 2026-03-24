from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import tempfile
import zipfile

import pandas as pd
try:
    import ee
    import folium
    import geopandas as gpd
    import streamlit as st
    import streamlit.components.v1 as components
except ModuleNotFoundError as exc:
    missing_package = exc.name
    raise ModuleNotFoundError(
        "Missing Python dependency: "
        f"`{missing_package}`. Install the app requirements with "
        f"`{sys.executable} -m pip install -r requirements.txt` "
        "from inside the `Extraction indices satellitaires` folder."
    ) from exc


st.set_page_config(
    page_title="Extraction d'indices satellitaires",
    layout="wide",
)


EE_PROJECT_DEFAULT = "irda-databio-ind-sat"
FIELD_ID_CANDIDATES = ("field_id", "noChamp", "id", "name", "nom")


# Parametres des collections supportees: identifiant GEE, bandes utiles,
# configuration RGB et echelle spatiale de travail.
COLLECTIONS = {
    "Sentinel-2 SR Harmonized": {
        "collection_id": "COPERNICUS/S2_SR_HARMONIZED",
        "cloud_property": "CLOUDY_PIXEL_PERCENTAGE",
        "scale": 10,
        "rgb_bands": ["B4", "B3", "B2"],
        "rgb_vis": {"min": 0, "max": 3000},
        "bands": {
            "blue": "B2",
            "green": "B3",
            "red": "B4",
            "rededge": "B5",
            "nir": "B8",
            "swir1": "B11",
        },
    },
    "Landsat 8-9 Collection 2 L2": {
        "collection_id": [
            "LANDSAT/LC08/C02/T1_L2",
            "LANDSAT/LC09/C02/T1_L2",
        ],
        "cloud_property": "CLOUD_COVER",
        "scale": 30,
        "rgb_bands": ["SR_B4", "SR_B3", "SR_B2"],
        "rgb_vis": {"min": 0.02, "max": 0.3},
        "bands": {
            "blue": "SR_B2",
            "green": "SR_B3",
            "red": "SR_B4",
            "nir": "SR_B5",
            "swir1": "SR_B6",
        },
    },
}


# Definition centralisee des indices calculables. Chaque indice declare
# les bandes requises, la formule de calcul et la palette d'affichage.
INDEX_DEFINITIONS = {
    "NDVI": {
        "required": ("nir", "red"),
        "fn": lambda img, b: img.normalizedDifference([b["nir"], b["red"]]).rename("NDVI"),
        "palette": ["#8c510a", "#d8b365", "#f6e8c3", "#5ab4ac", "#01665e"],
    },
    "NDRE": {
        "required": ("nir", "rededge"),
        "fn": lambda img, b: img.normalizedDifference([b["nir"], b["rededge"]]).rename("NDRE"),
        "palette": ["#8c510a", "#d8b365", "#f6e8c3", "#1b7837", "#00441b"],
    },
    "GNDVI": {
        "required": ("nir", "green"),
        "fn": lambda img, b: img.normalizedDifference([b["nir"], b["green"]]).rename("GNDVI"),
        "palette": ["#a6611a", "#dfc27d", "#80cdc1", "#018571"],
    },
    "EVI": {
        "required": ("nir", "red", "blue"),
        "fn": lambda img, b: img.expression(
            "2.5 * ((nir - red) / (nir + 6 * red - 7.5 * blue + 1))",
            {
                "nir": img.select(b["nir"]),
                "red": img.select(b["red"]),
                "blue": img.select(b["blue"]),
            },
        ).rename("EVI"),
        "palette": ["#762a83", "#af8dc3", "#e7d4e8", "#7fbf7b", "#1b7837"],
    },
    "SAVI": {
        "required": ("nir", "red"),
        "fn": lambda img, b: img.expression(
            "((nir - red) / (nir + red + 0.5)) * 1.5",
            {
                "nir": img.select(b["nir"]),
                "red": img.select(b["red"]),
            },
        ).rename("SAVI"),
        "palette": ["#a6611a", "#dfc27d", "#c7eae5", "#018571"],
    },
    "NDMI": {
        "required": ("nir", "swir1"),
        "fn": lambda img, b: img.normalizedDifference([b["nir"], b["swir1"]]).rename("NDMI"),
        "palette": ["#8c510a", "#f6e8c3", "#80cdc1", "#01665e"],
    },
}


def initialize_earth_engine(project: str) -> None:
    try:
        ee.Initialize(project=project)
    except Exception as exc:
        raise RuntimeError(
            "Earth Engine n'est pas initialisé. "
            "Exécutez `earthengine authenticate` dans un terminal, "
            "puis relancez l'application."
        ) from exc


def gdf_to_ee_feature_collection(gdf: gpd.GeoDataFrame) -> ee.FeatureCollection:
    # Conversion explicite GeoPandas -> Earth Engine pour pouvoir reutiliser
    # les geometries et attributs dans les traitements cote GEE.
    features = []
    for _, row in gdf.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue
        props = {key: value for key, value in row.drop(labels="geometry").items() if pd.notna(value)}
        features.append(
            ee.Feature(
                ee.Geometry(geometry.__geo_interface__),
                props,
            )
        )
    if not features:
        raise ValueError("Aucune géométrie valide à envoyer vers Earth Engine.")
    return ee.FeatureCollection(features)


def ee_feature_collection_to_gdf(feature_collection: ee.FeatureCollection) -> gpd.GeoDataFrame:
    # Recuperation des resultats GEE cote Python afin de les manipuler
    # ensuite avec pandas/geopandas et les exporter facilement.
    data = feature_collection.getInfo()
    features = data.get("features", [])
    if not features:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")


def collection_to_metadata_df(
    collection: ee.ImageCollection,
    cloud_property: str,
) -> pd.DataFrame:
    # On transforme chaque image en "feature" de metadonnees afin d'obtenir
    # un tableau simple pour alimenter l'interface et le choix de l'image.
    metadata_fc = ee.FeatureCollection(
        collection.map(
            lambda img: ee.Feature(
                None,
                {
                    "image_id": img.get("system:index"),
                    "image_date": ee.Date(img.get("system:time_start")).format("YYYY-MM-dd"),
                    "timestamp": img.get("system:time_start"),
                    "cloud_percentage": img.get(cloud_property),
                },
            )
        )
    )
    data = metadata_fc.getInfo()
    rows = [feature["properties"] for feature in data.get("features", [])]
    metadata_df = pd.DataFrame(rows)
    if metadata_df.empty:
        return metadata_df
    metadata_df["image_date"] = pd.to_datetime(metadata_df["image_date"])
    metadata_df = metadata_df.sort_values(["image_date", "cloud_percentage", "image_id"]).reset_index(drop=True)
    return metadata_df


def add_ee_layer(
    fmap: folium.Map,
    ee_object: ee.ComputedObject,
    vis_params: dict,
    layer_name: str,
) -> None:
    # Folium ne sait pas lire directement les objets GEE; on cree donc une
    # couche tuilée a partir de l'URL fournie par Earth Engine.
    map_id = ee.Image(ee_object).getMapId(vis_params)
    folium.TileLayer(
        tiles=map_id["tile_fetcher"].url_format,
        attr="Google Earth Engine",
        name=layer_name,
        overlay=True,
        control=True,
    ).add_to(fmap)


def build_polygon_style_function(index_name: str):
    # Style dynamique pour colorer les polygones selon la valeur moyenne de
    # l'indice affiche sur la carte.
    thresholds = [-0.2, 0.0, 0.2, 0.4, 0.6]
    colors = ["#8c510a", "#d8b365", "#f6e8c3", "#5ab4ac", "#01665e", "#003c30"]

    def style_function(feature):
        value = feature["properties"].get(index_name)
        color = "#808080"
        if value is not None:
            color = colors[-1]
            for threshold, threshold_color in zip(thresholds, colors):
                if value < threshold:
                    color = threshold_color
                    break
        return {
            "color": "#222222",
            "weight": 1,
            "fillColor": color,
            "fillOpacity": 0.65,
        }

    return style_function


def get_supported_indices(collection_name: str) -> list[str]:
    # Certains indices ne sont pas disponibles pour toutes les collections
    # car certaines bandes (ex. red-edge) n'existent pas partout.
    band_map = COLLECTIONS[collection_name]["bands"]
    supported = []
    for index_name, definition in INDEX_DEFINITIONS.items():
        if all(band in band_map for band in definition["required"]):
            supported.append(index_name)
    return supported


def read_uploaded_vector(uploaded_file) -> gpd.GeoDataFrame:
    # Le fichier charge par Streamlit est recopie dans un dossier temporaire
    # pour permettre une lecture uniforme, y compris pour les ZIP.
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        file_path = tmp_path / uploaded_file.name
        file_path.write_bytes(uploaded_file.getbuffer())

        if suffix == ".zip":
            with zipfile.ZipFile(file_path) as zf:
                zf.extractall(tmp_path)
            candidates = list(tmp_path.rglob("*.shp")) + list(tmp_path.rglob("*.geojson")) + list(tmp_path.rglob("*.json"))
            if not candidates:
                raise ValueError("Le ZIP doit contenir un shapefile ou un GeoJSON.")
            vector_path = candidates[0]
        elif suffix in {".geojson", ".json", ".shp", ".gpkg"}:
            vector_path = file_path
        else:
            raise ValueError("Formats supportés: .geojson, .json, .shp, .gpkg ou .zip.")

        gdf = gpd.read_file(vector_path)

    if gdf.empty:
        raise ValueError("Le fichier chargé ne contient aucune géométrie.")
    if gdf.crs is None:
        raise ValueError("Le fichier chargé n'a pas de CRS défini.")
    return gdf


def prepare_aoi_gdf(gdf: gpd.GeoDataFrame, use_parcels: bool) -> gpd.GeoDataFrame:
    # Nettoyage minimal des geometries et normalisation en WGS84, le CRS
    # attendu par Earth Engine pour les echanges de geometries.
    aoi_gdf = gdf.copy()
    aoi_gdf = aoi_gdf[aoi_gdf.geometry.notna()].explode(ignore_index=True)
    aoi_gdf = aoi_gdf.to_crs(4326)

    field_id_column = next((col for col in FIELD_ID_CANDIDATES if col in aoi_gdf.columns), None)

    if use_parcels:
        # Si on conserve les parcelles, on garde une ligne par geometrie
        # avec un identifiant de champ et un numero de parcelle.
        if field_id_column:
            aoi_gdf["field_id"] = aoi_gdf[field_id_column].astype(str)
        else:
            aoi_gdf["field_id"] = [f"AOI_{idx:03d}" for idx in range(1, len(aoi_gdf) + 1)]
        aoi_gdf["parcel_number"] = aoi_gdf.groupby("field_id").cumcount() + 1
    else:
        # Sinon, on dissout tout en une seule AOI pour obtenir une moyenne
        # globale sur l'emprise complete.
        dissolved = gpd.GeoDataFrame(
            {"field_id": ["AOI"], "parcel_number": [1]},
            geometry=[aoi_gdf.geometry.unary_union],
            crs="EPSG:4326",
        )
        aoi_gdf = dissolved

    return aoi_gdf[["field_id", "parcel_number", "geometry"]]


def mask_landsat_l2(image: ee.Image) -> ee.Image:
    # Landsat Collection 2 L2 doit etre converti en reflectance/temperature
    # physiques, puis masque avec les bits QA pour retirer nuages et ombres.
    qa_pixel = image.select("QA_PIXEL")
    cloud_shadow = qa_pixel.bitwiseAnd(1 << 4).eq(0)
    clouds = qa_pixel.bitwiseAnd(1 << 3).eq(0)
    dilated = qa_pixel.bitwiseAnd(1 << 1).eq(0)
    scaled = image.select("SR_B.*").multiply(0.0000275).add(-0.2)
    thermal = image.select("ST_B.*").multiply(0.00341802).add(149.0)
    return image.addBands(scaled, overwrite=True).addBands(thermal, overwrite=True).updateMask(cloud_shadow.And(clouds).And(dilated))


def load_base_collection(
    collection_name: str,
    start_date: str,
    end_date: str,
    aoi_geometry: ee.Geometry,
    cloud_threshold: int,
) -> tuple[ee.ImageCollection, dict]:
    # Chargement de la collection brute puis filtrage commun
    # (periode, emprise, couverture nuageuse).
    config = COLLECTIONS[collection_name]
    collection_id = config["collection_id"]

    if isinstance(collection_id, list):
        collection = ee.ImageCollection(collection_id[0])
        for other_id in collection_id[1:]:
            collection = collection.merge(ee.ImageCollection(other_id))
    else:
        collection = ee.ImageCollection(collection_id)

    collection = (
        collection.filterDate(start_date, end_date)
        .filterBounds(aoi_geometry)
        .filter(ee.Filter.lte(config["cloud_property"], cloud_threshold))
    )

    if collection_name == "Landsat 8-9 Collection 2 L2":
        # Sentinel-2 est deja pret pour nos calculs, mais Landsat demande
        # un pretraitement specifique avant l'extraction des indices.
        collection = collection.map(mask_landsat_l2)

    return collection, config


def add_selected_indices(image: ee.Image, collection_name: str, selected_indices: list[str]) -> ee.Image:
    # Les indices selectionnes sont ajoutes comme bandes derivees pour
    # pouvoir ensuite les reduire/exporter comme n'importe quelle bande.
    band_map = COLLECTIONS[collection_name]["bands"]
    derived = [INDEX_DEFINITIONS[index_name]["fn"](image, band_map) for index_name in selected_indices]
    if not derived:
        return image
    return image.addBands(derived).copyProperties(image, image.propertyNames())


def build_polygon_summary(
    aoi_gdf: gpd.GeoDataFrame,
    collection_name: str,
    start_date: str,
    end_date: str,
    cloud_threshold: int,
    selected_indices: list[str],
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, int]:
    # Fonction coeur: pour chaque image retenue et pour chaque polygone,
    # on calcule la moyenne des indices demandes.
    aoi_fc = gdf_to_ee_feature_collection(aoi_gdf)
    aoi_geometry = aoi_fc.geometry()
    base_collection, config = load_base_collection(
        collection_name=collection_name,
        start_date=start_date,
        end_date=end_date,
        aoi_geometry=aoi_geometry,
        cloud_threshold=cloud_threshold,
    )
    collection = base_collection.map(
        lambda img: add_selected_indices(img, collection_name=collection_name, selected_indices=selected_indices)
    )

    image_count = collection.size().getInfo()
    if image_count == 0:
        raise ValueError("Aucune image trouvée avec les paramètres sélectionnés.")

    image_metadata_df = collection_to_metadata_df(collection, config["cloud_property"])
    aoi_list = aoi_fc.toList(aoi_fc.size())

    def build_feature_list(feature):
        feature = ee.Feature(feature)
        geom = feature.geometry()
        field_id = ee.String(feature.get("field_id"))
        parcel_number = ee.Number(feature.get("parcel_number"))
        polygon_id = field_id.cat(" - parcel ").cat(parcel_number.format("%02d"))

        def build_summary_feature(img):
            img = ee.Image(img)
            # reduceRegion calcule ici une statistique par polygone
            # pour chaque indice ajoute comme bande.
            stats = img.select(selected_indices).reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geom,
                scale=config["scale"],
                maxPixels=1e9,
                tileScale=4,
            )
            return ee.Feature(
                geom,
                {
                    "polygon_id": polygon_id,
                    "field_id": field_id,
                    "parcel_number": parcel_number,
                    "image_id": img.get("system:index"),
                    "image_date": ee.Date(img.get("system:time_start")).format("YYYY-MM-dd"),
                    "annee": ee.Date(img.get("system:time_start")).get("year"),
                    "cloud_percentage": img.get(config["cloud_property"]),
                    "collection_name": collection_name,
                },
            ).setMulti(stats)

        polygon_image_list = collection.filterBounds(geom).toList(collection.filterBounds(geom).size())
        return polygon_image_list.map(build_summary_feature)

    # On obtient une liste de listes (polygones x images), qu'on aplatit
    # ensuite en une seule FeatureCollection tabulaire.
    polygon_summary_lists = aoi_list.map(build_feature_list)
    polygon_summary = ee.FeatureCollection(polygon_summary_lists.flatten())
    polygon_summary_df = ee_feature_collection_to_gdf(polygon_summary)

    if polygon_summary_df.empty:
        raise ValueError("Le résumé par parcelle est vide.")

    polygon_summary_df["image_date"] = pd.to_datetime(polygon_summary_df["image_date"])
    polygon_summary_df = polygon_summary_df.sort_values(["image_date", "field_id", "parcel_number"]).reset_index(drop=True)
    return polygon_summary_df, image_metadata_df, image_count


def get_selected_image(
    aoi_gdf: gpd.GeoDataFrame,
    collection_name: str,
    start_date: str,
    end_date: str,
    cloud_threshold: int,
    selected_indices: list[str],
    image_id: str,
) -> ee.Image:
    # Recharge uniquement l'image choisie pour l'affichage cartographique.
    aoi_geometry = gdf_to_ee_feature_collection(aoi_gdf).geometry()
    base_collection, _ = load_base_collection(
        collection_name=collection_name,
        start_date=start_date,
        end_date=end_date,
        aoi_geometry=aoi_geometry,
        cloud_threshold=cloud_threshold,
    )
    collection = base_collection.map(
        lambda img: add_selected_indices(img, collection_name=collection_name, selected_indices=selected_indices)
    )
    return ee.Image(collection.filter(ee.Filter.eq("system:index", image_id)).first()).clip(aoi_geometry)


def create_map_html(
    aoi_gdf: gpd.GeoDataFrame,
    selected_image: ee.Image,
    selected_polygons_gdf: gpd.GeoDataFrame,
    collection_name: str,
    preview_index: str,
    selected_image_label: str,
    image_cloud_percentage: float | None,
) -> str:
    # Construction de la carte Folium avec:
    # 1) le contour AOI
    # 2) le rendu RGB de l'image
    # 3) l'indice choisi en raster
    # 4) les polygones resumes colores par valeur moyenne
    config = COLLECTIONS[collection_name]
    index_vis = {
        "min": -0.3,
        "max": 1.0,
        "palette": INDEX_DEFINITIONS[preview_index]["palette"],
    }

    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    center = [(miny + maxy) / 2, (minx + maxx) / 2]
    m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron")
    folium.GeoJson(
        data=geodataframe_to_json_str(aoi_gdf),
        name="AOI",
        tooltip=folium.GeoJsonTooltip(fields=["field_id", "parcel_number"], aliases=["Champ", "Parcelle"]),
        style_function=lambda _: {"color": "#ffffff", "weight": 2, "fillOpacity": 0.05},
    ).add_to(m)
    add_ee_layer(m, selected_image, config["rgb_vis"] | {"bands": config["rgb_bands"]}, f"RGB - {selected_image_label}")
    add_ee_layer(m, selected_image.select(preview_index), index_vis, f"{preview_index} - {selected_image_label}")
    if not selected_polygons_gdf.empty:
        tooltip_fields = [preview_index, "field_id", "parcel_number", "image_date"]
        if "polygon_id" in selected_polygons_gdf.columns:
            tooltip_fields.insert(1, "polygon_id")
        folium.GeoJson(
            data=geodataframe_to_json_str(selected_polygons_gdf),
            name=f"Parcelles - {preview_index}",
            style_function=build_polygon_style_function(preview_index),
            tooltip=folium.GeoJsonTooltip(
                fields=tooltip_fields,
                aliases=[field.replace("_", " ").title() for field in tooltip_fields],
            ),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    return m._repr_html_()


def geodataframe_to_geojson_bytes(gdf: gpd.GeoDataFrame) -> bytes:
    # Conversion propre pour export/download; les dates sont transforme es
    # en texte pour eviter des problemes de serialisation JSON.
    export_gdf = gdf.copy()
    for column in export_gdf.columns:
        if column == "geometry":
            continue
        if pd.api.types.is_datetime64_any_dtype(export_gdf[column]):
            export_gdf[column] = export_gdf[column].dt.strftime("%Y-%m-%d")
    return export_gdf.to_json().encode("utf-8")


def geodataframe_to_json_str(gdf: gpd.GeoDataFrame) -> str:
    return geodataframe_to_geojson_bytes(gdf).decode("utf-8")


def prepare_export_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    export_gdf = gdf.copy()
    for column in export_gdf.columns:
        if column == "geometry":
            continue
        if pd.api.types.is_datetime64_any_dtype(export_gdf[column]):
            export_gdf[column] = export_gdf[column].dt.strftime("%Y-%m-%d")
    return export_gdf


def geodataframe_to_zipped_shapefile(gdf: gpd.GeoDataFrame) -> bytes:
    # Un shapefile etant compose de plusieurs fichiers, on l'ecrit dans un
    # dossier temporaire puis on retourne un ZIP telechargeable.
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        shp_path = tmp_path / "polygon_summary_df.shp"
        export_gdf = prepare_export_gdf(gdf)
        export_gdf.to_file(shp_path)

        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in tmp_path.glob("polygon_summary_df.*"):
                zf.write(file, arcname=file.name)
        buffer.seek(0)
        return buffer.getvalue()


def write_geojson_to_directory(gdf: gpd.GeoDataFrame, export_dir: str | Path) -> Path:
    export_path = Path(export_dir).expanduser().resolve()
    export_path.mkdir(parents=True, exist_ok=True)
    geojson_path = export_path / "polygon_summary_df.geojson"
    geojson_path.write_bytes(geodataframe_to_geojson_bytes(gdf))
    return geojson_path


def write_shapefile_to_directory(gdf: gpd.GeoDataFrame, export_dir: str | Path) -> Path:
    export_path = Path(export_dir).expanduser().resolve()
    export_path.mkdir(parents=True, exist_ok=True)
    shp_path = export_path / "polygon_summary_df.shp"
    export_gdf = prepare_export_gdf(gdf)
    export_gdf.to_file(shp_path)
    return shp_path


# Interface Streamlit: definition des controles utilisateur et affichage
# des resultats de l'extraction.
st.title("Extraction d'indices satellitaires")
st.caption("Application Streamlit pour extraire des indices GEE en moyenne par parcelle ou sur l'AOI dissoute.")

with st.sidebar:
    st.header("Paramètres")
    ee_project = st.text_input("Projet Google Earth Engine", value=EE_PROJECT_DEFAULT)
    uploaded_file = st.file_uploader(
        "AOI à charger",
        type=["zip", "geojson", "json", "shp", "gpkg"],
        help="Chargez un GeoJSON, un GeoPackage, un shapefile ou un ZIP contenant un shapefile.",
    )
    use_parcels = st.checkbox(
        "Conserver les parcelles",
        value=True,
        help="Si désactivé, toutes les géométries sont fusionnées en une seule AOI.",
    )
    collection_name = st.selectbox("Collection d'images", list(COLLECTIONS))
    supported_indices = get_supported_indices(collection_name)
    st.markdown("**Indices à extraire**")
    default_indices = set(supported_indices[: min(3, len(supported_indices))])
    selected_indices = []
    for index_name in supported_indices:
        checked = st.checkbox(
            index_name,
            value=index_name in default_indices,
            key=f"index_{collection_name}_{index_name}",
        )
        if checked:
            selected_indices.append(index_name)
    cloud_threshold = st.slider("Couverture nuageuse maximale (%)", min_value=0, max_value=100, value=10)

    default_start = pd.Timestamp("2024-01-01").date()
    default_end = pd.Timestamp.today().date()
    start_date = st.date_input("Date de début", value=default_start)
    end_date = st.date_input("Date de fin", value=default_end)
    export_directory = st.text_input(
        "Dossier d'export local",
        value=str(Path.cwd()),
        help="Chemin local où enregistrer directement le GeoJSON ou le Shapefile depuis l'application.",
    )
    run_extraction = st.button("Lancer l'extraction", type="primary")


if not uploaded_file:
    st.info("Chargez une couche AOI pour démarrer.")
elif not selected_indices:
    st.warning("Sélectionnez au moins un indice.")
elif start_date > end_date:
    st.error("La date de début doit être antérieure ou égale à la date de fin.")
else:
    if run_extraction:
        try:
            # Cette section lance toute la chaine de traitement:
            # authentification GEE, lecture de l'AOI, preparation des
            # polygones, puis extraction des indices par image/parcelle.
            initialize_earth_engine(ee_project)
            raw_gdf = read_uploaded_vector(uploaded_file)
            aoi_gdf = prepare_aoi_gdf(raw_gdf, use_parcels=use_parcels)

            with st.spinner("Extraction en cours depuis Google Earth Engine..."):
                polygon_summary_df, image_metadata_df, image_count = build_polygon_summary(
                    aoi_gdf=aoi_gdf,
                    collection_name=collection_name,
                    start_date=str(start_date),
                    end_date=str(end_date),
                    cloud_threshold=cloud_threshold,
                    selected_indices=selected_indices,
                )

            st.session_state["extraction_results"] = {
                # Les resultats sont conserves en session pour eviter
                # de recalculer a chaque interaction dans l'interface.
                "aoi_gdf": aoi_gdf,
                "polygon_summary_df": polygon_summary_df,
                "image_metadata_df": image_metadata_df,
                "image_count": image_count,
                "collection_name": collection_name,
                "start_date": str(start_date),
                "end_date": str(end_date),
                "cloud_threshold": cloud_threshold,
                "selected_indices": selected_indices,
            }
        except Exception as exc:
            st.error(str(exc))

    results = st.session_state.get("extraction_results")
    if not results:
        st.info("Les paramètres sont prêts. Cliquez sur `Lancer l'extraction`.")
    else:
        aoi_gdf = results["aoi_gdf"]
        polygon_summary_df = results["polygon_summary_df"]
        image_metadata_df = results["image_metadata_df"]
        image_count = results["image_count"]
        selected_indices = results["selected_indices"]
        collection_name = results["collection_name"]

        if image_metadata_df.empty:
            st.error("Aucune métadonnée d'image n'a été retournée.")
            st.stop()

        st.subheader("Affichage cartographique")
        map_col, info_col = st.columns([3, 1])

        # On prepare un libelle lisible pour la liste d'images disponible.
        image_options = image_metadata_df.copy()
        image_options["cloud_label"] = image_options["cloud_percentage"].apply(
            lambda value: "NA" if pd.isna(value) else f"{value:.2f}%"
        )
        image_options["image_label"] = image_options.apply(
            lambda row: f"{row['image_date'].strftime('%Y-%m-%d')} | {row['image_id']} | nuages {row['cloud_label']}",
            axis=1,
        )
        selected_image_label = map_col.selectbox(
            "Image à afficher",
            image_options["image_label"].tolist(),
        )
        selected_image_row = image_options.loc[image_options["image_label"] == selected_image_label].iloc[0]
        selected_map_index = info_col.selectbox("Indice affiché", selected_indices)

        # Sous-ensemble du resume correspondant uniquement a l'image affichee.
        selected_polygons_gdf = polygon_summary_df.loc[
            polygon_summary_df["image_id"] == selected_image_row["image_id"]
        ].copy()
        selected_image = get_selected_image(
            aoi_gdf=aoi_gdf,
            collection_name=collection_name,
            start_date=results["start_date"],
            end_date=results["end_date"],
            cloud_threshold=results["cloud_threshold"],
            selected_indices=selected_indices,
            image_id=selected_image_row["image_id"],
        )
        map_html = create_map_html(
            aoi_gdf=aoi_gdf,
            selected_image=selected_image,
            selected_polygons_gdf=selected_polygons_gdf,
            collection_name=collection_name,
            preview_index=selected_map_index,
            selected_image_label=selected_image_row["image_date"].strftime("%Y-%m-%d"),
            image_cloud_percentage=selected_image_row["cloud_percentage"],
        )

        # Indicateurs rapides pour controler si le resultat semble coherent.
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Images trouvées", image_count)
        col2.metric("Lignes du résumé", len(polygon_summary_df))
        col3.metric("Polygones", aoi_gdf.shape[0])
        col4.metric("Parcelles image affichée", len(selected_polygons_gdf))

        with info_col:
            st.markdown("**Résumé image**")
            st.write(f"Date: `{selected_image_row['image_date'].strftime('%Y-%m-%d')}`")
            st.write(f"ID: `{selected_image_row['image_id']}`")
            st.write(f"Nuages: `{selected_image_row['cloud_label']}`")
            st.write(f"Collection: `{collection_name}`")
            st.write(f"Échelle: `{COLLECTIONS[collection_name]['scale']} m`")

        with map_col:
            components.html(map_html, height=700)

        st.subheader("Aperçu de polygon_summary_df")
        st.dataframe(polygon_summary_df.drop(columns="geometry"), use_container_width=True)

        st.markdown("**Enregistrer sur disque**")
        export_col1, export_col2 = st.columns(2)

        if export_col1.button("Enregistrer le GeoJSON", use_container_width=True):
            try:
                geojson_path = write_geojson_to_directory(polygon_summary_df, export_directory)
                st.success(f"GeoJSON enregistré dans `{geojson_path}`")
            except Exception as exc:
                st.error(f"Échec de l'enregistrement GeoJSON: {exc}")

        if export_col2.button("Enregistrer le Shapefile", use_container_width=True):
            try:
                shp_path = write_shapefile_to_directory(polygon_summary_df, export_directory)
                st.success(f"Shapefile enregistré dans `{shp_path}`")
            except Exception as exc:
                st.error(f"Échec de l'enregistrement Shapefile: {exc}")

# Trabzon Arsa Değeri Tahmini ve Karar Destek Sistemi
### Machine-Learning Land Valuation and Decision Support System for Trabzon

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

**Course:** CME434 Geographic Information Systems, Karabük University
**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**

| Group member | Student number |
|---|---|
| Sena Öz | 2210213019 |
| Sudenas Baran | 2210213021 |
| Zeynep Selin Kaya | 2210213060 |

**Hosted system:** https://<app-adresi>.streamlit.app

### Contributions

| Member | Role | Main work |
|---|---|---|
| Sena Öz | Data & GIS | listing data and cleaning, Google Earth Engine and OpenStreetMap layers, feature extraction, Moran's I / LISA, QGIS project |
| Sudenas Baran | Model | data dictionary, Random Forest / XGBoost / LightGBM, spatial block cross-validation, SHAP, 30 m value map and price index |
| Zeynep Selin Kaya | Application & publishing | Streamlit web application, data upload and retraining, presentation, GitHub, deployment, Zenodo |

All three members collected the listings and wrote their own parts of the report.

---

## What it does

Land prices (TL/m²) of 572 cleaned *Satılık Arsa* listings in Ortahisar, Akçaabat and Yomra (Trabzon) are
explained with 26 features (listing details, Google Earth Engine remote sensing, OpenStreetMap accessibility).
Three machine-learning models are tuned and compared with **spatial block cross-validation**, the best one is
explained with **SHAP**, and land value is mapped on a **30 m grid** over the whole study area (890 148 cells).
A Streamlit web GIS lets buyers, appraisers, municipalities and planners use the results.

## Results (model v1, spatial 2 km block CV, 5 folds)

| Model | R² (log) | R² (TL/m²) | RMSE (TL/m²) | MAE (TL/m²) | Median abs. error |
|---|---|---|---|---|---|
| **XGBoost** (selected) | **0.645** | 0.266 | 15 281 | 4 721 | 38 % |
| Random Forest | 0.642 | 0.274 | 15 195 | 4 602 | 36 % |
| LightGBM | 0.639 | 0.280 | 15 140 | 4 705 | 39 % |

Selected parameters: `n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7`.
Global Moran's I of log(TL/m²) = **0.53** (p = 0.001, KNN k = 8). Most important features (SHAP): parcel size,
night lights, slope, distance to school, distance to hospital, elevation, distance to main road.
The TL-scale R² is low because a few extreme listings (up to 315 000 TL/m²) dominate the squared error.

## Web application

| Page | Function |
|---|---|
| Değer haritası | click any location → predicted TL/m², price index and nearest listings |
| Adil fiyat kontrolü | asking price vs. predicted value → underpriced / fair / overpriced (±15 %) |
| İlan arama | budget, area and imar filters; best-value listings on the map |
| Filtrele | listings and predictions by imar group and value class |
| Senaryolar | add a metro station / park / school / hospital / road, or change emsal → change in value |
| Fiyat endeksi | 30 m price index map (study-area median = 100) and mahalle table |
| Veri yükle / model güncelle | upload listings or feature data (CSV / GeoJSON template, validation), retrain, new maps, accuracy before/after with model version and date |
| İndir | predictions (CSV, GeoJSON), value and index rasters (GeoTIFF), model tables |

**Standalone backend:** the model, all feature layers (rasters and vectors) and all processing (upload,
retraining, prediction, map generation) are in this repository and run on the app's own Python backend.
No Google Earth Engine, Google Maps or other external API is called while the application runs.
The OpenStreetMap basemap is optional (sidebar switch); the system works without it.

## Repository layout

```
config.py                 project title, members, supervisor
app/app.py                Streamlit web GIS
src/osm_layers.py         download OSM layers once      → data/layers/osm.gpkg
src/gee_export.py         export GEE rasters once       → data/layers/rasters/*.tif
src/gee_worldcover.py     ESA WorldCover 10 m → 30 m land cover and built-up share
src/features.py           ALL features for any location (training, grid, app)
src/build_dataset.py      join features, value_points.*, regression_dataset.csv, Moran's I, LISA
src/train.py              RF / XGBoost / LightGBM, tuning, spatial CV, SHAP, model registry
src/predict_grid.py       30 m prediction, price index, listing evaluation
src/make_data_dictionary.py
notebooks/01…05           executed notebooks for every step
qgis/                     styled QGIS project (trabzon_arsa_degeri.qgz) and its PyQGIS builder
data/processed/           value_points.gpkg/.shp/.geojson/.csv, regression_dataset.csv, data_dictionary.md
outputs/                  maps (GeoTIFF/PNG), figures, tables
models/                   trained models + registry.json (version, date, accuracy)
```

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate      # Python 3.12
pip install -r requirements.txt
# optional, the layers are already in data/layers/:
python src/osm_layers.py
earthengine authenticate && python src/gee_export.py --project <gee-project> && python src/gee_worldcover.py <gee-project>
python src/features.py            # 100 m focal rasters + road density
python src/build_dataset.py       # dataset, Moran's I, LISA
python src/make_data_dictionary.py
python src/train.py               # models, CV, SHAP → models/model_vN.joblib
python src/predict_grid.py        # 30 m land value and index maps
streamlit run app/app.py
```

## Data and privacy

Listings were collected from Emlakjet and Hepsiemlak on 9 December 2026. Only the variables the model needs
are published (coordinates, price, m², imar, date and derived features). **İlan No, URLs and ada/parsel
numbers are not in this repository**; they are in the private appendix of the report (`id` links the two).
Remote sensing: Sentinel-2 SR Harmonized, Copernicus DEM GLO-30, NOAA VIIRS DNB, ESA WorldCover v200,
JRC GHSL (via Google Earth Engine). Vector data © OpenStreetMap contributors (ODbL).
See `data/processed/data_dictionary.md` for the source, date and resolution of every column.

## Citation

Öz S., Baran S., Kaya Z. S. (2026). *Machine-Learning Land Valuation and Decision Support System for Trabzon.*
CME434 Geographic Information Systems, Karabük University. Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab.
Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX

"""Trabzon Land Value Decision Support System — Streamlit web GIS application.

All processing runs on this backend (stored rasters, OSM layers, trained model).
No third-party API or data service is called. The online basemap is optional.
Two pages (map + tools / about), Turkish and English interface.
Run:  streamlit run app/app.py
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from branca.colormap import LinearColormap
from folium.raster_layers import ImageOverlay
from shapely.geometry import Point
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
import features as F  # noqa: E402
import predict_grid as P  # noqa: E402
import train as T  # noqa: E402

MAPS = ROOT / "outputs" / "maps"
STATIC = Path(__file__).resolve().parent / "static"
STATIC.mkdir(exist_ok=True)
FIGS = ROOT / "outputs" / "figures"
UPLOADS = ROOT / "data" / "uploads"
CENTER = [40.97, 39.70]
# map colours: Black Sea blue (cheap) -> tea green -> yellow -> çay red (expensive)
VALUE_RAMP = ["#2b83ba", "#3fb6c9", "#6fd18c", "#d7ee5a", "#fdd33c", "#fb8a2c", "#e8402a", "#b3122e"]
INDEX_RAMP = [(0.0, "#2b83ba"), (0.20, "#5cc6d0"), (1 / 3, "#fff3a0"), (0.55, "#fdae3c"), (0.75, "#ec4a2b"),
              (1.0, "#a5102e")]
INDEX_BINS = [25, 65, 100, 160, 250]  # mid-points of <50, 50-80, 80-120, 120-200, >200 on the 0-300 scale
CLASS_COLORS = {}  # filled in after the colour maps are built
FAIR_COLORS = {"Ucuz (değerinin altında)": "#156b45", "Makul": "#4f6b76", "Pahalı (değerinin üstünde)": "#b8332d"}
SCENARIO_LAYERS = {"Yeni metro / raylı sistem durağı": "dist_transit", "Yeni park": "dist_park",
                   "Yeni okul": "dist_school", "Yeni hastane": "dist_hospital", "Yeni ana yol bağlantısı": "dist_main_road"}
UPLOAD_LAYERS = {"Toplu taşıma durağı": "toplu_tasima", "Okul": "okullar", "Hastane": "hastaneler",
                 "Park": "parklar", "Market / AVM": "carsi_market", "Ana yol": "ana_yollar", "Üniversite": "universite"}
from matplotlib.colors import LinearSegmentedColormap, to_hex  # noqa: E402

VALUE_CMAP = LinearSegmentedColormap.from_list("trabzon_value", VALUE_RAMP)
INDEX_CMAP = LinearSegmentedColormap.from_list("trabzon_index", INDEX_RAMP)
VALUE_COLORS = [to_hex(VALUE_CMAP(x)) for x in (0.1, 0.3, 0.5, 0.7, 0.9)]
INDEX_COLORS = [to_hex(INDEX_CMAP(v / 300)) for v in INDEX_BINS]
CLASS_COLORS.update(dict(zip(P.INDEX_LABELS, INDEX_COLORS)))
ROLES = [("Veri ve CBS", "Data & GIS",
          "İlan verisi ve temizleme, Google Earth Engine ve OpenStreetMap katmanları, öznitelik çıkarımı, "
          "Moran's I / LISA, QGIS projesi",
          "Listing data and cleaning, Google Earth Engine and OpenStreetMap layers, feature extraction, "
          "Moran's I / LISA, QGIS project"),
         ("Model", "Model",
          "Veri sözlüğü, Random Forest / XGBoost / LightGBM, mekânsal blok çapraz doğrulama, SHAP, "
          "30 m değer haritası ve fiyat endeksi",
          "Data dictionary, Random Forest / XGBoost / LightGBM, spatial block cross-validation, SHAP, "
          "30 m value map and price index"),
         ("Uygulama ve yayın", "Application & publishing",
          "Streamlit web uygulaması, veri yükleme ve yeniden eğitme, sunum, GitHub, yayına alma, Zenodo",
          "Streamlit web application, data upload and retraining, presentation, GitHub, deployment, Zenodo")]

st.set_page_config(page_title="Trabzon Arsa Değeri KDS", page_icon=str(Path(__file__).resolve().parent / "assets" / "cay_bardagi.png"), layout="wide",
                   initial_sidebar_state="collapsed")


# ----------------------------------------------------------------------------- language
ASSETS = Path(__file__).resolve().parent / "assets"


@st.cache_data
def img(name: str) -> str:
    import base64
    f = ASSETS / name
    mime = "image/png" if f.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode() if f.exists() else ""


def lang() -> str:
    return st.session_state.get("lang") or "tr"


def tx(tr: str, en: str) -> str:
    """Pick the Turkish or the English text for the current language."""
    return en if lang() == "en" else tr


# data values are stored in Turkish; this table shows them in English
_EN = {"Konut": "Residential", "Villa": "Villa", "Ticari": "Commercial", "Ticari+Konut": "Commercial + residential",
       "Turizm": "Tourism", "Sanayi/Depo": "Industrial / storage", "Tarla/Arazi": "Field / land",
       "Bağ-Bahçe": "Orchard / garden", "Diğer": "Other",
       "Müstakil Tapulu": "Sole title deed", "Hisseli Tapu": "Shared title deed", "Bilinmiyor": "Unknown",
       "Ucuz (değerinin altında)": "Underpriced", "Makul": "Fair price", "Pahalı (değerinin üstünde)": "Overpriced",
       "mekânsal CV (ilan görülmeden)": "spatial CV (listing unseen)", "nihai model": "final model",
       **dict(zip(P.INDEX_LABELS, ["Very low (<50)", "Low (50–80)", "Medium (80–120)", "High (120–200)",
                                   "Very high (>200)"])),
       **dict(zip(SCENARIO_LAYERS, ["New metro / rail station", "New park", "New school", "New hospital",
                                    "New main road link"])),
       **dict(zip(UPLOAD_LAYERS, ["Public transport stop", "School", "Hospital", "Park", "Market / mall",
                                  "Main road", "University"]))}


def dv(v):
    """Display a (Turkish) data value in the current language."""
    return _EN.get(v, v) if lang() == "en" and isinstance(v, str) else v


COLS = {"id": ("id", "id"), "ilce": ("İlçe", "District"), "mahalle": ("Mahalle", "Neighbourhood"),
        "imar_grup": ("İmar", "Zoning"), "imar_durumu": ("İmar durumu", "Zoning (listing)"),
        "m2": ("m²", "m²"), "fiyat_tl": ("Fiyat (TL)", "Price (TL)"), "unit_tl_m2": ("İlan TL/m²", "Asking TL/m²"),
        "tahmin_tl_m2": ("Tahmin TL/m²", "Predicted TL/m²"), "degerlendirme": ("Değerlendirme", "Assessment"),
        "fiyat_orani": ("İstenen / tahmin", "Asking / predicted"), "deger_sinifi": ("Değer sınıfı", "Value class"),
        "ilan_tarihi": ("İlan tarihi", "Listing date"), "tapu_durumu": ("Tapu", "Title deed"),
        "once": ("Önce TL/m²", "Before TL/m²"), "sonra": ("Sonra TL/m²", "After TL/m²"),
        "degisim_%": ("Değişim %", "Change %"), "ilan": ("İlan sayısı", "Listings"),
        "medyan_ilan_tl_m2": ("Medyan ilan TL/m²", "Median asking TL/m²"),
        "medyan_tahmin_tl_m2": ("Medyan tahmin TL/m²", "Median predicted TL/m²"), "endeks": ("Endeks", "Index"),
        "emsal": ("Emsal", "FAR (emsal)"), "toplam_tl": ("Toplam (TL)", "Total (TL)")}
INT_COLS = {"m2", "fiyat_tl", "unit_tl_m2", "tahmin_tl_m2", "once", "sonra", "medyan_ilan_tl_m2",
            "medyan_tahmin_tl_m2", "endeks", "toplam_tl"}
CAT_COLS = {"imar_grup", "degerlendirme", "deger_sinifi", "tapu_durumu"}


def col(c: str) -> str:
    return COLS[c][lang() == "en"] if c in COLS else c


def show_df(df: pd.DataFrame, index=False):
    """Dataframe with translated headers/categories and thousands-separated whole numbers."""
    d = df.copy()
    for c in d.columns:
        if c in CAT_COLS:
            d[c] = d[c].map(dv)
    cfg = {col(c): st.column_config.NumberColumn(format="localized", step=1) for c in d.columns if c in INT_COLS}
    st.dataframe(d.rename(columns=col), width="stretch", hide_index=not index, column_config=cfg)


# ----------------------------------------------------------------------------- style
st.markdown("""<style>
:root { --sea:#08415f; --blue:#0a6fa8; --tea:#0b7a45; --leaf:#12a05c; --cay:#c2541c; --coral:#e8663f;
  --ink:#10303b; --muted:#45656f; --line:#cfe6dc; --bg:#f3faf6; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display:none; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.1rem !important; max-width: 1440px; }
.stApp { background: radial-gradient(1200px 500px at 100% -10%, #dff1fb 0%, transparent 60%),
                     radial-gradient(900px 500px at -10% 110%, #dcf5e6 0%, transparent 60%), var(--bg); }
.stMarkdown p, .stMarkdown li { line-height: 1.6; }
h1, h2, h3, h4 { color: var(--sea) !important; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
[data-testid="stWidgetLabel"] p { font-weight: 700; color: #234652; }
.stButton button, .stDownloadButton button { border-radius: 999px !important; font-weight: 700; }
iframe { border-radius: 18px; box-shadow: 0 6px 22px rgba(8,65,95,.12); }

/* pill groups: filled, vivid selection */
[class*="st-key-"] button[aria-checked="true"] { background: var(--tea) !important; border-color: var(--tea) !important; }
[class*="st-key-"] button[aria-checked="true"] p, [class*="st-key-"] button[aria-checked="true"] span { color: #fff !important; }
[class*="st-key-"] button[data-variant="segmented_control"] { background: #fff; }
[class*="st-key-"] button[data-variant="segmented_control"] p { font-weight: 600; }

.brand { display:flex; align-items:center; gap:16px; }
.brand img { height: 76px; filter: drop-shadow(0 5px 8px rgba(194,84,28,.28)); }
.brand-title { font-family:Outfit,sans-serif; font-weight:800; font-size:2.1rem; color:var(--sea); line-height:1.05;
  letter-spacing:-.5px; }
.brand-sub { font-size:.98rem; color:var(--muted); margin-top:4px; }
.st-key-topbar { margin-bottom: 10px; }
.st-key-page button[aria-checked="true"] { background: var(--blue) !important; border-color: var(--blue) !important; }
.st-key-lang [role="radiogroup"] { justify-content: flex-end; }
.st-key-lang button[aria-checked="true"] { background: var(--sea) !important; border-color: var(--sea) !important; }

.hero-line { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin:4px 0 8px; }
.hero-title { font-family:Outfit,sans-serif; font-weight:800; font-size:1.5rem; line-height:1.2; color:var(--sea); }
.hero-title em { font-style:normal; color: var(--cay); }
.hero-sub { color:#2f5562; font-size:.95rem; margin-top:2px; }

.tea { margin:10px 0 4px; padding:6px 16px 6px 8px; border-radius:999px; display:inline-flex; gap:10px; align-items:center;
  background:linear-gradient(90deg,#fff1e6,#fde3d3); border:1px solid #f6c7a8; color:#6b2c0d; font-size:.92rem; }
.tea img { height:34px; }
.tea b { color: var(--cay); }

[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-top:4px solid var(--leaf);
  border-radius:16px; padding:10px 14px; box-shadow:0 4px 14px rgba(8,65,95,.07); }
[data-testid="stMetricLabel"] p { font-weight:700; color:var(--muted); font-size:.86rem; }
[data-testid="stMetricValue"] { color: var(--sea); font-weight: 800; font-size: 1.35rem !important; }
.result-line { font-size:.95rem; color:#234652; margin:2px 0 8px; }
.result-line b { color: var(--cay); }
.kv { display:flex; justify-content:space-between; font-size:.93rem; color:#234652; padding: 3px 0; }
.kv b { color: var(--sea); }
.legend { font-size:.9rem; color:#234652; margin:6px 0 2px; display:flex; flex-wrap:wrap; align-items:center; }
.legend b { font-weight:700; margin-right:6px; }
.ramp { display:inline-flex; height:12px; width:280px; border-radius:6px; overflow:hidden; margin:0 8px; }
.ramp span { flex:1; }
.legend i { display:inline-block; width:12px; height:12px; border-radius:50%; border:1.5px solid var(--sea);
  margin:0 5px -1px 14px; }
.tool-head { margin:4px 0 10px; padding:10px 16px; border-radius:16px; background:#fff; border:1px solid var(--line);
  border-left:6px solid var(--blue); }
.tool-head b { font-family:Outfit,sans-serif; font-size:1.1rem; color:var(--sea); }
.tool-head div { color:var(--muted); font-size:.9rem; margin-top:2px; }

.section { margin:8px 0 6px; }
.section-kicker { color:var(--tea); font-weight:800; letter-spacing:1.2px; font-size:.86rem; text-transform:uppercase; }
.section-title { font-family:Outfit,sans-serif; font-weight:800; font-size:1.6rem; color:var(--sea); line-height:1.2; }
.section-sub { color:var(--muted); margin-top:2px; }
.about-hero { display:flex; gap:28px; align-items:center; background:#fff; border:1px solid var(--line); border-radius:22px;
  padding:18px 22px; box-shadow:0 6px 22px rgba(8,65,95,.08); margin-bottom:6px; }
.about-hero img { width:230px; border-radius:16px; flex:none; }
.card { background:#fff; border:1px solid var(--line); border-radius:18px; padding:14px 18px;
  box-shadow:0 4px 14px rgba(8,65,95,.06); height:100%; }
.member { font-family:Outfit,sans-serif; font-weight:800; font-size:1.05rem; color:var(--sea); }
.role { display:inline-block; margin:4px 0 8px; padding:3px 11px; border-radius:999px; background:#dcf3e6;
  color:var(--tea); font-weight:800; font-size:.86rem; }
.note { padding:12px 16px; border-radius:16px; background:#e3f2fb; border:1px solid #bfe0f2; color:#11405a; font-size:.92rem; }
.result { padding:11px 16px; border-radius:14px; color:#fff; font-size:1rem; margin:8px 0; }
.footer { margin-top:24px; padding:14px 0 6px; border-top:1px solid var(--line); color:var(--muted); font-size:.88rem; line-height:1.55; }
.footer b { color:var(--sea); }
.foot-disc { margin-bottom:6px; font-style:italic; }
.foot-main { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
.footer img { height:38px; vertical-align:middle; margin-left:6px; }
@media (max-width: 640px) {
  .st-key-homecols [data-testid="stHorizontalBlock"] { flex-direction: column-reverse; }
  .about-hero { flex-direction: column; } .about-hero img { width: 100%; } }
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_resource
def model_and_meta():
    return T.load_current()


@st.cache_data
def registry():
    return T.registry()


@st.cache_data
def listings(version: str) -> pd.DataFrame:
    return pd.read_csv(MAPS / f"listings_predicted_{version}.csv")


@st.cache_data
def overlay(version: str) -> dict:
    return json.loads((MAPS / f"overlay_{version}.json").read_text(encoding="utf-8"))


@st.cache_data
def model_comparison(version: str) -> pd.DataFrame | None:
    p = ROOT / "outputs" / "tables" / f"model_comparison_{version}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, encoding="utf-8-sig")
    return pd.DataFrame({"Model": d["model"], "R² log": d["R2_log"].round(3), "R² TL": d["R2_TL"].round(3),
                         "RMSE": d["RMSE_TL"].round(0).astype(int), "MAE": d["MAE_TL"].round(0).astype(int),
                         tx("Medyan %hata", "Median % error"): d["MAPE_%"].round(0).astype(int)})


@st.cache_data
def districts_geojson() -> str:
    return gpd.read_file(F.OSM, layer="ilceler").to_crs(4326).to_json()


@st.cache_resource
def districts_4326():
    return gpd.read_file(F.OSM, layer="ilceler").to_crs(4326)


def refresh_all():
    st.cache_data.clear()
    st.cache_resource.clear()
    F.clear_caches()


# ----------------------------------------------------------------------------- map helpers
def base_map(basemap: bool, zoom=11, location=None):
    m = folium.Map(location=location or CENTER, zoom_start=zoom, tiles=None, control_scale=True)
    if basemap:
        folium.TileLayer("OpenStreetMap", name=tx("Altlık harita (çevrimiçi)", "Basemap (online)")).add_to(m)
    folium.GeoJson(districts_geojson(), name=tx("İlçe sınırları", "District boundaries"),
                   style_function=lambda _: {"color": "#08415f", "weight": 2, "opacity": .9, "fillOpacity": 0}).add_to(m)
    if location is None:
        m.fit_bounds([[40.80, 39.43], [41.11, 39.94]])  # Akçaabat + Ortahisar + Yomra
    return m


@st.cache_data(show_spinner=False)
def themed_png(version: str, kind: str, mtime: float) -> str:
    """Re-colour the stored GeoTIFF with the app palette. Written to app/static (git-ignored), which Streamlit
    serves at /app/static/..., so the map links to the PNG instead of embedding it."""
    import rasterio
    out = STATIC / f"{kind}_{version}_{int(mtime)}_theme.png"
    if out.exists():
        return out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(MAPS / f"{kind}_{version}.tif") as r:
        arr = r.read(1).astype("float32")
        prof = r.profile
        if r.nodata is not None:
            arr[arr == r.nodata] = np.nan
    if kind == "value":
        P.make_png(arr, prof, out, VALUE_CMAP, log=True)
    else:
        P.make_png(arr, prof, out, INDEX_CMAP, vmin=0, vmax=300)
    return out.name


def add_overlay(m, version, kind="value", show=True):
    ov = overlay(version)
    tif = MAPS / f"{kind}_{version}.tif"
    name = tx("Tahmini değer (TL/m²)", "Estimated value (TL/m²)") if kind == "value" else \
        tx("Fiyat endeksi (medyan=100)", "Price index (median=100)")
    if tif.exists():
        lay = ImageOverlay(np.zeros((1, 1, 4)), bounds=ov["bounds"], name=name, opacity=0.85, show=show)
        lay.url = "/app/static/" + themed_png(version, kind, tif.stat().st_mtime)  # linked, not embedded
    else:
        lay = ImageOverlay(str(MAPS / f"{kind}_{version}.png"), bounds=ov["bounds"], name=name, opacity=0.85, show=show)
    lay.add_to(m)


def legend(colors: dict, title: str):
    items = "".join(f'<i style="background:{c}"></i>{dv(k)}' for k, c in colors.items())
    st.markdown(f'<div class="legend"><b>{title}:</b>{items}</div>', unsafe_allow_html=True)


def overlay_legend(version, kind="value"):
    """Continuous ramp with its end values, matching the re-coloured raster."""
    if kind == "value":
        lo, hi = overlay(version)["vmin"], overlay(version)["vmax"]
        stops = [to_hex(VALUE_CMAP(x)) for x in np.linspace(0, 1, 12)]
        left, right, title = f"{lo:,.0f}", f"{hi:,.0f} TL/m²", tx("Tahmini arsa değeri", "Estimated land value")
    else:
        stops = [to_hex(INDEX_CMAP(x)) for x in np.linspace(0, 1, 12)]
        left, right, title = "0", "300+", tx("Fiyat endeksi (100 = bölge ortası)", "Price index (100 = median)")
    ramp = "".join(f'<span style="background:{c}"></span>' for c in stops)
    st.markdown(f'<div class="legend"><b>{title}</b>{left}<span class="ramp">{ramp}</span>{right}</div>',
                unsafe_allow_html=True)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return "—" if pd.isna(v) else f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}"
    return dv(v)


@st.cache_data(show_spinner=False, max_entries=64)
def points_geojson(df: pd.DataFrame, color_col: str, colors: dict, popup_cols: tuple, neutral: bool, lang_code: str):
    """Listings as a GeoJSON FeatureCollection with the popup HTML pre-built (cached per data and language)."""
    feats = []
    for r in df.itertuples(index=False):
        d = r._asdict()
        html = "<br>".join(f"<b>{col(c)}</b>: {fmt(d[c])}" for c in popup_cols if c in d)
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [d["longitude"], d["latitude"]]},
                      "properties": {"p": html, "t": f"id {d['id']}",
                                     "c": "#ffffff" if neutral else colors.get(d[color_col], "#888")}})
    return {"type": "FeatureCollection", "features": feats}


def add_points(m, df, color_col, colors, name, popup_cols, neutral=False):
    """All listings as one GeoJSON layer (one object for Leaflet instead of one marker per listing)."""
    fc = points_geojson(df, color_col, colors, tuple(popup_cols), neutral, lang())
    folium.GeoJson(
        fc, name=name,
        marker=folium.CircleMarker(radius=3.2 if neutral else 5, weight=.9 if neutral else .6, color="#0b3a52",
                                   fill=True, fill_opacity=0.85 if neutral else 0.9),
        style_function=lambda f: {"fillColor": f["properties"]["c"]},
        popup=folium.GeoJsonPopup(fields=["p"], labels=False, max_width=320),
        tooltip=folium.GeoJsonTooltip(fields=["t"], labels=False)).add_to(m)


def predict_at(lat, lon, imar="Konut", m2=500.0, emsal=np.nan, gabari=np.nan, tapu="Müstakil Tapulu",
               extra=None):
    x, y = F.lonlat_to_xy(lon, lat)
    df = pd.DataFrame({"x": x, "y": y, "imar_grup": imar, "m2": m2, "kaks_emsal": emsal,
                       "gabari": gabari, "tapu_durumu": tapu})
    feats = F.compute_features(df, extra_points=extra)
    model, meta = model_and_meta()
    return float(T.predict(feats, model, meta)[0]), feats.iloc[0]


def in_study_area(lat, lon) -> bool:
    return bool(districts_4326().contains(Point(lon, lat)).any())


def outside_msg():
    st.error(tx("Seçilen nokta çalışma alanının (Ortahisar, Akçaabat, Yomra) dışında.",
                "The selected point is outside the study area (Ortahisar, Akçaabat, Yomra)."))


def listing_label(L):
    """'id 3 · Geçit · Tarla/Arazi · 1,423 m² · 8,000,000 TL' for select boxes."""
    lab = {r.id: f"id {r.id} · {r.mahalle} · {dv(r.imar_grup)} · {r.m2:,.0f} m² · {r.fiyat_tl:,.0f} TL"
           for r in L.itertuples()}
    return lambda i: lab.get(i, str(i))


def fair_label(asking_unit, predicted_unit):
    ratio = asking_unit / predicted_unit
    if ratio < 1 - C.FAIR_PRICE_BAND:
        return "Ucuz (değerinin altında)", ratio
    if ratio > 1 + C.FAIR_PRICE_BAND:
        return "Pahalı (değerinin üstünde)", ratio
    return "Makul", ratio


def tool_head(title: str, sub: str):
    st.markdown(f'<div class="tool-head"><b>{title}</b><div>{sub}</div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- top bar
def topbar() -> str:
    with st.container(key="topbar"):
        c1, c2, c3 = st.columns([4.4, 4.2, 1.4], vertical_alignment="center")
        c1.markdown(f"""<div class="brand"><img src="{img('cay_bardagi.png')}" alt=""><div>
            <div class="brand-title">{tx("Trabzon Arsa Değeri", "Trabzon Land Value")}</div>
            <div class="brand-sub">{tx("Tahmin ve karar destek sistemi", "Prediction and decision support system")}
            · Ortahisar · Akçaabat · Yomra</div></div></div>""", unsafe_allow_html=True)
        with c2:
            page = st.segmented_control(
                "page", ["map", "about", "slides"], default="map", required=True, key="page",
                label_visibility="collapsed", format_func=lambda p: {
                    "map": tx(":material/map: Harita ve araçlar", ":material/map: Map & tools"),
                    "about": tx(":material/groups: Proje hakkında", ":material/groups: About"),
                    "slides": tx(":material/slideshow: Sunum", ":material/slideshow: Presentation")}[p])
        with c3:
            st.segmented_control("lang", ["tr", "en"], default="tr", required=True, key="lang",
                                 label_visibility="collapsed", format_func={"tr": "Türkçe", "en": "English"}.get)
    return page


def footer():
    title = C.PROJECT_TITLE if lang() == "tr" else C.PROJECT_TITLE_EN
    members = " · ".join(name for name, _ in C.MEMBERS)
    st.markdown(f"""<div class="footer">
        <div class="foot-disc">{tx("Bu sonuç resmî ekspertiz değildir; yalnızca yol göstericidir.",
                                    "This result is not an official appraisal; it is for guidance only.")}</div>
        <div class="foot-main"><div><b>{title}</b><br>
        {tx("Grup", "Team")}: {members}<br>
        {tx("Danışman", "Supervisor")}: {C.SUPERVISOR} · {C.COURSE}</div>
        <div class="foot-img">{tx("Trabzon'dan, demli çay ve kemençe eşliğinde", "From Trabzon, with strong tea and kemençe")}
        <img src="{img('kemence.png')}" alt=""><img src="{img('cay_kiz.png')}" alt=""></div></div></div>""",
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------- page 1: big map
def tea_strip(meta):
    mape = meta["cv"]["MAPE_%"]
    st.markdown(f"""<div class="tea"><img src="{img('cay_kiz.png')}" alt=""><span>{tx(
        f"<b>Bu harita çayla çalışır.</b> Model %{mape:.0f} yanılabilir; Karadeniz'de çayın demi asla yanılmaz.",
        f"<b>This map runs on tea.</b> The model can be off by {mape:.0f}%; Black Sea tea never is.")}</span></div>""",
                unsafe_allow_html=True)


GROUPS = {"explore": ("explore", "Keşfet", "Explore", ["map", "index", "filter"]),
          "buy": ("sell", "Satın al", "Buy", ["fair", "search"]),
          "plan": ("directions_subway", "Planla", "Plan", ["scenario"]),
          "data": ("database", "Veri", "Data", ["update", "download"])}


def page_home(ver, meta):
    c1, c2, c3 = st.columns([3.6, 5, 1.4], vertical_alignment="center")
    group = c1.segmented_control("group", list(GROUPS), default="explore", required=True, key="group",
                                 label_visibility="collapsed",
                                 format_func=lambda g: f":material/{GROUPS[g][0]}: {tx(GROUPS[g][1], GROUPS[g][2])}")
    tools = GROUPS[group][3]
    if len(tools) > 1:
        tool = c2.segmented_control("tool", tools, default=tools[0], required=True, key=f"tool_{group}",
                                    label_visibility="collapsed",
                                    format_func=lambda k: f":material/{TOOLS[k][0]}: {tx(TOOLS[k][1], TOOLS[k][2])}")
    else:
        tool = tools[0]
    c3.toggle(tx("Altlık harita", "Basemap"), True, key="basemap",
              help=tx("İsteğe bağlı. Kapalıyken sistem yalnızca yerel verilerle çalışır.",
                      "Optional. When off, the system uses only local data."))
    TOOLS[tool][3](ver, st.session_state["basemap"])


@st.cache_data
def mahalle_table(version: str) -> pd.DataFrame:
    L = listings(version)
    L = L[L["model_kullan"]]
    return (L.groupby(["ilce", "mahalle"]).agg(lat=("latitude", "mean"), lon=("longitude", "mean"),
                                               n=("id", "size"), med=("tahmin_tl_m2", "median"))
            .reset_index().sort_values(["ilce", "mahalle"]))


def index_sentence(idx: float) -> str:
    d = idx - 100
    if abs(d) < 5:
        return tx("bölge ortalamasıyla aynı düzeyde", "about the study-area average")
    return tx(f"bölge ortalamasının %{abs(d):.0f} {'üstünde' if d > 0 else 'altında'}",
              f"{abs(d):.0f}% {'above' if d > 0 else 'below'} the study-area average")


def home_map(ver: str, layer: str, basemap: bool, lang_code: str):
    """The value map (raster + listings). Built fresh each run: st_folium changes the map object it is given,
    so a cached Map breaks on the next render. The costly parts (listing GeoJSON, raster PNG) are cached."""
    L = listings(ver)
    m = base_map(basemap)
    add_overlay(m, ver, layer)
    add_points(m, L[L["model_kullan"]], "deger_sinifi", CLASS_COLORS, tx("İlanlar", "Listings"),
               ["id", "mahalle", "imar_grup", "m2", "fiyat_tl", "unit_tl_m2", "tahmin_tl_m2", "degerlendirme",
                "ilan_tarihi", "tapu_durumu"], neutral=True)
    folium.LayerControl().add_to(m)
    return m


def tool_map(ver, basemap):
    st.markdown(f"""<div class="hero-line"><div>
        <div class="hero-title">{tx("Bir noktaya tıklayın, <em>arsanın değerini</em> görün",
                                    "Click anywhere to see <em>what the land is worth</em>")}</div>
        <div class="hero-sub">{tx("Ortahisar, Akçaabat ve Yomra'da her 30 metrelik kare için tahmini TL/m² değeri.",
                                  "Estimated TL/m² for every 30 m cell in Ortahisar, Akçaabat and Yomra.")}</div></div></div>""",
                unsafe_allow_html=True)
    L = listings(ver)
    MH = mahalle_table(ver)
    with st.container(key="homecols"):
        left, right = st.columns([3, 1.15], gap="medium")
    with right:
        mh = st.selectbox(tx("Mahalleye git", "Go to a neighbourhood"), [None] + list(MH.index), key="home_mh",
                          format_func=lambda i: tx("Mahalle seçin…", "Choose a neighbourhood…") if i is None
                          else f"{MH.at[i, 'mahalle']} · {MH.at[i, 'ilce']}")
        layer = st.segmented_control(tx("Harita katmanı", "Map layer"), ["value", "index"], default="value",
                                     required=True, key="home_layer",
                                     format_func=lambda k: tx("Tahmini değer", "Estimated value") if k == "value"
                                     else tx("Fiyat endeksi", "Price index"),
                                     help=tx("Fiyat endeksi: 100 = çalışma alanının ortası; 150 = ortalamadan %50 pahalı.",
                                             "Price index: 100 = study-area median; 150 = 50% more expensive."))
        c1, c2 = st.columns(2)
        imar = c1.selectbox(tx("İmar", "Zoning"), F.IMAR_GROUPS, format_func=dv, key="home_imar")
        m2 = c2.number_input(tx("Alan (m²)", "Area (m²)"), 100.0, 100000.0, 500.0, step=50.0, key="home_m2")
        with st.expander(tx("Koordinatla gir", "Enter coordinates"), icon=":material/keyboard:"):
            pt0 = st.session_state.get("home_pt") or [40.995, 39.72]
            k1, k2 = st.columns(2)
            la = k1.number_input(tx("Enlem", "Latitude"), value=float(pt0[0]), format="%.5f", key="home_la")
            lo = k2.number_input(tx("Boylam", "Longitude"), value=float(pt0[1]), format="%.5f", key="home_lo")
            if st.button(tx("Bu noktayı değerle", "Value this point"), icon=":material/check:", width="stretch"):
                st.session_state["home_pt"] = [la, lo]
        result = st.container()

    # A map click is already in the component's state when this run starts: read it here, so the marker is
    # drawn in this same run (no second rerun).
    click = (st.session_state.get("map_home") or {}).get("last_clicked")
    if click and [click["lat"], click["lng"]] != st.session_state.get("_home_click"):
        st.session_state["_home_click"] = [click["lat"], click["lng"]]
        st.session_state["home_pt"] = [click["lat"], click["lng"]]
    pt = st.session_state.get("home_pt")
    center, zoom = None, None
    if mh is not None:
        center, zoom = (float(MH.at[mh, "lat"]), float(MH.at[mh, "lon"])), 14
    # only the selected point changes between clicks; it goes in its own layer, so the base map stays put
    marker = folium.FeatureGroup(name=tx("Seçilen nokta", "Selected point"))
    if pt:
        folium.CircleMarker(pt, radius=10, color="#ffffff", weight=3, fill=True, fill_color="#c2541c",
                            fill_opacity=1, tooltip=tx("Seçilen nokta", "Selected point")).add_to(marker)
    with left:
        st_folium(home_map(ver, layer, basemap, lang()), height=560, use_container_width=True, key="map_home",
                  center=center, zoom=zoom, feature_group_to_add=marker, returned_objects=["last_clicked"])
        overlay_legend(ver, layer)
        st.markdown(f'<div class="legend"><i style="background:#fff"></i>{tx("Beyaz noktalar: satıştaki ilanlar (tıklayın)", "White dots: listings for sale (click one)")}</div>',
                    unsafe_allow_html=True)
        tea_strip(model_and_meta()[1])

    with result:
        if mh is not None:
            st.markdown(f'<div class="kv"><span>{tx("Mahalle medyanı", "Neighbourhood median")}</span>'
                        f'<b>{MH.at[mh, "med"]:,.0f} TL/m²</b></div>', unsafe_allow_html=True)
        if not pt:
            st.info(tx("Haritada bir noktaya tıklayın ya da mahalle seçin; tahmin burada görünecek.",
                       "Click a point on the map or choose a neighbourhood; the estimate will appear here."),
                    icon=":material/touch_app:")
            return
        lat, lon = pt
        if not in_study_area(lat, lon):
            outside_msg()
            return
        with st.spinner(tx("Tahmin hesaplanıyor…", "Estimating…")):
            val, feats = predict_at(lat, lon, imar, m2)
        idx = val / overlay(ver)["median_tl_m2"] * 100
        st.metric(tx("Tahmini birim değer", "Estimated unit value"), f"{val:,.0f} TL/m²")
        st.markdown(f'<div class="result-line">{tx("Endeks", "Index")} <b>{idx:,.0f}</b>: {index_sentence(idx)}.</div>',
                    unsafe_allow_html=True)
        st.metric(tx(f"{m2:,.0f} m² için toplam", f"Total for {m2:,.0f} m²"), f"{val * m2:,.0f} TL")
        st.caption(f"{lat:.5f}, {lon:.5f} · {dv(imar)}")
        if st.button(tx("Seçimi temizle", "Clear selection"), icon=":material/close:"):
            st.session_state.pop("home_pt", None)
            st.rerun()
    with st.expander(tx("En yakın 5 ilan ve bu noktanın öznitelikleri",
                        "Nearest 5 listings and the features of this point")):
        L2 = L.assign(d=np.hypot(L["latitude"] - lat, (L["longitude"] - lon) * 0.755)).nsmallest(5, "d")
        show_df(L2[["id", "mahalle", "imar_grup", "m2", "fiyat_tl", "unit_tl_m2", "tahmin_tl_m2", "degerlendirme"]])
        st.dataframe(feats.to_frame(tx("değer", "value")).T, width="stretch")


# ----------------------------------------------------------------------------- tools
def tool_fair(ver, basemap):
    tool_head(tx("Adil fiyat kontrolü (±%15)", "Fair price check (±15%)"),
              tx("İstenen fiyatı model tahminiyle karşılaştırır: ucuz, makul ya da pahalı.",
                 "Compares the asking price with the model estimate: underpriced, fair or overpriced."))
    L = listings(ver)
    mode = st.radio(tx("Kaynak", "Source"), ["pick", "new"], horizontal=True, key="fair_mode",
                    format_func=lambda k: tx("Mevcut bir ilanı seç", "Pick an existing listing") if k == "pick"
                    else tx("Yeni ilan bilgisi gir", "Enter a new listing"))
    if mode == "pick":
        lid = st.selectbox(tx("İlan", "Listing"), L["id"].tolist(), format_func=listing_label(L), key="fair_id")
        r = L[L["id"] == lid].iloc[0]
        lat, lon, m2, imar, ask = r["latitude"], r["longitude"], r["m2"], r["imar_grup"], r["fiyat_tl"]
        emsal, tapu = r["kaks_emsal"], r["tapu_durumu"]
    else:
        st.caption(tx("Konumu haritaya tıklayarak seçin, sonra bilgileri girin.",
                      "Click the map to choose the location, then enter the details."))
        out = st_folium(base_map(basemap), height=400, use_container_width=True, key="map_fair")
        click = (out or {}).get("last_clicked")
        c1, c2, c3, c4 = st.columns(4)
        lat = c1.number_input(tx("Enlem", "Latitude"), value=float(click["lat"]) if click else 40.995, format="%.5f")
        lon = c2.number_input(tx("Boylam", "Longitude"), value=float(click["lng"]) if click else 39.72, format="%.5f")
        m2 = c3.number_input("m²", 100.0, 100000.0, 500.0)
        imar = c4.selectbox(tx("İmar", "Zoning"), F.IMAR_GROUPS, format_func=dv)
        c5, c6, c7 = st.columns(3)
        ask = c5.number_input(tx("İstenen fiyat (TL)", "Asking price (TL)"), 1.0, 1e10, 5_000_000.0, step=100000.0)
        emsal = c6.number_input(tx("Emsal (bilinmiyorsa 0)", "FAR / emsal (0 if unknown)"), 0.0, 5.0, 0.0) or np.nan
        tapu = c7.selectbox(tx("Tapu", "Title deed"), F.TAPU_GROUPS, format_func=dv)
    if not in_study_area(lat, lon):
        outside_msg()
        return
    if mode == "pick":
        # same prediction as on the maps: spatial-CV model that never saw this listing
        pred = float(r["tahmin_tl_m2"])
        st.caption(f"{tx('Tahmin kaynağı', 'Prediction source')}: {dv(r.get('tahmin_kaynagi', 'nihai model'))}")
    else:
        pred, _ = predict_at(lat, lon, imar, m2, emsal, tapu=tapu)
    label, ratio = fair_label(ask / m2, pred)
    a, b, c, d = st.columns(4)
    a.metric(tx("İstenen birim fiyat", "Asking unit price"), f"{ask / m2:,.0f} TL/m²")
    b.metric(tx("Model tahmini", "Model estimate"), f"{pred:,.0f} TL/m²")
    c.metric(tx("Tahmini toplam değer", "Estimated total value"), f"{pred * m2:,.0f} TL")
    d.metric(tx("İstenen / tahmin", "Asking / estimate"), f"{ratio:.2f}")
    pct = abs(ratio - 1) * 100
    txt = tx(f"Sonuç: <b>{dv(label)}</b> — istenen fiyat model tahmininin %{pct:.0f} "
             f"{'üstünde' if ratio > 1 else 'altında'}.",
             f"Result: <b>{dv(label)}</b> — the asking price is {pct:.0f}% "
             f"{'above' if ratio > 1 else 'below'} the model estimate.")
    st.markdown(f"<div class='result' style='background:{FAIR_COLORS[label]}'>{txt}</div>", unsafe_allow_html=True)
    meta = model_and_meta()[1]
    st.caption(tx(f"Model {meta['version']} ({meta['model']}), mekânsal CV medyan mutlak % hata ≈ "
                  f"%{meta['cv']['MAPE_%']:.0f}. ±%15 bandı bu belirsizliğin altında olduğundan sonucu bir ön "
                  "eleme olarak değerlendirin.",
                  f"Model {meta['version']} ({meta['model']}), spatial-CV median absolute error ≈ "
                  f"{meta['cv']['MAPE_%']:.0f}%. The ±15% band is narrower than this uncertainty, so treat the "
                  "result as a first screen."))


def tool_search(ver, basemap):
    tool_head(tx("Bütçeye göre en iyi fırsatlar", "Best deals for your budget"),
              tx("Bütçe, alan ve imara göre ilanları süzer; fiyatı tahminine göre en düşük olanları öne çıkarır.",
                 "Filters listings by budget, area and zoning; ranks them by asking price relative to the estimate."))
    L = listings(ver)
    L = L[L["model_kullan"]]
    c1, c2, c3 = st.columns(3)
    budget = c1.slider(tx("Bütçe (milyon TL)", "Budget (million TL)"), 0.5,
                       float(np.ceil(L["fiyat_tl"].max() / 1e6)), (1.0, 10.0), 0.5, key="s_budget")
    area = c2.slider(tx("Alan (m²)", "Area (m²)"), 100, int(L["m2"].quantile(0.98)), (200, 2000), 50, key="s_area")
    imar = c3.multiselect(tx("İmar durumu", "Zoning"), F.IMAR_GROUPS, default=["Konut", "Villa"], format_func=dv,
                          key="s_imar")
    s = L[L["fiyat_tl"].between(budget[0] * 1e6, budget[1] * 1e6) & L["m2"].between(*area)]
    if imar:
        s = s[s["imar_grup"].isin(imar)]
    s = s.sort_values("fiyat_orani")
    st.write(tx(f"**{len(s)}** ilan bulundu. En iyi fırsat = istenen fiyatın model tahminine oranı en düşük olan.",
                f"**{len(s)}** listings found. Best deal = lowest ratio of asking price to model estimate."))
    top = s.head(15)
    m = base_map(basemap)
    add_points(m, s, "degerlendirme", FAIR_COLORS, tx("Uygun ilanlar", "Matching listings"),
               ["id", "mahalle", "imar_grup", "m2", "fiyat_tl", "unit_tl_m2", "tahmin_tl_m2", "fiyat_orani"])
    for _, r in top.head(5).iterrows():
        folium.Marker([r["latitude"], r["longitude"]], icon=folium.Icon(color="green", icon="star"),
                      tooltip=f"{tx('En iyi fırsat', 'Best deal')}: id {r['id']}").add_to(m)
    st_folium(m, height=500, use_container_width=True, key="map_search")
    legend(FAIR_COLORS, tx("Değerlendirme", "Assessment"))
    show_df(top[["id", "ilce", "mahalle", "imar_grup", "m2", "fiyat_tl", "unit_tl_m2", "tahmin_tl_m2",
                 "fiyat_orani", "degerlendirme"]])


def tool_filter(ver, basemap):
    tool_head(tx("İmar ve değer sınıfına göre filtrele", "Filter by zoning and value class"),
              tx("İlanları imar grubuna ve tahmini değer sınıfına göre haritada gösterir.",
                 "Shows listings on the map by zoning group and predicted value class."))
    L = listings(ver)
    c1, c2, c3 = st.columns(3)
    imar = c1.multiselect(tx("İmar grubu", "Zoning group"), F.IMAR_GROUPS, default=F.IMAR_GROUPS, format_func=dv,
                          key="f_imar")
    cls = c2.multiselect(tx("Değer sınıfı (tahmin endeksi)", "Value class (predicted index)"), P.INDEX_LABELS,
                         default=P.INDEX_LABELS, format_func=dv, key="f_cls")
    with c3:
        only_model = st.checkbox(tx("Sadece modelde kullanılan ilanlar", "Only listings used in the model"), True,
                                 key="f_only")
        show_idx = st.checkbox(tx("Endeks katmanını göster", "Show the index layer"), True, key="f_idx")
    s = L[L["imar_grup"].isin(imar) & L["deger_sinifi"].isin(cls)]
    if only_model:
        s = s[s["model_kullan"]]
    m = base_map(basemap)
    add_overlay(m, ver, "index", show=show_idx)
    add_points(m, s, "deger_sinifi", CLASS_COLORS, tx("İlanlar", "Listings"),
               ["id", "mahalle", "imar_grup", "m2", "unit_tl_m2", "tahmin_tl_m2", "deger_sinifi"])
    folium.LayerControl().add_to(m)
    st_folium(m, height=520, use_container_width=True, key="map_filter")
    overlay_legend(ver, "index")
    legend(CLASS_COLORS, tx("Değer sınıfı", "Value class"))
    ct = s.groupby(["imar_grup", "deger_sinifi"]).size().unstack(fill_value=0)
    st.dataframe(ct.rename(index=dv, columns=dv).rename_axis(index=col("imar_grup"), columns=col("deger_sinifi")),
                 width="stretch")


def run_scenario(pt, kind, radius, ver, L):
    """Before/after prediction for the 30 m cells and listings within `radius` km of the new object."""
    lat, lon = pt
    x, y = F.lonlat_to_xy(lon, lat)
    extra = {SCENARIO_LAYERS[kind]: [(float(x[0]), float(y[0]))]}
    model, meta = model_and_meta()
    prof, shape, rows, cols, gx, gy = P.grid_cells()
    near = np.hypot(gx - x[0], gy - y[0]) <= radius * 1000
    base = pd.DataFrame({"x": gx[near], "y": gy[near], **P.REF})
    before = T.predict(F.compute_features(base), model, meta)
    after = T.predict(F.compute_features(base, extra_points=extra), model, meta)
    ch = (after / before - 1) * 100
    lst = L[np.hypot(L["x"] - x[0], L["y"] - y[0]) <= radius * 1000]
    if len(lst):
        fb = F.compute_features(lst)
        fa = F.compute_features(lst, extra_points=extra)
        lst = lst.assign(once=T.predict(fb, model, meta), sonra=T.predict(fa, model, meta))
        lst["degisim_%"] = ((lst["sonra"] / lst["once"] - 1) * 100).round(1)
        lst = lst[["id", "mahalle", "imar_grup", "m2", "once", "sonra", "degisim_%"]].sort_values(
            "degisim_%", ascending=False)
    g = gpd.GeoDataFrame({"ch": ch}, geometry=gpd.points_from_xy(gx[near], gy[near]), crs=F.CRS).to_crs(4326)
    g = g[np.abs(g["ch"]) > 0.5].iloc[::4]
    return {"params": (pt, kind, radius, ver), "lat": lat, "lon": lon, "kind": kind,
            "n_cells": int((np.abs(ch) > 0.5).sum()), "mean": float(ch.mean()), "max": float(ch.max()),
            "listings": lst, "pts": list(zip(g.geometry.y, g.geometry.x, g["ch"]))}


def show_scenario(res, basemap):
    a, b, c = st.columns(3)
    a.metric(tx("Etkilenen 30 m hücre", "Affected 30 m cells"), f"{res['n_cells']:,}")
    b.metric(tx("Ortalama değişim", "Mean change"), f"{res['mean']:+.1f} %")
    c.metric(tx("En büyük artış", "Largest increase"), f"{res['max']:+.1f} %")
    if res["n_cells"] == 0:
        st.info(tx("Bu konumda modelin tahmini belirgin şekilde değişmedi (%0,5 altı). Çevrede bu türden bir nesne "
                   "zaten yakınsa yeni nesne mesafeyi kısaltmaz.",
                   "The estimate barely changed here (below 0.5%). If such an object is already nearby, the new one "
                   "does not shorten the distance."))
    lst = res["listings"]
    if len(lst):
        st.markdown(tx(f"**Yarıçap içindeki {len(lst)} ilanın tahmini değişimi**",
                       f"**Predicted change for the {len(lst)} listings within the radius**"))
        show_df(lst)
    m2 = base_map(basemap, zoom=13, location=[res["lat"], res["lon"]])
    cm = LinearColormap(["#fff3a0", "#fb8a2c", "#b3122e"], vmin=0, vmax=max(res["max"], 1),
                        caption=tx("Tahmini değer değişimi (%)", "Change in estimated value (%)"))
    for la, lo, v in res["pts"]:
        folium.CircleMarker([la, lo], radius=2, weight=0, fill=True,
                            fill_opacity=0.8, fill_color=cm(max(v, 0))).add_to(m2)
    folium.Marker([res["lat"], res["lon"]], tooltip=dv(res["kind"]),
                  icon=folium.Icon(color="red", icon="plus")).add_to(m2)
    cm.add_to(m2)
    st_folium(m2, height=440, use_container_width=True, key="map_scn2", returned_objects=[])


def tool_scenario(ver, basemap):
    tool_head(tx("Senaryo analizi", "Scenario analysis"),
              tx("Yeni bir metro durağı, park, okul, hastane ya da yol eklenirse çevredeki değer nasıl değişir?",
                 "How would nearby land value change if a new metro station, park, school, hospital or road "
                 "were added?"))
    tab1, tab2 = st.tabs([tx("Yeni nesne ekle", "Add a new object"), tx("Emsal değiştir", "Change the FAR (emsal)")])
    L = listings(ver)
    with tab1:
        c1, c2 = st.columns(2)
        kind = c1.selectbox(tx("Senaryo nesnesi", "Scenario object"), list(SCENARIO_LAYERS), format_func=dv,
                            key="scn_kind")
        radius = c2.slider(tx("Etki gösterilecek yarıçap (km)", "Radius shown (km)"), 1, 6, 3, key="scn_radius")
        st.caption(tx("Yeni nesnenin konumunu haritaya tıklayarak seçin (kırmızı işaret), sonra "
                      "**Senaryoyu çalıştır**'a basın.",
                      "Click the map to place the new object (red marker), then press **Run scenario**."))
        # The clicked point and the result are kept in session_state: every map interaction reruns the
        # script, so a result drawn only inside `if st.button(...)` disappears on the next rerun.
        pt = st.session_state.get("scn_point")
        m = base_map(basemap, zoom=12, location=pt) if pt else base_map(basemap)
        add_overlay(m, ver, "value")
        if pt:
            folium.Marker(pt, tooltip=dv(kind), icon=folium.Icon(color="red", icon="plus")).add_to(m)
            folium.Circle(pt, radius=radius * 1000, color="#c8413b", weight=1.5, fill=False).add_to(m)
        out = st_folium(m, height=440, use_container_width=True, key="map_scn", returned_objects=["last_clicked"],
                        center=pt or CENTER, zoom=12 if pt else 10)
        overlay_legend(ver, "value")
        click = (out or {}).get("last_clicked")
        if click and [click["lat"], click["lng"]] != pt:
            if in_study_area(click["lat"], click["lng"]):
                st.session_state["scn_point"] = [click["lat"], click["lng"]]
                st.session_state.pop("scn_result", None)
                st.rerun()  # redraw the map with the red marker
            else:
                outside_msg()
        if pt and st.button(tx("Noktayı kaldır", "Remove point"), icon=":material/close:"):
            st.session_state.pop("scn_point", None)
            st.session_state.pop("scn_result", None)
            st.rerun()
        if not pt:
            st.info(tx("Önce haritada bir konum seçin.", "First choose a location on the map."))
        else:
            st.write(tx(f"Seçilen konum: **{pt[0]:.5f}, {pt[1]:.5f}** · nesne: **{dv(kind)}** · yarıçap: **{radius} km**",
                        f"Selected location: **{pt[0]:.5f}, {pt[1]:.5f}** · object: **{dv(kind)}** · "
                        f"radius: **{radius} km**"))
        params = (tuple(pt) if pt else None, kind, radius, ver)
        if st.button(tx("Senaryoyu çalıştır", "Run scenario"), type="primary", disabled=not pt,
                     icon=":material/play_arrow:"):
            with st.spinner(tx("30 m hücreler için önce/sonra tahmini hesaplanıyor…",
                               "Computing before/after estimates for the 30 m cells…")):
                st.session_state["scn_result"] = run_scenario(*params, L)
        res = st.session_state.get("scn_result")
        if res and res["params"] != params:
            st.warning(tx("Ayarlar değişti; güncel sonuç için **Senaryoyu çalıştır**'a yeniden basın.",
                          "Settings changed; press **Run scenario** again for an updated result."))
        elif res:
            show_scenario(res, basemap)
    with tab2:
        lid = st.selectbox(tx("İlan seç", "Choose a listing"), L[L["model_kullan"]]["id"].tolist(), key="emsal_id",
                           format_func=listing_label(L))
        r = L[L["id"] == lid].iloc[0]
        cur = r["kaks_emsal"]
        unknown = tx("bilinmiyor", "unknown")
        st.caption(tx("Emsal (KAKS): parsele yapılabilecek toplam inşaat alanının parsel alanına oranı. "
                      "Örneğin 1,5 emsal, 500 m² parsele 750 m² bina demektir.",
                      "FAR (emsal): total floor area allowed divided by the parcel area. "
                      "For example 1.5 on a 500 m² parcel allows 750 m² of building."))
        st.write(tx(f"Mevcut emsal: **{unknown if pd.isna(cur) else cur}** · imar: {dv(r['imar_grup'])} · {r['m2']:,.0f} m²",
                    f"Current FAR: **{unknown if pd.isna(cur) else cur}** · zoning: {dv(r['imar_grup'])} · "
                    f"{r['m2']:,.0f} m²"))
        rows = []
        for v in [cur] + [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]:
            p, _ = predict_at(r["latitude"], r["longitude"], r["imar_grup"], r["m2"], v, r["gabari"], r["tapu_durumu"])
            name = (tx("mevcut: ", "current: ") + (unknown if pd.isna(cur) else str(cur))) if v is cur else str(v)
            rows.append({"emsal": name, "tahmin_tl_m2": p, "toplam_tl": p * r["m2"]})
        res = pd.DataFrame(rows)
        show_df(res)
        st.line_chart(res.iloc[1:].set_index("emsal")["tahmin_tl_m2"].rename(col("tahmin_tl_m2")), color="#1f8a5b")
        st.caption(tx("Not: Emsal 665 ilanın yalnızca 24'ünde bulunduğundan modelin emsale duyarlılığı sınırlıdır.",
                      "Note: the FAR is given in only 24 of 665 listings, so the model is not very sensitive to it."))


def tool_index(ver, basemap):
    tool_head(tx("Arsa fiyat endeksi", "Land price index"),
              tx("Çalışma alanı medyanı = 100. Hangi bölge ortalamanın üstünde, hangisi altında?",
                 "Study-area median = 100. Which areas are above average, which below?"))
    ov = overlay(ver)
    st.write(tx(f"Referans parsel: **Konut imarlı, 500 m², müstakil tapu**. Medyan tahmini değer "
                f"**{ov['median_tl_m2']:,.0f} TL/m²** = endeks 100. Hücre boyutu 30 m.",
                f"Reference parcel: **residential zoning, 500 m², sole title deed**. Median estimated value "
                f"**{ov['median_tl_m2']:,.0f} TL/m²** = index 100. Cell size 30 m."))
    st.caption(tx("Okuma: 150 = ortalamadan %50 pahalı, 80 = %20 ucuz.", "How to read: 150 = 50% above average, 80 = 20% below."))
    m = base_map(basemap)
    add_overlay(m, ver, "index")
    folium.LayerControl().add_to(m)
    st_folium(m, height=560, use_container_width=True, key="map_index")
    overlay_legend(ver, "index")
    L = listings(ver)
    mh = (L[L["model_kullan"]].groupby(["ilce", "mahalle"])
          .agg(ilan=("id", "size"), medyan_ilan_tl_m2=("unit_tl_m2", "median"),
               medyan_tahmin_tl_m2=("tahmin_tl_m2", "median"), endeks=("endeks", "median"))
          .query("ilan >= 3").sort_values("endeks", ascending=False).reset_index())
    st.markdown(f"**{tx('Mahalle bazında endeks (en az 3 ilanı olan mahalleler)', 'Index by neighbourhood (at least 3 listings)')}**")
    show_df(mh)


TEMPLATE_COLS = ["latitude", "longitude", "m2", "fiyat_tl", "imar_grup", "ilan_tarihi",
                 "kaks_emsal", "gabari", "tapu_durumu"]
REQUIRED = ["latitude", "longitude", "m2", "fiyat_tl", "imar_grup", "ilan_tarihi"]


def read_upload(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".geojson", ".json")):
        g = gpd.read_file(file)
        if g.crs is not None and g.crs.to_epsg() != 4326:
            g = g.to_crs(4326)
        df = pd.DataFrame(g.drop(columns="geometry"))
        df["longitude"], df["latitude"] = g.geometry.x, g.geometry.y
        return df
    raise ValueError(tx("Yalnızca .csv veya .geojson dosyası yüklenebilir.", "Only .csv or .geojson files are accepted."))


def validate_labels(df: pd.DataFrame):
    errors, warns = [], []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return None, [tx(f"Eksik sütun(lar): {', '.join(missing)}. Şablonu kullanın.",
                         f"Missing column(s): {', '.join(missing)}. Use the template.")], warns
    df = df.copy()
    for c in ["latitude", "longitude", "m2", "fiyat_tl", "kaks_emsal", "gabari"]:
        if c in df.columns:
            bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
            if bad.any():
                rows = list(df.index[bad] + 2)[:10]
                errors.append(tx(f"'{c}' sütununda sayı olmayan değer var (satır: {rows}).",
                                 f"Column '{c}' has non-numeric values (rows: {rows})."))
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if errors:
        return None, errors, warns
    for c in REQUIRED:
        if df[c].isna().any():
            rows = list(df.index[df[c].isna()] + 2)[:10]
            errors.append(tx(f"'{c}' boş bırakılamaz (satır: {rows}).", f"'{c}' cannot be empty (rows: {rows})."))
    if not df["latitude"].between(-90, 90).all() or not df["longitude"].between(-180, 180).all():
        errors.append(tx("Koordinatlar WGS84 enlem/boylam (EPSG:4326) olmalı; enlem ve boylam yer değiştirmiş olabilir.",
                         "Coordinates must be WGS84 latitude/longitude (EPSG:4326); they may be swapped."))
    if errors:
        return None, errors, warns
    pts = gpd.GeoSeries(gpd.points_from_xy(df["longitude"], df["latitude"]), crs=4326)
    inside = pts.apply(lambda p: districts_4326().contains(p).any())
    if not inside.all():
        rows = list(df.index[~inside] + 2)[:10]
        errors.append(tx(f"{(~inside).sum()} nokta çalışma alanı (Ortahisar/Akçaabat/Yomra) dışında (satır: {rows}).",
                         f"{(~inside).sum()} points are outside the study area (Ortahisar/Akçaabat/Yomra) "
                         f"(rows: {rows})."))
    bad_imar = ~df["imar_grup"].isin(F.IMAR_GROUPS)
    if bad_imar.any():
        vals = sorted(df.loc[bad_imar, "imar_grup"].astype(str).unique())
        errors.append(tx(f"Geçersiz imar_grup: {vals}. İzinli: {', '.join(F.IMAR_GROUPS)}.",
                         f"Invalid imar_grup: {vals}. Allowed: {', '.join(F.IMAR_GROUPS)}."))
    if (df["m2"] <= 0).any() or (df["fiyat_tl"] <= 0).any():
        errors.append(tx("m2 ve fiyat_tl sıfırdan büyük olmalı.", "m2 and fiyat_tl must be greater than zero."))
    if pd.to_datetime(df["ilan_tarihi"], errors="coerce").isna().any():
        errors.append(tx("ilan_tarihi YYYY-AA-GG biçiminde olmalı.", "ilan_tarihi must be in YYYY-MM-DD format."))
    if errors:
        return None, errors, warns
    if (df["m2"] < 100).any():
        warns.append(tx("100 m²'den küçük parseller var; eğitim verisindeki kuralla tutarsız olabilir.",
                        "Some parcels are smaller than 100 m²; this may not match the training data rule."))
    df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]
    if (df["unit_tl_m2"] < 50).any():
        warns.append(tx("Birim fiyatı 50 TL/m²'nin altında olan satır var.", "Some rows are below 50 TL/m²."))
    x, y = F.lonlat_to_xy(df["longitude"].values, df["latitude"].values)
    df["x"], df["y"] = np.round(x, 1), np.round(y, 1)
    for c in ["kaks_emsal", "gabari", "tapu_durumu"]:
        if c not in df.columns:
            df[c] = np.nan if c != "tapu_durumu" else "Bilinmiyor"
    return df, errors, warns


def tool_update(ver, basemap):
    tool_head(tx("Yeni veri yükle ve modeli güncelle", "Upload new data and update the model"),
              tx("Yeni ilan ya da yeni tesis (okul, durak…) ekleyin, modeli yeniden eğitin, öncesi/sonrası doğruluğu görün.",
                 "Add new listings or facilities (schools, stops…), retrain, and compare accuracy before and after."))
    reg = registry()
    tab1, tab2, tab3 = st.tabs([tx("Yeni ilanlar (etiket)", "New listings (labels)"),
                                tx("Yeni öznitelik verisi", "New feature data"),
                                tx("Modeli yeniden eğit", "Retrain the model")])
    with tab1:
        tmpl = pd.DataFrame([{"latitude": 40.9950, "longitude": 39.7210, "m2": 450, "fiyat_tl": 6750000,
                              "imar_grup": "Konut", "ilan_tarihi": datetime.now().strftime("%Y-%m-%d"),
                              "kaks_emsal": 1.2, "gabari": 12.5, "tapu_durumu": "Müstakil Tapulu"}])
        st.download_button(tx("CSV şablonunu indir", "Download the CSV template"),
                           tmpl.to_csv(index=False).encode("utf-8-sig"), "ilan_sablonu.csv", "text/csv",
                           icon=":material/description:")
        st.caption(tx(f"Zorunlu sütunlar: {', '.join(REQUIRED)}. Koordinatlar WGS84 (EPSG:4326). "
                      f"imar_grup: {', '.join(F.IMAR_GROUPS)}. GeoJSON nokta dosyası da yüklenebilir.",
                      f"Required columns: {', '.join(REQUIRED)}. Coordinates in WGS84 (EPSG:4326). "
                      f"imar_grup: {', '.join(F.IMAR_GROUPS)}. A GeoJSON point file also works."))
        f = st.file_uploader(tx("CSV veya GeoJSON yükle", "Upload CSV or GeoJSON"), type=["csv", "geojson", "json"],
                             key="up_labels")
        if f:
            try:
                raw = read_upload(f)
            except Exception as e:  # noqa: BLE001
                st.error(f"{tx('Dosya okunamadı', 'Could not read the file')}: {e}")
                return
            df, errors, warns = validate_labels(raw)
            for e in errors:
                st.error(e)
            for w in warns:
                st.warning(w)
            if df is not None:
                st.success(tx(f"{len(df)} satır doğrulandı.", f"{len(df)} rows validated."))
                st.dataframe(df.head(20), width="stretch")
                if st.button(tx("Eğitim verisine ekle", "Add to the training data"), type="primary"):
                    UPLOADS.mkdir(parents=True, exist_ok=True)
                    path = UPLOADS / "labels_uploaded.csv"
                    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
                    start = len(old) + 1
                    df["id"] = [f"U{start + i}" for i in range(len(df))]
                    df["mahalle"] = "yüklenen"
                    df["ilce"] = "yüklenen"
                    pd.concat([old, df], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")
                    st.success(tx(f"Eklendi. Toplam yüklenen ilan: {start - 1 + len(df)}. "
                                  "Yeni sonuçlar için 'Modeli yeniden eğit' sekmesine geçin.",
                                  f"Added. Total uploaded listings: {start - 1 + len(df)}. "
                                  "Go to 'Retrain the model' for new results."))
    with tab2:
        layer_label = st.selectbox(tx("Katman", "Layer"), list(UPLOAD_LAYERS), format_func=dv)
        st.caption(tx("GeoJSON (nokta veya çizgi, EPSG:4326) ya da latitude/longitude sütunlu CSV. "
                      "Yeni nesneler mesafe özniteliklerine eklenir (ör. yeni açılan okul veya durak).",
                      "GeoJSON (points or lines, EPSG:4326) or a CSV with latitude/longitude columns. "
                      "New objects are added to the distance features (e.g. a newly opened school or stop)."))
        f2 = st.file_uploader(tx("Öznitelik dosyası", "Feature file"), type=["csv", "geojson", "json"], key="up_feat")
        if f2:
            try:
                if f2.name.lower().endswith(".csv"):
                    d = pd.read_csv(f2)
                    if not {"latitude", "longitude"} <= set(d.columns):
                        raise ValueError(tx("CSV'de latitude ve longitude sütunları olmalı.",
                                            "The CSV needs latitude and longitude columns."))
                    g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["longitude"], d["latitude"]), crs=4326)
                else:
                    g = gpd.read_file(f2)
                    if g.crs is None:
                        g = g.set_crs(4326)
                if not g.geom_type.isin(["Point", "LineString", "MultiLineString", "MultiPoint"]).all():
                    raise ValueError(tx("Yalnızca nokta veya çizgi geometrileri kabul edilir.",
                                        "Only point or line geometries are accepted."))
                g = g.to_crs(F.CRS)
                ilce = gpd.read_file(F.OSM, layer="ilceler").to_crs(F.CRS).union_all().buffer(3000)
                outside = ~g.intersects(ilce)
                if outside.any():
                    raise ValueError(tx(f"{outside.sum()} nesne çalışma alanının dışında; koordinatları kontrol edin.",
                                        f"{outside.sum()} objects are outside the study area; check the coordinates."))
                st.success(tx(f"{len(g)} nesne doğrulandı.", f"{len(g)} objects validated."))
                if st.button(tx("Katmana ekle", "Add to the layer"), type="primary"):
                    UPLOADS.mkdir(parents=True, exist_ok=True)
                    layer = UPLOAD_LAYERS[layer_label]
                    ex = F.extra_layer(layer)
                    new = g[["geometry"]] if ex is None else pd.concat([ex[["geometry"]], g[["geometry"]]],
                                                                       ignore_index=True)
                    gpd.GeoDataFrame(new, crs=F.CRS).to_file(F.EXTRA, layer=layer, driver="GPKG")
                    F.clear_caches()
                    st.success(tx("Eklendi. Yeni tahminler için modeli yeniden eğitin.",
                                  "Added. Retrain the model for new predictions."))
            except Exception as e:  # noqa: BLE001
                st.error(f"{tx('Dosya kabul edilmedi', 'File rejected')}: {e}")
    with tab3:
        up = UPLOADS / "labels_uploaded.csv"
        n_up = len(pd.read_csv(up)) if up.exists() else 0
        st.write(tx(f"Aktif model: **{reg['current']}** · yüklenen yeni ilan: **{n_up}**",
                    f"Active model: **{reg['current']}** · uploaded new listings: **{n_up}**"))
        note = st.text_input(tx("Sürüm notu", "Version note"), tx("yeni veri ile güncelleme", "update with new data"))
        if st.button(tx("Modeli yeniden eğit ve haritaları güncelle", "Retrain and update the maps"), type="primary",
                     icon=":material/refresh:"):
            with st.spinner(tx("Mekânsal çapraz doğrulama, eğitim ve 30 m tahmin çalışıyor (1–3 dk)…",
                               "Running spatial cross-validation, training and 30 m prediction (1–3 min)…")):
                F.clear_caches()
                meta = T.run(note)
                model, meta = T.load_current()
                P.predict_grid(model=model, meta=meta)
            refresh_all()
            st.success(tx(f"Yeni model {meta['version']} kaydedildi.", f"New model {meta['version']} saved."))
            st.rerun()
        hist = pd.DataFrame([{tx("sürüm", "version"): v["version"], tx("tarih", "date"): v["date"],
                              "model": v["model"], tx("eğitim n", "train n"): v["n_train"],
                              tx("yüklenen n", "uploaded n"): v.get("n_uploaded", 0),
                              "R² (log)": round(v["cv"]["R2_log"], 3), "R² (TL)": round(v["cv"]["R2_TL"], 3),
                              "RMSE TL/m²": round(v["cv"]["RMSE_TL"]), "MAE TL/m²": round(v["cv"]["MAE_TL"]),
                              tx("not", "note"): v.get("note", "")} for v in reg["versions"]])
        st.markdown(f"**{tx('Model sürümleri: güncelleme öncesi / sonrası doğruluk (mekânsal blok CV)', 'Model versions: accuracy before / after the update (spatial block CV)')}**")
        st.dataframe(hist, width="stretch", hide_index=True)
        if len(reg["versions"]) >= 2:
            prev, cur = reg["versions"][-2]["version"], reg["versions"][-1]["version"]
            c1, c2 = st.columns(2)
            c1.image(str(FIGS / f"land_value_map_{prev}.png"), caption=f"{tx('Önce', 'Before')} ({prev})")
            c2.image(str(FIGS / f"land_value_map_{cur}.png"), caption=f"{tx('Sonra', 'After')} ({cur})")


def tool_download(ver, basemap):
    tool_head(tx("Sonuçları indir", "Download the results"),
              tx("Tahminler, rasterlar ve model tabloları; CBS yazılımlarında doğrudan açılır.",
                 "Predictions, rasters and model tables; they open directly in GIS software."))
    L = listings(ver)
    c1, c2 = st.columns(2)
    c1.download_button(tx("İlan bazında tahminler (CSV)", "Predictions per listing (CSV)"),
                       L.to_csv(index=False).encode("utf-8-sig"), f"degerleme_ilanlar_{ver}.csv", "text/csv",
                       icon=":material/table:", width="stretch")
    g = gpd.GeoDataFrame(L, geometry=gpd.points_from_xy(L["longitude"], L["latitude"]), crs=4326)
    c2.download_button(tx("İlan tahminleri (GeoJSON)", "Listing predictions (GeoJSON)"), g.to_json().encode("utf-8"),
                       f"degerleme_ilanlar_{ver}.geojson", "application/geo+json", icon=":material/location_on:",
                       width="stretch")
    for (name, label), cc in zip((("value", tx("Tahmini değer rasterı TL/m² (GeoTIFF, 30 m)",
                                               "Estimated value raster TL/m² (GeoTIFF, 30 m)")),
                                  ("index", tx("Fiyat endeksi rasterı (GeoTIFF, 30 m)",
                                               "Price index raster (GeoTIFF, 30 m)"))), (c1, c2)):
        p = MAPS / f"{name}_{ver}.tif"
        if p.exists():
            cc.download_button(label, p.read_bytes(), p.name, "image/tiff", icon=":material/grid_on:", width="stretch")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in (ROOT / "outputs" / "tables").glob(f"*_{ver}.csv"):
            z.write(p, p.name)
    st.download_button(tx("Model karşılaştırma ve SHAP tabloları (ZIP)", "Model comparison and SHAP tables (ZIP)"),
                       buf.getvalue(), f"model_tablolari_{ver}.zip", icon=":material/folder_zip:", width="stretch")


TOOLS = {"map": ("map", "Değer haritası", "Value map", tool_map),
         "fair": ("sell", "Adil fiyat", "Fair price", tool_fair),
         "search": ("search", "İlan arama", "Find deals", tool_search),
         "filter": ("filter_alt", "Filtrele", "Filter", tool_filter),
         "scenario": ("directions_subway", "Senaryolar", "Scenarios", tool_scenario),
         "index": ("bar_chart", "Fiyat endeksi", "Price index", tool_index),
         "update": ("upload", "Veri yükle", "Upload data", tool_update),
         "download": ("download", "İndir", "Download", tool_download)}


# ----------------------------------------------------------------------------- page 2: about
def page_about(ver, meta):
    st.markdown(f"""<div class="about-hero"><img src="{img('cay_hasadi.jpg')}" alt="">
        <div class="section"><div class="section-kicker">{tx("Proje hakkında", "About the project")}</div>
        <div class="section-title">{C.PROJECT_TITLE if lang() == "tr" else C.PROJECT_TITLE_EN}</div>
        <div class="section-sub">{C.COURSE} · {tx("Danışman", "Supervisor")}: <b>{C.SUPERVISOR}</b></div></div></div>""",
                unsafe_allow_html=True)
    st.markdown(tx(
        "Trabzon'un Ortahisar, Akçaabat ve Yomra ilçelerindeki 572 temizlenmiş *Satılık Arsa* ilanının TL/m² fiyatı; "
        "ilan bilgileri, Google Earth Engine uydu verileri ve OpenStreetMap erişilebilirlik ölçüleriyle (26 öznitelik) "
        "açıklandı. Üç makine öğrenmesi modeli mekânsal blok çapraz doğrulamayla karşılaştırıldı, en iyisi SHAP ile "
        "yorumlandı ve arsa değeri tüm çalışma alanı için 30 m çözünürlükte haritalandı.",
        "Land prices (TL/m²) of 572 cleaned *land for sale* listings in Ortahisar, Akçaabat and Yomra (Trabzon) are "
        "explained with 26 features: listing details, Google Earth Engine remote sensing and OpenStreetMap "
        "accessibility. Three machine-learning models were compared with spatial block cross-validation, the best "
        "one was explained with SHAP, and land value was mapped on a 30 m grid over the whole study area."))

    st.markdown(f"### {tx('Ekip', 'Team')}")
    for (name, no), (r_tr, r_en, w_tr, w_en), c in zip(C.MEMBERS, ROLES, st.columns(len(C.MEMBERS))):
        c.markdown(f"""<div class="card"><div class="member">{name}</div>
            <div style="color:#4a6c78;font-size:.88rem">{no}</div>
            <span class="role">{tx(r_tr, r_en)}</span><div style="font-size:.9rem">{tx(w_tr, w_en)}</div></div>""",
                   unsafe_allow_html=True)

    st.markdown(f"### {tx('Model', 'Model')}")
    a, b, c, d = st.columns(4)
    a.metric(tx("Seçilen model", "Selected model"), f"{meta['model']} {meta['version']}")
    b.metric("CV R² (log)", f"{meta['cv']['R2_log']:.3f}")
    c.metric("CV RMSE", f"{meta['cv']['RMSE_TL']:,.0f} TL/m²")
    d.metric(tx("Medyan % hata", "Median % error"), f"{meta['cv']['MAPE_%']:.0f} %")
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        comp = model_comparison(ver)
        if comp is not None:
            st.markdown(f"**{tx('3 modelin karşılaştırması (mekânsal 2 km blok CV, 5 kat)', 'Comparison of 3 models (spatial 2 km block CV, 5 folds)')}**")
            st.dataframe(comp, hide_index=True, width="stretch")
        st.caption(tx(f"Eğitim tarihi: {meta['date']} · {meta['n_train']} ilan · parametreler: {meta['params']}",
                      f"Trained: {meta['date']} · {meta['n_train']} listings · parameters: {meta['params']}"))
        st.markdown(f'<div class="note">{tx(
            "TL ölçeğindeki R² düşük çünkü az sayıda aşırı uç ilan (315 000 TL/m²’ye kadar) karesel hatayı domine ediyor. "
            "Log ölçeğinde model fiyat farklarının yaklaşık üçte ikisini açıklıyor.",
            "The TL-scale R² is low because a few extreme listings (up to 315,000 TL/m²) dominate the squared error. "
            "On the log scale the model explains about two thirds of the price variation.")}</div>',
                    unsafe_allow_html=True)
    with c2:
        shap_csv = ROOT / "outputs" / "tables" / f"shap_importance_{ver}.csv"
        if shap_csv.exists():
            import altair as alt
            names = {"log_m2": ("Parsel büyüklüğü", "Parcel size"), "night_lights": ("Gece ışıkları", "Night lights"),
                     "slope": ("Eğim", "Slope"), "dist_school": ("Okula uzaklık", "Distance to school"),
                     "dist_hospital": ("Hastaneye uzaklık", "Distance to hospital"),
                     "elevation": ("Yükseklik", "Elevation"), "dist_main_road": ("Ana yola uzaklık", "Distance to main road"),
                     "ndvi": ("Bitki örtüsü (NDVI)", "Vegetation (NDVI)"), "dist_coast": ("Kıyıya uzaklık", "Distance to coast"),
                     "dist_university": ("Üniversiteye uzaklık", "Distance to university")}
            sh = pd.read_csv(shap_csv, encoding="utf-8-sig", index_col=0)["mean_abs_shap"].nlargest(10).reset_index()
            sh.columns = ["f", "v"]
            sh["f"] = sh["f"].map(lambda f: tx(*names[f]) if f in names else f)
            st.markdown(f"**{tx('En etkili 10 öznitelik (ortalama |SHAP|)', 'Top 10 features (mean |SHAP|)')}**")
            st.altair_chart(alt.Chart(sh).mark_bar(color="#0a6fa8", cornerRadiusEnd=4, height=16).encode(
                x=alt.X("v:Q", title=None, axis=alt.Axis(grid=False, labels=False, ticks=False, domain=False)),
                y=alt.Y("f:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
                tooltip=[alt.Tooltip("f:N", title=tx("Öznitelik", "Feature")),
                         alt.Tooltip("v:Q", title="|SHAP|", format=".3f")]).properties(height=330),
                use_container_width=True)

    st.markdown(f"### {tx('Veri kaynakları', 'Data sources')}")
    st.markdown(tx(
        "- **İlanlar:** Emlakjet ve Hepsiemlak, 9 Aralık 2026 (ilan no, URL ve ada/parsel yayımlanmaz)\n"
        "- **Uydu verisi (Google Earth Engine):** Sentinel-2, Copernicus DEM GLO-30, NOAA VIIRS gece ışıkları, "
        "ESA WorldCover, JRC GHSL\n"
        "- **Vektör veri:** © OpenStreetMap katkıcıları (ODbL)\n"
        "- Uygulama çalışırken hiçbir dış API çağrılmaz; tüm hesaplar bu sunucuda yapılır.",
        "- **Listings:** Emlakjet and Hepsiemlak, 9 December 2026 (listing numbers, URLs and parcel ids are not published)\n"
        "- **Remote sensing (Google Earth Engine):** Sentinel-2, Copernicus DEM GLO-30, NOAA VIIRS night lights, "
        "ESA WorldCover, JRC GHSL\n"
        "- **Vector data:** © OpenStreetMap contributors (ODbL)\n"
        "- No external API is called while the app runs; all processing happens on this server."))
    st.markdown(f'<div class="note">ℹ️ {tx(
        "Bu sistemin sonuçları yalnızca yol göstericidir; lisanslı bir değerleme uzmanının hazırladığı resmî "
        "ekspertiz raporu yerine geçmez.",
        "Results are for guidance only and do not replace an official appraisal report by a licensed valuer.")}</div>',
                unsafe_allow_html=True)


def page_slides(ver, meta):
    p = ROOT / "presentation" / "sunum.html"
    if not p.exists():
        st.warning(tx("Sunum dosyası bulunamadı. `python presentation/build_viewer.py` ile oluşturun.",
                      "Presentation file not found. Build it with `python presentation/build_viewer.py`."))
        return
    html = presentation_html(p.stat().st_mtime)
    st.caption(tx("Slaytlar arasında ← → tuşları ya da alttaki oklarla geçin. N tuşu konuşmacı notlarını açar.",
                  "Use ← → or the arrows below to move between slides. N opens the speaker notes."))
    st.iframe(html, height=640)
    st.download_button(tx("Sunumu indir (HTML, tam ekran)", "Download the presentation (HTML, full screen)"),
                       html.encode("utf-8"), "trabzon_arsa_sunum.html", "text/html", icon=":material/slideshow:")


@st.cache_data(show_spinner=False)
def presentation_html(mtime: float):
    return (ROOT / "presentation" / "sunum.html").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main():
    page = topbar()
    ver = registry()["current"]
    meta = model_and_meta()[1]
    if page == "about":
        page_about(ver, meta)
    elif page == "slides":
        page_slides(ver, meta)
    else:
        page_home(ver, meta)
    footer()


main()

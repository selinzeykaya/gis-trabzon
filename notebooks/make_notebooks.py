"""Create the project notebooks (run once; then execute them with nbconvert)."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd, numpy as np, geopandas as gpd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
pd.set_option('display.max_columns', 60); pd.set_option('display.width', 200)"""

NB = {
    "01_veri_ve_on_isleme.ipynb": [
        ("md", "# 1 · Veri toplama ve ön işleme\nTrabzon (Ortahisar, Akçaabat, Yomra) satılık arsa ilanları. "
               "İlan No ve URL bu depoda **yoktur** (raporun gizli eki)."),
        ("code", SETUP),
        ("code", "raw = pd.read_csv(ROOT/'data/raw/value_points_raw.csv')\nprint(raw.shape)\nraw.head()"),
        ("md", "## Temizlik kuralları ve elenen ilanlar"),
        ("code", "sa = raw[raw.calisma_alani]\nprint('çalışma alanı:', len(sa), '· modelde:', sa.model_kullan.sum())\n"
                 "sa.eleme_nedeni.str.split('; ').explode().value_counts()"),
        ("md", "## Hedef değişken: birim fiyat (TL/m²)"),
        ("code", "m = sa[sa.model_kullan]\nfig, ax = plt.subplots(1, 2, figsize=(12, 4))\n"
                 "m.unit_tl_m2.plot.hist(bins=50, ax=ax[0], title='unit_tl_m2'); np.log(m.unit_tl_m2).plot.hist(bins=50, ax=ax[1], title='log(unit_tl_m2)')\n"
                 "m.groupby('imar_grup').unit_tl_m2.describe().round(0)"),
        ("code", "m.groupby('ilce').unit_tl_m2.agg(['count', 'median']).round(0)"),
        ("md", "## Emsal ve gabari eksikliği"),
        ("code", "sa[['kaks_emsal', 'gabari']].notna().sum()"),
    ],
    "02_oznitelikler_gee_osm.ipynb": [
        ("md", "# 2 · Öznitelik hazırlama (GEE + OSM)\nUydu rasterları bir kez GEE'den indirildi "
               "(`src/gee_export.py`, `src/gee_worldcover.py`); OSM katmanları `src/osm_layers.py` ile. "
               "Uygulama yalnızca bu yerel dosyaları kullanır."),
        ("code", SETUP + "\nimport features as F"),
        ("code", "pd.DataFrame(F.FEATURE_INFO, index=['birim', 'kaynak', 'tarih', 'çözünürlük']).T"),
        ("md", "## Her ilan için öznitelikleri hesapla (tek fonksiyon: eğitim, ızgara ve uygulama için aynı)"),
        ("code", "vp = pd.read_csv(ROOT/'data/processed/value_points.csv')\nfeats = F.compute_features(vp)\nfeats.describe().T.round(3)"),
        ("md", "## Uydu katmanları"),
        ("code", "import rasterio\nfig, axes = plt.subplots(2, 4, figsize=(18, 8))\n"
                 "for ax, n in zip(axes.flat, ['ndvi','ndbi','mndwi','night_lights','elevation','slope','built_share','road_density']):\n"
                 "    with rasterio.open(ROOT/f'data/layers/rasters_focal/{n}.tif') as s: a = s.read(1)\n"
                 "    im = ax.imshow(a, cmap='viridis', vmin=np.nanpercentile(a, 2), vmax=np.nanpercentile(a, 98)); ax.set_title(n); ax.axis('off'); fig.colorbar(im, ax=ax, shrink=.7)\n"
                 "plt.tight_layout()"),
        ("code", "display(Markdown(open(ROOT/'data/processed/data_dictionary.md', encoding='utf-8').read()))"),
    ],
    "03_mekansal_otokorelasyon.ipynb": [
        ("md", "# 3 · Mekânsal otokorelasyon: Global Moran's I ve LISA"),
        ("code", SETUP),
        ("code", "print(json.dumps(json.load(open(ROOT/'data/processed/moran.json', encoding='utf-8')), indent=2, ensure_ascii=False))"),
        ("code", "Image(filename=str(ROOT/'outputs/figures/lisa_map.png'))"),
        ("md", "Moran's I ≈ 0.53 (p = 0.001): arsa fiyatları güçlü biçimde kümelenmiş. Bu nedenle model doğrulamasında "
               "rastgele değil **mekânsal blok** çapraz doğrulama kullanılır."),
    ],
    "04_model_egitimi_ve_shap.ipynb": [
        ("md", "# 4 · Model geliştirme, ayarlama ve test\nRandomForest, XGBoost, LightGBM × 3 parametre seti; "
               "2 km bloklarla 5 katlı GroupKFold (mekânsal CV). Hedef: log(TL/m²)."),
        ("code", SETUP + "\nimport train as T, features as F"),
        ("code", "T.PARAM_GRID"),
        ("md", "## Mekânsal bloklar"),
        ("code", "d = pd.read_csv(ROOT/'data/processed/regression_dataset.csv')\ng = T.spatial_blocks(d.x, d.y)\n"
                 "print('blok sayısı:', len(set(g)))\nplt.figure(figsize=(7, 5)); plt.scatter(d.x, d.y, c=pd.factorize(g)[0] % 20, cmap='tab20', s=8); plt.title('2 km mekânsal bloklar'); plt.axis('equal')"),
        ("md", "## Tüm denemeler (kayıtlı model sürümünün sonuçları)"),
        ("code", "ver = T.registry()['current']\npd.read_csv(ROOT/f'outputs/tables/cv_all_trials_{ver}.csv').round(3)"),
        ("md", "## Model karşılaştırma tablosu (her algoritmanın en iyi ayarı)"),
        ("code", "pd.read_csv(ROOT/f'outputs/tables/model_comparison_{ver}.csv').drop(columns='params').round(3)"),
        ("code", "meta = T.registry()['versions'][-1]\nprint('Seçilen:', meta['model'], meta['params'])\nmeta['cv']"),
        ("md", "## Gözlenen ve tahmin edilen (mekânsal CV, ilanı görmemiş model)"),
        ("code", "cv = pd.read_csv(ROOT/f'outputs/tables/cv_predictions_{ver}.csv')\nplt.figure(figsize=(5, 5)); plt.loglog(cv.observed, cv.predicted_cv, '.', alpha=.5)\n"
                 "lim = [cv.observed.min(), cv.observed.max()]; plt.plot(lim, lim, 'k--'); plt.xlabel('gözlenen TL/m²'); plt.ylabel('tahmin TL/m²')"),
        ("md", "## SHAP açıklaması"),
        ("code", "Image(filename=str(ROOT/f'outputs/figures/shap_summary_{ver}.png'))"),
        ("code", "pd.read_csv(ROOT/f'outputs/tables/shap_importance_{ver}.csv').head(15)"),
    ],
    "05_arazi_degeri_haritasi.ipynb": [
        ("md", "# 5 · Arazi değeri haritalama (30 m ızgara)\nReferans parsel: Konut imarlı, 500 m², müstakil tapu."),
        ("code", SETUP + "\nimport train as T"),
        ("code", "ver = T.registry()['current']\nImage(filename=str(ROOT/f'outputs/figures/land_value_map_{ver}.png'))"),
        ("code", "json.load(open(ROOT/f'outputs/maps/overlay_{ver}.json', encoding='utf-8'))"),
        ("code", "L = pd.read_csv(ROOT/f'outputs/maps/listings_predicted_{ver}.csv')\nL[L.model_kullan].degerlendirme.value_counts()"),
    ],
}


for name, cells in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c) if t == "md" else nbf.v4.new_code_cell(c) for t, c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / name)
    print("created", name)

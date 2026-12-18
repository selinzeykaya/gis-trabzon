"""Project-wide settings. Edit the group members here: README, app and report read them."""

PROJECT_TITLE = "Trabzon Arsa Değeri Tahmini ve Karar Destek Sistemi"
PROJECT_TITLE_EN = "Machine-Learning Land Valuation and Decision Support System for Trabzon"
COURSE = "CME434 Geographic Information Systems, Karabük University"
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"

MEMBERS = [
    ("Sena Öz", "2210213019"),
    ("Sudenas Baran", "2210213021"),
    ("Zeynep Selin Kaya", "2210213060"),
]

HOSTED_URL = "https://<app-adresi>.streamlit.app"  # TODO after deployment
ZENODO_DOI = "10.5281/zenodo.XXXXXXX"  # TODO after Zenodo release

CRS_PROJECTED = "EPSG:32637"  # WGS 84 / UTM zone 37N
CRS_GEOGRAPHIC = "EPSG:4326"
GRID_SIZE_M = 30
FEATURE_BUFFER_M = 100  # radius for "mean around each point"
FAIR_PRICE_BAND = 0.15  # ±15 %

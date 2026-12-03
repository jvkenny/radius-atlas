# Radius

by JVK News Atlas

Pick a radius, move a circle over the Earth, and see who lives inside it: population, language,
religion, ethnic group, income, inequality, human development, age, climate and more.

Everything is computed in the browser from a 5-arc-minute (about 9 km) global grid. There is no server.

## Run it

    python3 -m http.server 8657 --directory web

## Rebuild the data

Raw downloads go in `raw/` (not committed). Then:

    uv run pipeline/aggregate_pop.py     # GHS-POP 30 arc-second -> 5 arc-minute
    uv run pipeline/build.py             # population, countries, national tables, GDP grid
    uv run pipeline/build_urban.py       # city / town / rural shares
    uv run pipeline/build_grids.py       # GNI, Gini, climate
    uv run pipeline/build_language.py    # language zones
    uv run pipeline/build_ethnicity.py   # ethnic-group zones

## How the numbers are made

- **Local** figures vary inside countries: population, GDP and GNI per person, Gini, city/town/rural
  share, climate.
- **Language** and **ethnic group** are modelled: national totals are spread across mapped group areas
  by iterative proportional fitting. They are estimates, not census counts, and they are weakest in
  big cities and where group areas overlap.
- Everything else is a **national** value, weighted by each country's share of the people in the circle.

## Data and licences

| Data | Source | Licence |
|---|---|---|
| Population | GHSL GHS-POP R2023A, epoch 2025 (European Commission, JRC) | reuse with attribution |
| City / town / rural | GHSL GHS-SMOD R2023A, epoch 2025 | reuse with attribution |
| GDP per person | Kummu, Kosonen & Masoumzadeh Sayyar, gridded GDP per capita PPP v4 (Zenodo 18429133) | CC BY 4.0 |
| GNI per person, Gini | Chrisendo, Kummu et al., subnational Gini and GNI (Zenodo 16410778) | CC BY 4.0 |
| Climate | Beck et al. 2023, Köppen-Geiger 1991–2020 | CC BY 4.0 |
| Language areas | Glottography, `asher2007world` (doi:10.5281/zenodo.15287257), from Asher & Moseley (eds.) 2007, *Atlas of the World's Languages* | CC BY 4.0 |
| Ethnic groups | EPR dataset family 2021: Vogt et al. 2015 (J. Conflict Resolution 59(7)); GeoEPR: Wucherpfennig et al. 2011 (Conflict Management and Peace Science 28(5)) | **CC BY-NC-SA 4.0** |
| HDI, life expectancy, schooling, gender inequality | UNDP Human Development Report 2025 | CC BY 3.0 IGO |
| National language, religion, ethnic and social figures | CIA World Factbook (archived JSON, factbook/factbook.json) | public domain |
| Countries, cities | Natural Earth | public domain |
| Basemap | Haust Canvas style; tiles by OpenFreeMap, © OpenMapTiles, © OpenStreetMap contributors | ODbL (data) |

The files `web/data/eth_zone.u16.gz` and `web/data/eth_zones.json` are derived from the EPR data and
carry its CC BY-NC-SA 4.0 licence: non-commercial use only, share alike.

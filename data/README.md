# Case-study data (hand-downloaded, weeks 1-2)

Per the build order, the integration stages are developed on hand-downloaded open data before any agent does acquisition. Put files in `data/raw/`; this folder's contents are git-ignored.

For each file, record in `data/raw/SOURCES.md`: URL, download date, licence shown on the page, row count, and whether it duplicates another file.

## Case 1: Delhi house prices
| File | Where | Role | Notes |
|---|---|---|---|
| `delhi_magicbricks.csv` | Kaggle, search "MagicBricks Delhi house price" (1,259 rows × 11 cols: Area, BHK, Bathroom, Furnishing, Locality, Parking, Price, Status, Transaction, Type, Per_Sqft) | entity | `Per_Sqft` = Price / Area: the known leakage test (E10). Check the licence on the Kaggle page. |
| a 2nd Delhi/NCR sale-listing dataset | Kaggle, search "Delhi NCR real estate" | entity | Check whether it is a re-upload of the same scrape before treating it as independent. |
| `delhi_metro_stations.geojson` | Overpass Turbo, query `railway=station` + `station=subway` in Delhi | context (join on coordinates) | ODbL licence, attribute OpenStreetMap. |
| `delhi_circle_rates` (PDF/HTML) | revenue.delhi.gov.in, colony categories A-H | context (join on locality) | Government source (authority 1.0). Same colony name can sit in different categories in different districts. |
| locality coordinates | Nominatim/OSM geocoding of locality names | context | Respect the Nominatim usage policy (1 request per second, cache results). |

## Case 2: Laptop prices
| File | Where | Role | Notes |
|---|---|---|---|
| `laptop_price.csv` | Kaggle "Laptop Price" (Muhammet Varlı), ~1,303 rows, prices in EUR | entity | About 2018 data: exercises currency normalisation and recency weighting. |

## Out of scope
Live scraping of 99acres, MagicBricks or Housing.com (decision D4).

## Cases 3-5: UCI Machine Learning Repository (CC BY 4.0, no login)
Download, then extract only the listed files into `data/raw/` under these names (registered in `data/sources.json`):

| Save as | From | Inside the zip |
|---|---|---|
| `uci_bank_marketing.csv` | https://archive.ics.uci.edu/static/public/222/bank+marketing.zip | `bank.zip` → `bank-full.csv` (`;`-separated) |
| `uci_bike_sharing_day.csv` | https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip | `day.csv` |
| `uci_wine_red.csv`, `uci_wine_white.csv` | https://archive.ics.uci.edu/static/public/186/wine+quality.zip | `winequality-red.csv`, `winequality-white.csv` (`;`-separated) |

Citations: Moro, Rita & Cortez (2014), doi:10.24432/C5K306 · Fanaee-T (2013), doi:10.24432/C5W894 · Cortez et al. (2009), doi:10.24432/C56S3T.

## Hazard-suite additions
| Save as | From | Notes |
|---|---|---|
| `uci_hotel_bookings_tidytuesday.csv` | https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv (16.9 MB) | Antonio, Almeida & Nunes (2019), *Data in Brief*. Open-access article; **verify the dataset licence before publishing**. `reservation_status` / `reservation_status_date` are set after the outcome. |
| `uci_student_math.csv`, `uci_student_portuguese.csv` | https://archive.ics.uci.edu/static/public/320/student+performance.zip → `student.zip` → `student-mat.csv`, `student-por.csv` (`;`-separated) | Cortez & Silva (2008), doi:10.24432/C5TG7T, CC BY 4.0. G1/G2 are same-year term grades. |

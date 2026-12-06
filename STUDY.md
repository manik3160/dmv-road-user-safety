# Pedestrian and cyclist fatalities in India

Data Mining and Visualization | Manik | IIIT Sonepat

## Sources

Ministry of Road Transport and Highways, Road Accidents in India 2023, Annexure 29 and Table 4.4. https://morth.gov.in/backend/documents/uploaded/Road-Accident-in-India-2023-Publications.pdf

Lok Sabha unstarred question 1939, 30 July 2026, Annexure II (2021–23 columns). https://www.sansad.in/getFile/lsapps/loksabhaquestions/annex/188/AU1939_spQtse.pdf

The CSV and JSON inputs contain transcribed State/UT totals. The join checks duplicates, arithmetic and agreement across tables. Orissa is standardized to Odisha. Kerala includes some other road users in its pedestrian category.

## Reproduce

From this directory, using Python 3.12:

    python -m pip install -r requirements.txt
    python analysis.py

Open dashboard.svg for the vector chart. Running the script also produces a 300 dpi PNG and joined.csv. output.txt contains the reference console run. The small holdout is an educational benchmark; results describe aggregate jurisdictions.

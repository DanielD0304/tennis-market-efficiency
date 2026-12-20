"""Ortswechsel und Luftlinien für die Diagnose #135. Keine Koordinaten von Spielern."""
import math
import unicodedata
from collections import defaultdict

import pandas as pd

# In den Tennisdaten stehen IOC-Codes, GeoNames nutzt ISO. Übrige Codes über ISO-3.
_IOC = dict(BUL='BG', CHI='CL', CRO='HR', GER='DE', KSA='SA', MON='MC', NED='NL',
            POR='PT', SLO='SI', SUI='CH', UAE='AE')


def city(value):
    """Ortsname wie in tennis-data, unabhängig von Akzenten und Schreibweise."""
    if pd.isna(value):
        return ''
    text = unicodedata.normalize('NFKD', str(value)).casefold()
    key = ''.join(c for c in text if c.isalnum())
    return {'queensclub': 'london', 'newyorkcity': 'newyork'}.get(key, key)


def resolve(venues, geo):
    """Nur eindeutige Treffer im Land. Hauptname hat Vorrang vor Alternativnamen."""
    iso = {v['iso3']: k for k, v in geo.get_countries().items()}
    iso.update(_IOC)
    wanted = {(iso[ioc], place): (ioc, place) for ioc, place in venues if ioc in iso and place}
    direct, alternate = defaultdict(dict), defaultdict(dict)
    for row in geo.get_cities().values():
        country = row['countrycode']
        key = country, city(row['name'])
        if key in wanted:
            direct[key][row['geonameid']] = (row['latitude'], row['longitude'])
        for name in row['alternatenames']:
            key = country, city(name)
            if key in wanted:
                alternate[key][row['geonameid']] = (row['latitude'], row['longitude'])
    coords = {}
    for key, venue in wanted.items():
        candidates = direct[key] or alternate[key]
        if len(candidates) == 1:
            coords[venue] = next(iter(candidates.values()))
    return coords


def coordinates(venues):
    """Optionale lokale Städtedaten für #135, keine Online-Abfrage je Match."""
    try:
        import geonamescache
    except ImportError as exc:
        raise SystemExit('Für #135 bitte geonamescache==3.0.2 installieren.') from exc

    return resolve(venues, geonamescache.GeonamesCache(min_city_population=5000))


def distance(a, b):
    """Großkreis zwischen Stadtmittelpunkten in km."""
    if a is None or b is None:
        return math.nan
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2 +
         math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(min(1., h)))

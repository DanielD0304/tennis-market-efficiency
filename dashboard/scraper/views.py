from data_processing.predictor import get_predictor
from data_processing.value import add_predictions, aggregate_tennis, value_bets
from django.shortcuts import render

from .sites import TENNIS_SITES, scrape_all_sites

SURFACES = ['Hard', 'Clay', 'Grass', 'Carpet']
# Auto: pro Match aus dem laufenden Turnier der Spieler (MatchPredictor.surface_for), sonst Override
AUTO = 'Auto'


def tennis_value_bets(request):
    surface = request.GET.get('surface', AUTO)
    if surface not in SURFACES:
        surface = AUTO
    try:
        min_ev = float(request.GET.get('min_ev', 1.05))
    except ValueError:
        min_ev = 1.05

    matches = aggregate_tennis(scrape_all_sites(TENNIS_SITES, n_outcomes=2))

    error = None
    try:
        add_predictions(matches, get_predictor(), None if surface == AUTO else surface)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    return render(request, 'scraper/tennis.html', {
        'matches': matches,
        'bets': value_bets(matches, min_ev),
        'surface': surface,
        'surfaces': [AUTO] + SURFACES,
        'min_ev': min_ev,
        'error': error,
    })


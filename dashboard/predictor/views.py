from datetime import date

from data_processing.predictor import get_predictor
from django.http import JsonResponse
from django.shortcuts import render

SURFACES = ['Hard', 'Clay', 'Grass', 'Carpet']
# Auto: Untergrund aus dem Turniernamen bzw. dem laufenden Turnier der Spieler (MatchPredictor.surface_for)
AUTO = 'Auto'


def predict_match(request):
    """
    Interface zum Live-Modell (config.live_model): zwei Spieler + Untergrund (oder Auto über das Turnier) + Datum
    -> Siegwahrscheinlichkeit, faire Quoten, H2H und aktuelle Form beider Spieler.
    """
    player_a = request.GET.get('a', '').strip()
    player_b = request.GET.get('b', '').strip()
    tournament = request.GET.get('t', '').strip()
    surface = request.GET.get('surface', AUTO)
    if surface not in SURFACES:
        surface = AUTO
    try:
        match_date = date.fromisoformat(request.GET.get('date', ''))
    except ValueError:
        match_date = date.today()

    context = {
        'a': player_a, 'b': player_b, 't': tournament, 'surface': surface, 'surfaces': [AUTO] + SURFACES,
        'date': match_date.isoformat(), 'match_date': match_date,
        'players': [], 'errors': [], 'result': None,
    }

    try:
        predictor = get_predictor()
    except Exception as e:
        context['model_error'] = f"{type(e).__name__}: {e}"
        return render(request, 'predictor/predict.html', context)

    context['players'] = sorted(set(predictor.players.values()))
    context['data_until'] = predictor.last_match_date.date()
    context['data_age'] = max((date.today() - context['data_until']).days, 0)

    if not (player_a and player_b):
        return render(request, 'predictor/predict.html', context)

    # Beide Namen gemeinsam: bei Namensvettern auf ATP und WTA entscheidet die Tour des Gegners (#124)
    resolved = dict(zip('ab', predictor.resolve_pair(player_a, player_b)))
    for field, name in (('a', player_a), ('b', player_b)):
        if resolved[field] is None:
            context['errors'].append({'name': name, 'suggestions': predictor.search(name)})

    if context['errors']:
        return render(request, 'predictor/predict.html', context)
    if resolved['a'] == resolved['b']:
        context['errors'].append({'name': player_b, 'suggestions': [], 'same': True})
        return render(request, 'predictor/predict.html', context)

    # Mit der gemeinsamen Tour, damit predict die aufgelösten Namen nicht erneut anders auflöst
    pred = predictor.predict(resolved['a'], resolved['b'], surface=None if surface == AUTO else surface,
                             match_date=match_date, tournament=tournament or None,
                             tour=predictor.shared_tour(resolved['a'], resolved['b']))
    wins_a, wins_b = predictor.h2h_record(resolved['a'], resolved['b'])
    context['result'] = {
        'pred': pred,
        'pct_a': round(100 * pred.prob_a, 1),
        'pct_b': round(100 * pred.prob_b, 1),
        'fair_a': 1 / pred.prob_a if pred.prob_a > 0 else None,
        'fair_b': 1 / pred.prob_b if pred.prob_b > 0 else None,
        'h2h': (wins_a, wins_b),
        'info_a': predictor.player_info(resolved['a'], pred.surface),
        'info_b': predictor.player_info(resolved['b'], pred.surface),
    }
    return render(request, 'predictor/predict.html', context)


def matchup(request):
    """Small JSON response for the dashboard's custom matchup dialog."""

    a, b = (request.GET.get(k, '').strip() for k in ('a', 'b'))
    surface = request.GET.get('surface')
    try:
        predictor = get_predictor()
        pred = predictor.predict(a, b, surface=surface if surface in SURFACES else None)
    except (FileNotFoundError, ImportError):
        return JsonResponse({'error': 'Local model files or dependencies are missing.'})
    if not pred:
        return JsonResponse({'error': 'Choose two different players with local match history.'})
    return JsonResponse(dict(a=pred.player_a, b=pred.player_b, p=pred.prob_a, model=pred.model,
                             surface=pred.surface, warnings=pred.warnings, date=predictor.last_match_date.date(),
                             h2h=predictor.h2h_record(pred.player_a, pred.player_b)))

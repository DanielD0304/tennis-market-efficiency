import time
from datetime import datetime
from django.http import JsonResponse
from django.views.decorators.cache import cache_page
from django.shortcuts import render
from django.views.decorators.gzip import gzip_page

from .archive import archive
from .schedule import BERLIN, forecast, schedule
from .views import predict_match


def home(request):
    if 'a' in request.GET or 'b' in request.GET:
        return predict_match(request)
    return render(request, 'predictor/center.html', {'today': datetime.now(BERLIN).date().isoformat()})


@cache_page(60)
@gzip_page
def history(request):
    results, _, _, _, source = archive(datetime.now(BERLIN).date())
    return JsonResponse(dict(results=results, source=source), json_dumps_params={'separators': (',', ':')})


def upcoming(request):
    rows, failed = schedule(int(time.time() // 60))
    _, ratings, players, courts, _ = archive(datetime.now(BERLIN).date())
    return JsonResponse(dict(matches=[forecast(r, ratings, players, courts) for r in rows], failed=failed))

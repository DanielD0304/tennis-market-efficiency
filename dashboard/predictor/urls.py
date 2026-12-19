from django.urls import path
from . import center, views

urlpatterns = [
    path('', center.home, name='center'),
    path('api/history/', center.history),
    path('api/schedule/', center.upcoming),
    path('api/matchup/', views.matchup),
    path('predict/', views.predict_match, name='predict_match'),
]

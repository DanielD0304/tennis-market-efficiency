from django.urls import path
from . import views

urlpatterns = [
    path('tennis/', views.tennis_value_bets, name='tennis_value_bets'),
]
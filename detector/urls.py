from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("detect/", views.detect, name="detect"),
    path("history/", views.history, name="history"),
    path("results/", views.results, name="results"),
    path("about/", views.about, name="about"),
]

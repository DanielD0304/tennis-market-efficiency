"""Gemeinsames Predictor-Fake für die Value-Logik und die Tennis-Seite (test_value, test_django)."""
from src.predict import Prediction


class FakePredictor:
    """Liefert p für Spieler A, None, wenn ein Name aus none_for im Match steht; merkt sich die Untergründe."""

    def __init__(self, p=0.5, none_for=()):
        self.p, self.none_for, self.surfaces = p, none_for, []

    def predict(self, a, b, surface):
        self.surfaces.append(surface)
        if any(n in a + b for n in self.none_for):
            return None
        return Prediction(a, b, self.p, 1 - self.p, 20, 20)

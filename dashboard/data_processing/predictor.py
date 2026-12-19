import threading
import time

# Reload local state daily without changing the research archive.
MAX_AGE_SECONDS = 24 * 3600

_lock = threading.Lock()
_cached = None
_loaded_at = 0.0


def get_predictor():
    global _cached, _loaded_at
    with _lock:
        if _cached is None or time.time() - _loaded_at > MAX_AGE_SECONDS:
            # Import hier, damit Django (manage.py check, Tests) auch ohne pandas/lightgbm startet.
            from src.predict import MatchPredictor
            _cached = MatchPredictor(read_only=True)
            _loaded_at = time.time()
        return _cached

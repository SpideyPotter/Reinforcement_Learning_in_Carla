"""Validated host-side feedback tuning. No firmware settings are changed."""
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name('ffb_settings.json')
LIMITS = {
    'strength': (0., 1.),
    'centering': (0., 2.),
    'damping': (0., 3.),
    'speed_effect': (0., 2.),
    'neutral_degrees': (0., 5.),
}


@dataclass(frozen=True)
class ForceSettings:
    strength: float = 1.
    centering: float = 1.
    damping: float = 1.
    speed_effect: float = 1.
    neutral_degrees: float = 0.5

    def __post_init__(self):
        for name, (low, high) in LIMITS.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be between {low} and {high}')

    def blend(self, target, alpha):
        return ForceSettings(**{
            f.name: getattr(self, f.name) + alpha * (getattr(target, f.name) - getattr(self, f.name))
            for f in fields(self)
        })


def load_settings(path=DEFAULT_PATH):
    path = Path(path)
    if not path.exists():
        return ForceSettings()
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or document.get('version') != 1:
        raise ValueError('Unsupported feedback settings file')
    return ForceSettings(**document['settings'])


def save_settings(settings, path=DEFAULT_PATH):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps({'version': 1, 'settings': asdict(settings)}, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)

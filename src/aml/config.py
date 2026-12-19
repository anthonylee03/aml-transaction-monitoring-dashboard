"""Read the fixed operating point shared by both cohorts."""

import json
from pathlib import Path
from types import MappingProxyType

TH = MappingProxyType(
    json.loads(Path(__file__).with_name("thresholds.json").read_text())
)

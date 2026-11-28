from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import math
import os
import sys

ROOT = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
MODELS = (ROOT if getattr(sys, "frozen", False) else ROOT.parent) / "ai_models"
DATA = Path(os.getenv("LOCALAPPDATA", Path.home() / ".local" / "share")) / "OOH Intelligence"
WEIGHTS = dict(zip(("Sharpness", "Visibility", "Composition", "Context",
                    "Lighting", "Prominence", "Obstruction", "Presentation"),
                   (20, 25, 10, 20, 5, 10, 5, 5)))
MODES = ("Fast", "Balanced", "Deep Analysis")
LEGACY_CAMPAIGN_FORMAT_SIZE = "Campaign → OOH Format → Relevant Size"
ORGANIZATIONS = ("Campaign → Artwork → OOH Format", "Artwork → OOH Format",
                 "OOH Format → Artwork", "Campaign → OOH Format", "OOH Format only", "Orientation only")
MEMORY_PROFILES = ("Auto", "Low", "Standard")
DEFAULT_HEIC_EXPORT = "JPEG"
SETTINGS_VERSION = 2
FORMATS = {
    "Unipole": ["unipole", "single wide highway billboard on one tall pole"],
    "Double Unipole": ["double unipole", "two highway billboard faces on pole structures"],
    "Megacom": ["megacom", "large landscape rectangular freestanding roadside advertising panel"],
    "Mupi": ["mupi", "vertical freestanding illuminated sidewalk poster advertising kiosk"],
    "Street Furniture": ["street furniture", "advertisement in a bus shelter or sidewalk bench"],
    "Lamppost Banner": ["lamppost banner", "vertical advertising banner attached to a street lamp"],
    "Bridge Banner": ["bridge banner", "long banner mounted across a road overpass"],
    "Rooftop Billboard": ["rooftop billboard", "advertising billboard erected on a roof"],
    "Wall Billboard": ["wall billboard", "rigid outdoor advertising panel mounted on a building wall"],
    "Large Format Billboard": ["large format billboard", "large conventional rectangular outdoor billboard"],
    "Digital Billboard": ["digital billboard", "large electronic billboard next to a road"],
    "Digital LED Screen": ["digital led screen", "large LED advertising screen in a public plaza"],
    "Digital Street Furniture": ["digital street furniture", "digital sidewalk advertising kiosk"],
    "Building Wrap": ["building wrap", "large printed advertising fabric covering a building facade"],
    "Hoarding": ["hoarding", "advertising panels along a construction site fence"],
    "Mall Advertising": ["mall advertising", "installed advertisement inside a shopping mall"],
    "Airport Advertising": ["airport advertising", "installed advertisement inside an airport terminal"],
    "Transit Advertising": ["transit advertising", "advertisement on a bus train or transit platform"],
    "Other OOH Formats": ["other ooh", "installed unconventional outdoor advertisement"],
}

@dataclass
class Settings:
    threshold: int = 75
    confidence: int = 60
    sensitivity: int = 5
    traffic: int = 100
    auto_export: bool = True
    gpu: bool = True
    report: str = "JSON"
    heic_export: str = DEFAULT_HEIC_EXPORT
    mode: str = "Balanced"
    match_threshold: int = 85
    campaign: str = ""
    organization: str = ORGANIZATIONS[0]
    multi_artwork: bool = False
    diversity: bool = False
    workers: int = 0
    memory: str = "Auto"
    theme: str = "Dark"
    output: str = ""
    weights: dict = field(default_factory=lambda: WEIGHTS.copy())
    formats: dict = field(default_factory=lambda: {k: list(v) for k, v in FORMATS.items()})

    def validate(self):
        for name, limit in (("threshold", 100), ("confidence", 100), ("sensitivity", 16), ("traffic", 200),
                            ("match_threshold", 100), ("workers", 8)):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= limit:
                raise ValueError(f"{name.capitalize()} must be between 0 and {limit}.")
        if (not isinstance(self.weights, dict) or set(self.weights) != set(WEIGHTS) or
            any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in self.weights.values()) or
            not sum(self.weights.values())):
            raise ValueError("Use finite nonnegative weights with a positive total.")
        if not isinstance(self.formats, dict) or not self.formats or any(
            not isinstance(k, str) or not k.strip() or k.casefold() == "unclassified" or
            not isinstance(v, list) or not v or any(not isinstance(a, str) or not a.strip() for a in v)
            for k, v in self.formats.items()
        ):
            raise ValueError("Each format needs a name and at least one alias or visual description.")
        if self.match_threshold < 85:
            raise ValueError("Strict artwork verification uses a minimum score of 85.")
        if self.mode not in MODES or self.organization not in ORGANIZATIONS or self.memory not in MEMORY_PROFILES:
            raise ValueError("Choose valid processing, organization and memory preferences.")
        if self.heic_export not in ("Original", "JPEG", "PNG"):
            raise ValueError("Choose Original, JPEG or PNG for HEIC export.")
        if self.report not in ("None", "JSON", "CSV", "HTML") or self.theme not in ("Dark", "Light"):
            raise ValueError("Choose a supported report and theme.")
        if (any(type(v) is not bool for v in (self.auto_export, self.gpu, self.diversity, self.multi_artwork)) or
                not isinstance(self.output, str) or not isinstance(self.campaign, str)):
            raise ValueError("Invalid preferences.")
        return self

    @classmethod
    def load(cls, folder=DATA):
        try:
            values = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
            if not isinstance(values, dict):
                raise TypeError("Settings must contain a JSON object.")
            version = values.pop("_settings_version", None)
            if version is None and values.get("heic_export") == "Original":
                # 2.0 saved Original by default. Restore the agreed JPEG behavior.
                values["heic_export"] = DEFAULT_HEIC_EXPORT
            if values.get("organization") == LEGACY_CAMPAIGN_FORMAT_SIZE:
                values["organization"] = "Campaign → OOH Format"
            return cls(**values).validate()
        except FileNotFoundError:
            return cls()

    def save(self, folder=DATA):
        self.validate()
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / "settings.tmp"
        values = dict(asdict(self), _settings_version=SETTINGS_VERSION)
        partial.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
        partial.replace(folder / "settings.json")

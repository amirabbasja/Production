from dataclasses import dataclass
import re
import tomllib


@dataclass(frozen=True)
class Profile:
    id: int
    name: str
    line_length: int
    skip_magic_trailing_comma: bool
    quote_style: str = "single"

    def manifest_settings(self):
        # Schema 1 originally implied single quotes. Keep old archives verifiable.
        settings = vars(self).copy()
        if self.quote_style == "single":
            settings.pop("quote_style")
        return settings


def load_profiles(directory):
    profiles = {}
    names = set()
    for path in sorted(directory.glob("*.toml")):
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        data.setdefault("quote_style", "single")
        fields = Profile.__annotations__.keys()
        if data.keys() != fields:
            raise ValueError(
                f"{path.name}: unsupported {sorted(data.keys() - fields)}, missing {sorted(fields - data.keys())}"
            )
        p = Profile(**data)
        if type(p.id) is not int or p.id <= 0:
            raise ValueError(f"{path.name}: expected positive ID")
        if not isinstance(p.name, str) or not re.fullmatch("[a-z][a-z0-9_-]*", p.name):
            raise ValueError(f"{path.name}: expected lowercase profile name")
        if p.id in profiles or p.name in names:
            raise ValueError(f"{path.name}: duplicate profile ID or name")
        if type(p.line_length) is not int or not 1 <= p.line_length <= 320:
            raise ValueError(
                f"{path.name}: line_length must be an integer from 1 to 320"
            )
        if type(p.skip_magic_trailing_comma) is not bool:
            raise ValueError(f"{path.name}: skip_magic_trailing_comma must be boolean")
        if p.quote_style not in ("single", "double", "preserve"):
            raise ValueError(
                f"{path.name}: quote_style must be single, double or preserve"
            )
        profiles[p.id] = p
        names.add(p.name)
    if not profiles:
        raise ValueError("No TOML profiles found")
    return dict(sorted(profiles.items()))

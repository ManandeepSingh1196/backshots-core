"""Every name that 0.3.0 renamed or removed, with its replacement.

This is the one module that spells the pre-0.3 names in full (they name a country, which the
rest of the library must not), so config loading, tax plugins and the run reader can recognise
them and say what replaced them. tests/unit/test_no_country_names.py exempts exactly this file.
"""

import re
from collections.abc import Mapping
from typing import Final

# costs.tax.model values -> the model that replaced them
RENAMED_TAX_MODELS: Final = {
    "india_vda": "per_disposal",
    "india_spec_business": "yearly_net",
}

# costs.tax keys -> their new key, or None when the key was removed
RENAMED_TAX_KEYS: Final[dict[str, str | None]] = {
    "cess": "surcharge",
    "tds_rate": "withholding_rate",
    "perp_tds_rate": "perp_withholding_rate",
    "perp_taxed_as_vda": None,
}

# TaxEvent kinds -> their new kind
RENAMED_EVENT_KINDS: Final = {
    "tds_withheld": "withheld",
    "tds_released": "withholding_released",
}

# equity.parquet columns -> their new name
RENAMED_EQUITY_COLUMNS: Final = {"tds_held": "withheld_held"}

_METRIC_PATTERNS: Final = (
    (re.compile(r"^tds_held_end_(usdt|report)$"), r"withheld_held_end_\1"),
    (re.compile(r"^tds_withheld_period_(.+)$"), r"withheld_period_\1"),
    (re.compile(r"^tds_released_period_(.+)$"), r"withheld_released_period_\1"),
)


def renamed_metric_key(key: str) -> str:
    """The 0.3.0 name of a metrics.json key (unchanged when it was not renamed)."""
    for pattern, replacement in _METRIC_PATTERNS:
        if pattern.match(key):
            return pattern.sub(replacement, key)
    return key


# What the 0.2 models did when a key was left out
_OLD_DEFAULTS: Final = {
    "rate": 0.30,
    "surcharge": 0.04,
    "withholding_rate": 0.01,
    "tax_year_start": "04-01",
    "tax_year_tz": "Asia/Kolkata",
}
_OLD_MODEL_DEFAULTS: Final = {
    "per_disposal": {"perp_withholding_rate": 0.0},
    "yearly_net": {"carry_forward_years": 4},
}


def upgrade_archived_tax_table(tax: Mapping[str, object]) -> dict[str, object]:
    """A 0.2 `[costs.tax]` table as a 0.3 one, for reading archived run folders only.

    A table whose model is not one of the old names is returned as a copy. Otherwise the model
    and keys are renamed, `perp_taxed_as_vda` is dropped, and every key the old table left out
    gets its 0.2 default (including the tax year it used), so the numbers are the ones the run
    was made with. New configs never go through here: they get a ConfigError instead.
    """
    out = dict(tax)
    model = out.get("model")
    if not isinstance(model, str) or model not in RENAMED_TAX_MODELS:
        return out
    new_model = RENAMED_TAX_MODELS[model]
    out["model"] = new_model
    for old, new in RENAMED_TAX_KEYS.items():
        if old in out:
            value = out.pop(old)
            if new is not None:
                out[new] = value
    for key, default in {**_OLD_DEFAULTS, **_OLD_MODEL_DEFAULTS[new_model]}.items():
        out.setdefault(key, default)
    return out

"""Example tax settings for tests: a 30% flat tax with a 4% surcharge, 1% withholding on sales
and a tax year that starts on 1 April in Asia/Kolkata (example settings only).

`per_disposal` and `yearly_net` build the models with those settings as defaults, so a test
that pins hand-worked numbers keeps them; `PER_DISPOSAL_TOML` and `YEARLY_NET_TOML` are the same
settings as an inline TOML table for `--set costs.tax=...`.
"""

from bt.core.tax import TaxYear
from bt.costs.tax import PerDisposalTax, YearlyNetTax

YEAR = TaxYear(4, 1, "Asia/Kolkata")
_YEAR_TOML = 'tax_year_start="04-01",tax_year_tz="Asia/Kolkata"'
PER_DISPOSAL_TOML = (
    f'{{model="per_disposal",rate=0.30,surcharge=0.04,withholding_rate=0.01,{_YEAR_TOML}}}'
)
YEARLY_NET_TOML = (
    f'{{model="yearly_net",rate=0.30,surcharge=0.04,withholding_rate=0.01,'
    f"carry_forward_years=4,{_YEAR_TOML}}}"
)
PER_DISPOSAL_SET = f"costs.tax={PER_DISPOSAL_TOML}"
YEARLY_NET_SET = f"costs.tax={YEARLY_NET_TOML}"
# the same settings as the body of a TOML [costs.tax] table (without the model line)
PER_DISPOSAL_BODY = (
    "rate = 0.30\nsurcharge = 0.04\nwithholding_rate = 0.01\n"
    'tax_year_start = "04-01"\ntax_year_tz = "Asia/Kolkata"'
)
PER_DISPOSAL_DICT: dict[str, object] = {
    "model": "per_disposal",
    "rate": 0.30,
    "surcharge": 0.04,
    "withholding_rate": 0.01,
    "tax_year_start": "04-01",
    "tax_year_tz": "Asia/Kolkata",
}
YEARLY_NET_DICT: dict[str, object] = {
    "model": "yearly_net",
    "rate": 0.30,
    "surcharge": 0.04,
    "withholding_rate": 0.01,
    "carry_forward_years": 4,
    "tax_year_start": "04-01",
    "tax_year_tz": "Asia/Kolkata",
}


def tax_dict(model: str) -> dict[str, object]:
    """The example settings of `model` ("none", "per_disposal", "yearly_net") as a table."""
    if model == "none":
        return {"model": "none"}
    return (PER_DISPOSAL_DICT if model == "per_disposal" else YEARLY_NET_DICT).copy()


def tax_set(model: str) -> str:
    """A `--set` override that selects `model` ("none", "per_disposal", "yearly_net")."""
    return {
        "none": 'costs.tax={model="none"}',
        "per_disposal": PER_DISPOSAL_SET,
        "yearly_net": YEARLY_NET_SET,
    }[model]


def per_disposal(
    rate: float = 0.30,
    surcharge: float = 0.04,
    withholding_rate: float = 0.01,
    *,
    tax_year: TaxYear = YEAR,
    fees_deductible: bool = False,
    perp_withholding_rate: float = 0.0,
    funding_taxable: bool = True,
) -> PerDisposalTax:
    return PerDisposalTax(
        rate,
        surcharge,
        withholding_rate,
        tax_year=tax_year,
        fees_deductible=fees_deductible,
        perp_withholding_rate=perp_withholding_rate,
        funding_taxable=funding_taxable,
    )


def yearly_net(
    rate: float = 0.30,
    surcharge: float = 0.04,
    withholding_rate: float = 0.01,
    *,
    carry_forward_years: int = 4,
    tax_year: TaxYear = YEAR,
) -> YearlyNetTax:
    return YearlyNetTax(
        rate,
        surcharge,
        withholding_rate,
        carry_forward_years=carry_forward_years,
        tax_year=tax_year,
    )

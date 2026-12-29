"""Tiered cost sensitivity table (ADR 0012): configs/cost_tiers.yaml, used only after the owner approves it.

`atu2 data spreads` writes a DRAFT (data/reports/cost_tiers_draft_<run>.yaml, `approved: false`) from its
calibration table: per asset the liquidity tier (thirds by median dollar volume, most liquid = tier 1),
the tier's one-way bps (configs/protocol.yaml `tier_bps`, 1/2/5), the median quoted half-spread and the
hard-to-borrow flag. The owner reviews it, copies it to configs/cost_tiers.yaml and flips `approved` to
true; no code ever sets it. `load_cost_tiers` refuses an unapproved table and re-checks the rule: every
tier follows from the dollar volumes and every bps equals its tier's bps.

The gate never uses this table: Gate B stays at the flat 2 bps (configs/gate.yaml). Shorts pay the
`borrow_bps_per_year` placeholder (50 bps a year) on every asset; flagged assets are listed in reports.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from atu2.backtest.costs import CostModel
from atu2.core.errors import ConfigError
from atu2.data.spreads import assign_tiers


class CostTiersNotApprovedError(ConfigError):
    """configs/cost_tiers.yaml is missing or has `approved: false`."""


@dataclass(frozen=True)
class AssetTier:
    """One asset: tier 1-3, one-way bps, median dollar volume (USD), median half-spread (bps), borrow flag."""

    tier: int
    bps: float
    median_dollar_volume: float
    median_half_spread_bps: float | None
    hard_to_borrow: bool


@dataclass(frozen=True)
class CostTiers:
    """An approved tier table."""

    tier_bps: tuple[float, float, float]
    borrow_bps_per_year: float
    assets: dict[str, AssetTier]
    source: str

    def cost_model(self, tickers: Sequence[str]) -> CostModel:
        """Per-asset one-way bps for `tickers` (every one must be in the table) and the borrow placeholder."""
        missing = [t for t in tickers if t not in self.assets]
        if missing:
            raise ConfigError(f"cost tiers: no tier for {', '.join(missing[:9])}; re-run `atu2 data spreads`")
        per = {t: self.assets[t].bps for t in tickers}
        return CostModel(
            default_bps=max(self.tier_bps), per_asset_bps=per, borrow_bps_per_year=self.borrow_bps_per_year
        )

    @property
    def hard_to_borrow(self) -> list[str]:
        """Assets flagged as likely hard to borrow."""
        return sorted(t for t, a in self.assets.items() if a.hard_to_borrow)


def draft_from_table(
    table: pd.DataFrame, tier_bps: tuple[float, float, float], borrow_bps_per_year: float, source: str
) -> dict[str, Any]:
    """The unapproved YAML mapping from a `calibration_table` (index: ticker)."""

    def num(v: Any) -> float | None:
        return None if pd.isna(v) else float(v)

    return {
        "version": 1,
        "approved": False,
        "source": source,
        "tier_bps": [float(b) for b in tier_bps],
        "borrow_bps_per_year": float(borrow_bps_per_year),
        "assets": {
            str(t): {
                "tier": int(r["tier"]),
                "bps": float(r["tier_bps"]),
                "median_dollar_volume": float(r["median_dollar_volume"]),
                "median_half_spread_bps": num(r["median_half_spread_bps"]),
                "hard_to_borrow": bool(r["hard_to_borrow_flag"]),
            }
            for t, r in table.iterrows()
        },
    }


DRAFT_HEADER = (
    "# DRAFT cost tiers from `atu2 data spreads` (ADR 0012). NOT USED until the owner reviews it,\n"
    "# copies it to configs/cost_tiers.yaml and sets approved: true. Tooling never sets it.\n"
)


def write_draft(path: Path, draft: dict[str, Any]) -> Path:
    """Writes the draft (refuses to overwrite any existing file, and never writes an approved table)."""
    if draft.get("approved") is not False:
        raise ConfigError("a cost-tier draft must have approved: false")
    if path.exists():
        raise ConfigError(f"{path} exists; drafts are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DRAFT_HEADER + yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")
    return path


def load_cost_tiers(path: str | Path, tier_bps: Sequence[float]) -> CostTiers:
    """
    The approved table; raises CostTiersNotApprovedError if missing or unapproved, ConfigError if it breaks
    the rule (tiers from the dollar volumes, bps from `tier_bps` of configs/protocol.yaml).
    """
    p = Path(path)
    if not p.exists():
        raise CostTiersNotApprovedError(f"{p} does not exist: run `atu2 data spreads`, review the draft, approve it")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if data.get("approved") is not True:
        raise CostTiersNotApprovedError(f"{p} is not approved (approved: true is set by the owner only)")
    if len(tier_bps) != 3:
        raise ConfigError("tier_bps must have three values (most liquid third first)")
    want: tuple[float, float, float] = (float(tier_bps[0]), float(tier_bps[1]), float(tier_bps[2]))
    if tuple(float(b) for b in data.get("tier_bps", ())) != want:
        raise ConfigError(f"{p}: tier_bps {data.get('tier_bps')} differ from the protocol's {list(want)}")
    assets = {
        str(t): AssetTier(
            int(a["tier"]),
            float(a["bps"]),
            float(a["median_dollar_volume"]),
            None if a.get("median_half_spread_bps") is None else float(a["median_half_spread_bps"]),
            bool(a["hard_to_borrow"]),
        )
        for t, a in (data.get("assets") or {}).items()
    }
    if not assets:
        raise ConfigError(f"{p}: no assets")
    rule = assign_tiers(pd.Series({t: a.median_dollar_volume for t, a in assets.items()}))
    for t, a in assets.items():
        if a.tier != int(rule[t]) or a.bps != want[a.tier - 1]:
            raise ConfigError(f"{p}: {t} has tier {a.tier} / {a.bps:g} bps; the rule gives tier {int(rule[t])}")
    return CostTiers(
        want,
        float(data.get("borrow_bps_per_year", 0.0)),
        assets,
        str(data.get("source", "")),
    )

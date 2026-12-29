"""Tiered cost table (ADR 0012): refused until the owner approves it; the tier rule is re-checked."""

import numpy as np
import pandas as pd
import pytest
import yaml

from atu2.backtest.cost_tiers import (
    CostTiersNotApprovedError,
    draft_from_table,
    load_cost_tiers,
    write_draft,
)
from atu2.core.errors import ConfigError
from atu2.data.spreads import calibration_table

BPS = (1.0, 2.0, 5.0)
DV = pd.Series({"SPY": 9e9, "QQQ": 8e9, "TLT": 5e9, "GLD": 4e9, "UNG": 2e8, "DBA": 1e8})


def _table() -> pd.DataFrame:
    spreads = {t: np.array([0.4, 0.6, 3.0]) for t in DV.index}
    borrow = {t: {"shortable": True, "easy_to_borrow": t != "UNG"} for t in DV.index}
    return calibration_table(DV, spreads, borrow, BPS)


def _approved(tmp_path, edit=None):
    draft = draft_from_table(_table(), BPS, 50.0, "data/reports/spreads_x.json")
    path = write_draft(tmp_path / "reports" / "cost_tiers_draft_x.yaml", draft)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["approved"] is False  # tooling never approves
    data["approved"] = True  # the owner's flip (test only)
    if edit:
        edit(data)
    out = tmp_path / "cost_tiers.yaml"
    out.write_text(yaml.safe_dump(data), encoding="utf-8")
    return out


def test_missing_or_unapproved_table_is_refused(tmp_path):
    with pytest.raises(CostTiersNotApprovedError, match="does not exist"):
        load_cost_tiers(tmp_path / "cost_tiers.yaml", BPS)
    path = write_draft(tmp_path / "d.yaml", draft_from_table(_table(), BPS, 50.0, "x"))
    with pytest.raises(CostTiersNotApprovedError, match="not approved"):
        load_cost_tiers(path, BPS)


def test_drafts_are_never_overwritten_or_approved(tmp_path):
    draft = draft_from_table(_table(), BPS, 50.0, "x")
    path = write_draft(tmp_path / "d.yaml", draft)
    with pytest.raises(ConfigError, match="never overwritten"):
        write_draft(path, draft)
    with pytest.raises(ConfigError, match="approved: false"):
        write_draft(tmp_path / "e.yaml", {**draft, "approved": True})


def test_approved_table_gives_per_asset_bps_and_borrow_flags(tmp_path):
    tiers = load_cost_tiers(_approved(tmp_path), BPS)
    assert {t: a.tier for t, a in tiers.assets.items()} == {"SPY": 1, "QQQ": 1, "TLT": 2, "GLD": 2, "UNG": 3, "DBA": 3}
    model = tiers.cost_model(["SPY", "TLT", "DBA"])
    assert dict(model.per_asset_bps) == {"SPY": 1.0, "TLT": 2.0, "DBA": 5.0}
    assert model.borrow_bps_per_year == 50.0 and tiers.hard_to_borrow == ["UNG"]
    with pytest.raises(ConfigError, match="no tier for XLE"):
        tiers.cost_model(["SPY", "XLE"])


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["assets"]["DBA"].update(tier=1, bps=1.0),  # not the rule's tier
        lambda d: d["assets"]["SPY"].update(bps=0.5),  # not the tier's bps
        lambda d: d.update(tier_bps=[1.0, 2.0, 4.0]),  # not the protocol's bps
    ],
)
def test_a_table_that_breaks_the_rule_is_refused(tmp_path, edit):
    with pytest.raises(ConfigError):
        load_cost_tiers(_approved(tmp_path, edit), BPS)

"""ADR 0010 exception: the calibration's holdout-period read is narrow and cannot yield returns.

The only cache read allowed on holdout dates outside `atu2 evaluate --final` is
BarCache.read_dollar_volume. It returns one Series of dollar volume (no price column), it is
logged, and only `atu2 data spreads` calls it; the calibration code never touches prices,
returns or the general reader.
"""

import ast
import logging
from pathlib import Path

import pandas as pd

from atu2.core.errors import HoldoutAccessError
from atu2.core.protocol import load_protocol
from atu2.data.cache import BarCache
from atu2.datasets.holdout_guard import HoldoutGuard
from tests.data.fakes import make_bars

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "atu2"
RETURN_FUNCTIONS = {"forward_returns", "daily_returns", "adjusted_open", "pct_change"}


def _calls(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            names.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
    return names


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


def test_output_is_dollar_volume_only_and_carries_no_prices(tmp_path, caplog):
    cache = BarCache(tmp_path, "sip")
    bars = make_bars("2026-06-01", 120, seed=2)
    cache.write("AAA", bars, "sip")
    since = bars.index[60]
    with caplog.at_level(logging.INFO):
        dv = cache.read_dollar_volume("AAA", since)
    assert isinstance(dv, pd.Series) and dv.name == "dollar_volume"
    assert not isinstance(dv, pd.DataFrame) and dv.index.min() == since
    pd.testing.assert_series_equal(
        dv, (bars["close"] * bars["volume"]).loc[since:], check_names=False, check_freq=False
    )
    # the price path cannot be recovered: its "returns" are not the price returns
    price_r = bars["adj_close"].loc[since:].pct_change().dropna()
    assert not (dv.pct_change().dropna() - price_r).abs().lt(1e-12).all()
    assert any("audited liquidity read" in r.getMessage() for r in caplog.records)


def test_only_the_spreads_command_uses_the_audited_path():
    users = []
    for path in PKG.rglob("*.py"):
        if "read_dollar_volume" in _calls(ast.parse(path.read_text(encoding="utf-8"))):
            users.append(path.relative_to(REPO).as_posix())
    assert users == ["atu2/cli.py"]
    assert "read_dollar_volume" in _calls(_function(PKG / "cli.py", "cmd_spreads"))


def test_calibration_code_never_reads_prices_or_computes_returns():
    spreads_src = (PKG / "data" / "spreads.py").read_text(encoding="utf-8")
    tree = ast.parse(spreads_src)
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "atu2.data.returns" not in modules and "atu2.data.cache" not in modules
    assert not imported & RETURN_FUNCTIONS
    assert not _calls(tree) & (RETURN_FUNCTIONS | {"read", "read_parquet"})
    cmd = _function(PKG / "cli.py", "cmd_spreads")
    assert not _calls(cmd) & (RETURN_FUNCTIONS | {"read", "read_parquet", "load_development", "build_price_frame"})


def test_the_general_guard_is_unchanged_by_the_exception():
    guard = HoldoutGuard.from_protocol(load_protocol(REPO / "configs" / "protocol.yaml").holdout)
    try:
        guard.check_dates(pd.DatetimeIndex(["2026-11-30"]))
    except HoldoutAccessError:
        pass
    else:  # pragma: no cover
        raise AssertionError("guard let a holdout date through")

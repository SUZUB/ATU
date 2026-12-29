"""The paper-bot workflow (docs/bot_hosting.md): inert until the owner enables it, no secret values, orders
only in paper mode through --send (NFR-12, M7 scheduling)."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "paper-bot.yml"


def _job() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["bot"]


def test_every_bot_step_is_gated_by_the_owner_variable():
    steps = _job()["steps"]
    for step in steps:
        name = step.get("name", step.get("uses", ""))
        if name.startswith(("actions/checkout", "Trigger received", "Refuse paper mode")):
            continue
        assert "env.ENABLED == 'true'" in step.get("if", ""), name
    assert _job()["env"]["ENABLED"] == "${{ vars.PAPER_BOT_ENABLED == 'enabled' }}"


def test_schedule_is_a_gated_fallback_and_dispatch_defaults_to_dry_run():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = data.get("on", data.get(True))
    assert on["workflow_dispatch"]["inputs"]["mode"]["default"] == "dry-run"
    assert "vars.PAPER_BOT_SCHEDULE == 'enabled'" in _job()["if"]


def test_orders_only_with_send_in_paper_mode_and_keys_only_from_secrets():
    text = WORKFLOW.read_text(encoding="utf-8")
    code = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
    runs = [step.get("run", "") for step in _job()["steps"]]
    assert sum(r.count("--send") for r in runs) == 1
    assert 'if [ "$MODE" = "paper" ]; then atu2 paper run --send' in text
    for line in code:
        if "APCA_API_" in line and ":" in line:
            assert "${{ secrets.APCA_API_" in line
    assert "api.alpaca.markets" not in text.replace("paper-api.alpaca.markets", "")

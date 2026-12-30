"""Production traffic simulator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.monitoring import simulate


@pytest.fixture
def production(project: Path) -> pd.DataFrame:
    """Prepared 2017 bookings."""
    return pd.read_parquet(project / "data" / "processed" / "production.parquet")


def test_available_months(production: pd.DataFrame) -> None:
    """Months are 2017 values in chronological order."""
    months = simulate.available_months(production)
    assert months[0].startswith("2017-") and months == sorted(months)


def test_month_filter_and_label(production: pd.DataFrame) -> None:
    """A monthly batch only holds that month and carries its label."""
    month = simulate.available_months(production)[0]
    batch = simulate.make_batch(production, month)
    assert (batch["arrival_date"].dt.strftime("%Y-%m") == month).all()
    assert batch.attrs["label"] == month


def test_unknown_month_and_scenario(production: pd.DataFrame) -> None:
    """An unknown month or scenario raises ValueError."""
    with pytest.raises(ValueError, match="No bookings"):
        simulate.make_batch(production, "1999-01")
    with pytest.raises(ValueError, match="Unknown scenario"):
        simulate.make_batch(production, None, "meteor")


@pytest.mark.parametrize(
    "scenario,column",
    [("price_inflation", "adr"), ("longer_lead", "lead_time")],
)
def test_numeric_scenarios_raise_values(
    production: pd.DataFrame, scenario: str, column: str
) -> None:
    """Price and lead-time scenarios raise the mean by more than 15%."""
    batch = simulate.make_batch(production, None, scenario)
    assert batch[column].mean() > production[column].mean() * 1.15


def test_online_shift_and_deposits(production: pd.DataFrame) -> None:
    """Categorical scenarios raise the share of their target category."""
    online = simulate.make_batch(production, None, "online_shift")
    assert (online["market_segment"] == "Online TA").mean() > (
        production["market_segment"] == "Online TA"
    ).mean()
    strict = simulate.make_batch(production, None, "strict_deposits")
    assert (strict["deposit_type"] == "Non Refund").mean() > (
        production["deposit_type"] == "Non Refund"
    ).mean()


def test_crisis_leaves_labels_untouched(production: pd.DataFrame) -> None:
    """The crisis scenario never changes the cancellation labels."""
    batch = simulate.make_batch(production, None, "crisis")
    assert batch["is_canceled"].equals(production["is_canceled"].reset_index(drop=True))


def test_save_batch(production: pd.DataFrame, tmp_path: Path) -> None:
    """A batch is saved under a name built from its month and scenario."""
    out = simulate.save_batch(production.head(10), tmp_path / "incoming", "2017-01", "none")
    assert out.name == "batch_2017-01_none.parquet" and len(pd.read_parquet(out)) == 10


def test_send_to_api_chunks(production: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bookings are sent to the batch endpoint in chunks."""
    calls = []

    class Resp:
        """Successful fake response."""

        def raise_for_status(self) -> None:
            """Pretend the request succeeded."""
            return None

    def fake_post(url: str, json: dict[str, Any], timeout: float) -> Resp:
        """Record the URL and batch size instead of calling the API."""
        calls.append((url, len(json["bookings"])))
        return Resp()

    monkeypatch.setattr(simulate.requests, "post", fake_post)
    stats = simulate.send_to_api(production.head(250), "http://api:8000/", chunk=100)
    assert [n for _, n in calls] == [100, 100, 50]
    assert calls[0][0] == "http://api:8000/predict/batch"
    assert stats["bookings"] == 250

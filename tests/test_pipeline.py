import pandas as pd
import pytest

from src.models import train


def test_cible_est_le_rendement_du_mois_suivant(tmp_path, monkeypatch):
    dates = pd.to_datetime(["2026-01-30", "2026-02-27", "2026-03-31"])
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "ticker"])
    df = pd.DataFrame({"adj close": [100, 100, 110, 80, 121, 88]}, index=index)

    dossier = tmp_path / "processed" / "TEST"
    dossier.mkdir(parents=True)
    df.to_parquet(dossier / "monthly_features.parquet")
    monkeypatch.setattr(train, "DATA_DIR", tmp_path)

    res = train._load_market_dataset("TEST")["future_return"]

    assert res[(dates[0], "A")] == pytest.approx(0.10)
    assert res[(dates[0], "B")] == pytest.approx(-0.20)

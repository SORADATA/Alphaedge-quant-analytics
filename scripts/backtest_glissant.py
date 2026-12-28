"""Backtest glissant : à chaque date, le modèle ne connaît que le passé."""

import sys

import pandas as pd
import yaml

from const import DATA_DIR
from src.models.ensemble import AlphaEdgeEnsemble
from src.models.train import _load_market_dataset
from src.pipeline.backtest import backtest_strategy_with_rebalancing
from src.utils.metrics import calculate_metrics

ANNEES = 5
MOIS_ENTRE_ENTRAINEMENTS = 6
SAUT_MAX = 2.0  # +200 % en un jour : presque toujours une erreur de cotation


def tickers_aberrants(jour):
    """Actions dont le cours fait un bond quotidien supérieur à SAUT_MAX."""
    sauts = jour["adj close"].unstack("ticker").pct_change().max()
    return sauts[sauts > SAUT_MAX]


def modele_du_mois(df):
    etat = {"modele": None, "date": None}

    def choisir(date):
        limite = etat["date"]
        if limite is None or date >= limite + pd.DateOffset(
            months=MOIS_ENTRE_ENTRAINEMENTS
        ):
            passe = df[df.index.get_level_values("date") < date]
            etat["modele"] = AlphaEdgeEnsemble(n_optuna_trials=20).fit(
                passe, passe["target"]
            )
            etat["date"] = date
        return etat["modele"]

    return choisir


def charger(marche):
    """Config, données et cible d'un marché, sans les actions aux cours aberrants."""
    with open(f"config/markets/{marche}.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    nom = config["market_name"]
    dossier = DATA_DIR / "processed" / nom
    jour = pd.read_parquet(dossier / "daily_raw.parquet")
    mois = pd.read_parquet(dossier / "monthly_features.parquet")
    cible = _load_market_dataset(nom)

    aberrants = tickers_aberrants(jour)
    for ticker, saut in aberrants.items():
        print(f"Exclu : {ticker} (bond de {saut:+.0%} en un jour)")
    jour, mois, cible = (
        t[~t.index.get_level_values("ticker").isin(aberrants.index)]
        for t in (jour, mois, cible)
    )

    debut = pd.Timestamp.now() - pd.DateOffset(years=ANNEES)
    jour = jour[jour.index.get_level_values("date") >= debut]
    mois = mois[mois.index.get_level_values("date") >= debut]
    return config, jour, mois, cible


def main(marche="cac40"):
    config, jour, mois, cible = charger(marche)
    courbe, _, _ = backtest_strategy_with_rebalancing(
        jour, mois, modele_du_mois(cible), config["benchmark_ticker"], config
    )
    rendements = jour["adj close"].unstack("ticker").pct_change().mean(axis=1)
    courbe["Equipondere"] = (1 + rendements.reindex(courbe.index).fillna(0)).cumprod()

    for colonne in ["Strategy", "Benchmark", "Equipondere"]:
        essai = courbe.assign(Strategy=courbe[colonne])
        total, _, sharpe, _, max_dd, _, _ = calculate_metrics(essai)
        print(f"{colonne:12} {total:7.1%}  Sharpe {sharpe:5.2f}  Max DD {max_dd:6.1%}")
    courbe.to_csv(f"backtest_glissant_{config['market_name']}.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])

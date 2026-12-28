"""Test placebo : la stratégie bat-elle les mêmes probabilités distribuées au hasard ?"""

import logging
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import src.pipeline.backtest as moteur
from scripts.backtest_glissant import charger, modele_du_mois
from src.utils.metrics import calculate_metrics

N_TIRAGES = 200


class ProbasFixes:
    """Imite un modèle à partir de probabilités déjà calculées."""

    def __init__(self, probas):
        self.probas = probas

    def predict_proba(self, features):
        p = np.asarray(self.probas)
        return np.column_stack([1 - p, p])


def main(marche="cac40"):
    config, jour, mois, cible = charger(marche)
    logging.disable(logging.CRITICAL)
    moteur.get_benchmark_returns = lambda *a: pd.Series(0.0, index=a[3])

    def lancer(modele):
        courbe, _, _ = moteur.backtest_strategy_with_rebalancing(
            jour, mois, modele, config["benchmark_ticker"], config
        )
        total, _, sharpe, *_ = calculate_metrics(courbe)
        return total, sharpe

    print("Entraînement des modèles (environ 5 minutes)...", flush=True)
    choisir, memoire = modele_du_mois(cible), {}

    def vrai_modele(date):
        modele = choisir(date)

        class Memorise:
            def predict_proba(self, features):
                p = modele.predict_proba(features)
                memoire[date] = pd.Series(p[:, 1], index=features.index)
                return p

        return Memorise()

    total, sharpe = lancer(vrai_modele)

    probas = pd.concat(memoire, names=["date", "ticker"])
    verif = cible.join(probas.rename("proba"), how="inner")
    auc = roc_auc_score(verif["target"], verif["proba"])

    hasard = []
    for i in range(N_TIRAGES):
        rng = np.random.default_rng(i)
        melange = {d: rng.permutation(p.to_numpy()) for d, p in memoire.items()}
        hasard.append(lancer(lambda d, m=melange: ProbasFixes(m[d])))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{N_TIRAGES} tirages", flush=True)
    hasard = pd.DataFrame(hasard, columns=["total", "sharpe"])

    print(f"AUC hors échantillon : {auc:.3f} ({len(verif)} prédictions)")
    print(f"Modèle  : {total:6.1%}  Sharpe {sharpe:.2f}")
    print(
        f"Hasard  : {hasard.total.median():6.1%}  Sharpe {hasard.sharpe.median():.2f}"
    )
    part = (1 + (hasard.sharpe >= sharpe).sum()) / (1 + N_TIRAGES)
    print(f"Tirages au hasard aussi bons ou meilleurs (Sharpe) : {part:.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:])

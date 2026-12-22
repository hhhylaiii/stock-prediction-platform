"""Figures of a book's or an index's daily worth (technical prereg section 7)."""

import numpy as np
import pandas as pd

YEAR_DAYS = 245


def figures(returns: pd.Series, worths: pd.Series) -> dict[str, float]:
    """Annual return and largest drawdown in percent; a year is YEAR_DAYS returns."""
    annual = float(np.prod(1 + returns)) ** (YEAR_DAYS / len(returns)) - 1
    drawdown = float((worths / worths.cummax() - 1).min())
    return {"annual": 100 * annual, "drawdown": 100 * drawdown}


def by_year(returns: pd.Series) -> dict[str, float]:
    """Compounded percent of each calendar year of dated returns."""
    years = (1 + returns).groupby(pd.DatetimeIndex(returns.index).year).prod() - 1
    return {str(year): 100 * float(value) for year, value in years.items()}

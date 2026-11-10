"""Features (D1.4). One worked example is here to show the shape of a feature
function; the three features your proposal needs are yours to write.

Rules that the example follows and yours must too:

  1. A feature for one row may only use information that existed when that
     row happened. Past transactions on the same card: fine. The next
     transaction, or anything computed over the whole file: not fine.
  2. Anything learned from data (an average, a count per merchant, a
     vocabulary) is computed on the training pool only, then applied to
     validation and test. Compute it on all rows and you've used the test set.
  3. One function per feature, taking a DataFrame and returning a Series
     aligned with it. Small functions are easy to test and easy to explain
     in the report.
"""

import numpy as np
import pandas as pd


def credit_limit_to_income(df: pd.DataFrame) -> pd.Series:
    """Requested credit limit relative to income.

    A large limit request relative to income is riskier. Uses only fields on
    the application itself. Zero income gives NaN rather than infinity.
    """
    income = df["income"].astype("float64").replace(0, np.nan)
    return (df["proposed_credit_limit"].astype("float64") / income).astype("float32")


def address_history_missing(df: pd.DataFrame) -> pd.Series:
    """1 if the current-address history is missing (coded -1), else 0."""
    return (df["current_address_months_count"] == -1).astype("int8")


def recent_velocity_spike(df: pd.DataFrame) -> pd.Series:
    """Application rate over the last 6 hours relative to the last 4 weeks.

    Near 1 is normal; well above 1 means a recent burst. A zero 4-week rate
    gives NaN rather than infinity.
    """
    baseline = df["velocity_4w"].astype("float64").replace(0, np.nan)
    return (df["velocity_6h"].astype("float64") / baseline).astype("float32")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble the feature table, one column per feature function."""
    out = pd.DataFrame(index=df.index)
    out["credit_limit_to_income"] = credit_limit_to_income(df)
    out["address_history_missing"] = address_history_missing(df)
    out["recent_velocity_spike"] = recent_velocity_spike(df)
    return out

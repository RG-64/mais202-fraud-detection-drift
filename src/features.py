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


def missing(df, col):
    """1 if the column holds the missing code -1, else 0."""
    return (df[col] == -1).astype("int8")


def clean(df, col):
    """The column with the missing code -1 replaced by NaN."""
    return df[col].astype("float32").replace(-1, np.nan)


def credit_limit_to_income(df):
    """log1p of the requested credit limit divided by the income decile."""
    income = df["income"].astype("float64").replace(0, np.nan)
    return np.log1p(df["proposed_credit_limit"] / income).astype("float32")


def recent_velocity_spike(df):
    """Application rate over the last 6 hours relative to the last 4 weeks."""
    recent = df["velocity_6h"].clip(lower=0)
    baseline = df["velocity_4w"].replace(0, np.nan)
    return (recent / baseline).astype("float32")


def email_name_mismatch_free(df):
    """How badly the email matches the name, counted only for free emails."""
    return ((1 - df["name_email_similarity"]) * df["email_is_free"]).astype("float32")


def address_months_per_age(df):
    """Months at the current address relative to the applicant's age in months."""
    return (clean(df, "current_address_months_count") / (df["customer_age"] * 12)).astype("float32")


def build_features(df):
    """Assemble the feature table, one column per feature."""
    # Not used: fraud_bool (label), month (time index), device_fraud_count
    # (always 0) and velocity_6h/24h/4w (global rates, kept for the monitor).
    out = pd.DataFrame(index=df.index)

    # Missing values: -1 becomes NaN, plus a 0/1 indicator. NaN is filled in the model pipeline.
    out["prev_address_months_count"] = clean(df, "prev_address_months_count")
    out["prev_address_months_count_missing"] = missing(df, "prev_address_months_count")
    out["current_address_months_count"] = clean(df, "current_address_months_count")
    out["current_address_months_count_missing"] = missing(df, "current_address_months_count")
    out["bank_months_count"] = clean(df, "bank_months_count")
    out["bank_months_count_missing"] = missing(df, "bank_months_count")
    out["device_distinct_emails_8w"] = clean(df, "device_distinct_emails_8w")
    out["device_distinct_emails_8w_missing"] = missing(df, "device_distinct_emails_8w")
    out["session_length_in_minutes_log"] = np.log1p(clean(df, "session_length_in_minutes"))
    out["session_length_in_minutes_missing"] = missing(df, "session_length_in_minutes")

    # intended_balcon_amount: any negative value means missing.
    out["intended_balcon_amount"] = df["intended_balcon_amount"].astype("float32").where(df["intended_balcon_amount"] >= 0)
    out["intended_balcon_amount_missing"] = (df["intended_balcon_amount"] < 0).astype("int8")

    # Skewed counts: log1p.
    out["zip_count_4w_log"] = np.log1p(df["zip_count_4w"]).astype("float32")
    out["bank_branch_count_8w_log"] = np.log1p(df["bank_branch_count_8w"]).astype("float32")
    out["days_since_request_log"] = np.log1p(df["days_since_request"]).astype("float32")

    # Kept as they are: numeric and 0/1 columns.
    for col in ["date_of_birth_distinct_emails_4w", "income", "name_email_similarity", "customer_age",
                "credit_risk_score", "proposed_credit_limit", "email_is_free", "phone_home_valid",
                "phone_mobile_valid", "has_other_cards", "foreign_request", "keep_alive_session"]:
        out[col] = df[col]

    # Categoricals as plain text, so a training table and a single row look the same.
    for col in ["payment_type", "employment_status", "housing_status", "source", "device_os"]:
        out[col] = df[col].astype(str)

    out["credit_limit_to_income"] = credit_limit_to_income(df)
    out["recent_velocity_spike"] = recent_velocity_spike(df)
    out["email_name_mismatch_free"] = email_name_mismatch_free(df)
    out["address_months_per_age"] = address_months_per_age(df)
    return out

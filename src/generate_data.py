from __future__ import annotations

import numpy as np
import pandas as pd

from utils import DATA_DIR, RANDOM_STATE, ensure_directories, sigmoid


def generate_marketing_data(n_samples: int = 30_000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    is_new_user = rng.binomial(1, 0.28, n_samples)
    historical_spend = rng.gamma(shape=2.2, scale=120.0, size=n_samples) * (1 - 0.62 * is_new_user)
    historical_spend = np.clip(historical_spend, 0, 1800)
    recency = rng.gamma(shape=2.0, scale=18.0, size=n_samples) + is_new_user * rng.uniform(12, 45, n_samples)
    recency = np.clip(recency, 1, 180)
    visits = rng.poisson(lam=3.2 + 2.8 * (historical_spend > 260) + 1.8 * is_new_user, size=n_samples)
    visits = np.clip(visits, 0, 35)
    discount_sensitivity = rng.beta(a=2.2 + 1.5 * is_new_user, b=2.4, size=n_samples)
    category_interest = rng.beta(a=2.5 + 0.35 * visits, b=3.0, size=n_samples)

    spend_scaled = np.log1p(historical_spend) / np.log1p(1800)
    recency_scaled = recency / 180.0
    visits_scaled = visits / 35.0

    # Marketing exposure is intentionally biased toward valuable, active, and discount-sensitive users.
    treatment_logit = (
        -1.05
        + 1.15 * spend_scaled
        - 0.80 * recency_scaled
        + 1.10 * visits_scaled
        + 1.25 * discount_sensitivity
        + 0.55 * category_interest
        + 0.25 * is_new_user
    )
    treatment_prob = sigmoid(treatment_logit)
    treatment = rng.binomial(1, treatment_prob)

    # Baseline demand captures natural conversion without campaign exposure.
    baseline_logit = (
        -3.00
        + 2.10 * spend_scaled
        - 1.55 * recency_scaled
        + 1.80 * visits_scaled
        + 1.20 * category_interest
        - 0.45 * is_new_user
        + 0.15 * rng.normal(size=n_samples)
    )
    p_control = sigmoid(baseline_logit)

    # Heterogeneous incremental lift: coupons work better for persuadable segments.
    true_tau = (
        0.015
        + 0.105 * discount_sensitivity
        + 0.055 * is_new_user
        + 0.070 * visits_scaled
        + 0.050 * category_interest
        - 0.040 * (spend_scaled > 0.72)
        - 0.030 * (recency_scaled > 0.65)
    )
    true_tau = np.clip(true_tau, -0.02, 0.24)
    p_treatment = np.clip(p_control + true_tau, 0.001, 0.95)
    purchase_prob = np.where(treatment == 1, p_treatment, p_control)
    purchase = rng.binomial(1, purchase_prob)

    return pd.DataFrame(
        {
            "historical_spend": historical_spend.round(2),
            "recency": recency.round(1),
            "visits": visits.astype(int),
            "discount_sensitivity": discount_sensitivity.round(4),
            "category_interest": category_interest.round(4),
            "is_new_user": is_new_user.astype(int),
            "treatment": treatment.astype(int),
            "purchase": purchase.astype(int),
            "true_tau": true_tau.round(6),
        }
    )


def main() -> None:
    ensure_directories()
    data = generate_marketing_data()
    output_path = DATA_DIR / "simulated_marketing_data.csv"
    data.to_csv(output_path, index=False)
    print(f"Saved {len(data):,} rows to {output_path}")
    print(
        "Treatment rate: "
        f"{data['treatment'].mean():.3f}, purchase rate: {data['purchase'].mean():.3f}, "
        f"average true uplift: {data['true_tau'].mean():.3f}"
    )


if __name__ == "__main__":
    main()

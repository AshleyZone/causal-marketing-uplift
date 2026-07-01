from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

from evaluate import evaluate_and_save
from generate_data import generate_marketing_data
from utils import DATA_DIR, FEATURE_COLUMNS, OUTPUT_DIR, RANDOM_STATE, ensure_directories, get_feature_matrix, load_marketing_data


def fit_purchase_baseline(x_train: pd.DataFrame, y_train: pd.Series) -> GradientBoostingClassifier:
    model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    model.fit(x_train, y_train)
    return model


def fit_s_learner(x_train: pd.DataFrame, treatment_train: pd.Series, y_train: pd.Series) -> RandomForestClassifier:
    train_with_treatment = x_train.copy()
    train_with_treatment["treatment"] = treatment_train.to_numpy()
    model = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=60,
        max_depth=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(train_with_treatment, y_train)
    return model


def predict_s_learner_uplift(model: RandomForestClassifier, x: pd.DataFrame) -> np.ndarray:
    x_treat = x.copy()
    x_control = x.copy()
    x_treat["treatment"] = 1
    x_control["treatment"] = 0
    pred_treat = model.predict_proba(x_treat)[:, 1]
    pred_control = model.predict_proba(x_control)[:, 1]
    return pred_treat - pred_control


def fit_t_learner(
    x_train: pd.DataFrame, treatment_train: pd.Series, y_train: pd.Series
) -> tuple[RandomForestClassifier, RandomForestClassifier]:
    model_treat = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=50,
        max_depth=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model_control = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=50,
        max_depth=8,
        random_state=RANDOM_STATE + 1,
        n_jobs=-1,
    )
    treat_mask = treatment_train == 1
    model_treat.fit(x_train.loc[treat_mask], y_train.loc[treat_mask])
    model_control.fit(x_train.loc[~treat_mask], y_train.loc[~treat_mask])
    return model_treat, model_control


def predict_t_learner_uplift(
    model_treat: RandomForestClassifier, model_control: RandomForestClassifier, x: pd.DataFrame
) -> np.ndarray:
    pred_treat = model_treat.predict_proba(x)[:, 1]
    pred_control = model_control.predict_proba(x)[:, 1]
    return pred_treat - pred_control


def fit_causal_forest_dml(
    x_train: pd.DataFrame,
    treatment_train: pd.Series,
    y_train: pd.Series,
    x_test: pd.DataFrame,
) -> np.ndarray | None:
    try:
        from econml.dml import CausalForestDML
    except ImportError:
        print("econml is not installed. Skipping CausalForestDML.")
        return None

    try:
        model = CausalForestDML(
            model_y=RandomForestRegressor(
                n_estimators=120,
                min_samples_leaf=50,
                max_depth=8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            model_t=RandomForestClassifier(
                n_estimators=120,
                min_samples_leaf=50,
                max_depth=8,
                random_state=RANDOM_STATE + 2,
                n_jobs=-1,
            ),
            discrete_treatment=True,
            n_estimators=300,
            min_samples_leaf=50,
            random_state=RANDOM_STATE,
        )
        model.fit(y_train, treatment_train, X=x_train)
        return model.effect(x_test)
    except Exception as exc:
        print(f"CausalForestDML training failed and was skipped: {exc}")
        return None


def train_and_evaluate() -> pd.DataFrame:
    ensure_directories()
    data_path = DATA_DIR / "simulated_marketing_data.csv"
    if not data_path.exists():
        generate_marketing_data().to_csv(data_path, index=False)

    df = load_marketing_data(data_path)
    x = get_feature_matrix(df)
    y = df["purchase"]
    treatment = df["treatment"]

    x_train, x_test, y_train, y_test, treatment_train, treatment_test, tau_train, tau_test = train_test_split(
        x,
        y,
        treatment,
        df["true_tau"],
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=treatment,
    )

    baseline_model = fit_purchase_baseline(x_train, y_train)
    baseline_purchase_prob = baseline_model.predict_proba(x_test)[:, 1]

    s_learner = fit_s_learner(x_train, treatment_train, y_train)
    s_learner_uplift = predict_s_learner_uplift(s_learner, x_test)

    t_model_treat, t_model_control = fit_t_learner(x_train, treatment_train, y_train)
    t_learner_uplift = predict_t_learner_uplift(t_model_treat, t_model_control, x_test)

    causal_forest_uplift = fit_causal_forest_dml(x_train, treatment_train, y_train, x_test)

    result_df = x_test.reset_index(drop=True)
    result_df["treatment"] = treatment_test.reset_index(drop=True)
    result_df["purchase"] = y_test.reset_index(drop=True)
    result_df["true_tau"] = tau_test.reset_index(drop=True)
    result_df["baseline_purchase_prob"] = baseline_purchase_prob
    result_df["s_learner_uplift"] = s_learner_uplift
    result_df["t_learner_uplift"] = t_learner_uplift
    if causal_forest_uplift is not None:
        result_df["causal_forest_dml_uplift"] = causal_forest_uplift

    correlations = evaluate_and_save(result_df)
    print(f"Saved model outputs to {OUTPUT_DIR}")
    print("Baseline predicts purchase probability only; it is not a causal uplift estimate.")
    print("Correlation with true uplift:")
    print(correlations.to_string(index=False))
    return result_df


if __name__ == "__main__":
    train_and_evaluate()

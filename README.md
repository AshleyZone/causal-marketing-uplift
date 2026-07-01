# E-commerce Campaign Uplift Modeling with Causal Inference

This project builds a business-oriented uplift modeling pipeline for e-commerce marketing campaigns. It estimates the incremental conversion impact of coupons or campaign exposure at the user level, helping decide which users should be targeted by future campaigns.

## 1. Project Background

In e-commerce marketing, platforms often need to evaluate whether a coupon, promotion, or campaign touchpoint truly creates incremental purchases. A conventional purchase prediction model can answer "who is likely to buy", but it cannot answer "who buys because of the campaign".

This project focuses on causal uplift modeling: estimating the heterogeneous treatment effect of campaign exposure and identifying high-uplift users who are more likely to be persuaded by marketing.

## 2. Problem Definition

- `X`: user features, including historical spend, recency, visits, discount sensitivity, category interest, and new user status.
- `T`: treatment indicator, where `1` means the user received a campaign or coupon and `0` means no campaign exposure.
- `Y`: purchase outcome, where `1` means purchased and `0` means not purchased.
- `tau(x)`: individualized treatment effect, also called CATE or uplift.

The target estimand is:

```text
tau(x) = E[Y(1) - Y(0) | X = x]
```

## 3. Methodology

- **Purchase Prediction Baseline**: trains a Gradient Boosting model to predict purchase probability. This is useful for ranking likely buyers, but it does not estimate causal uplift.
- **S-Learner**: trains one model with `treatment` included as a feature, then predicts each user's counterfactual outcome under `T=1` and `T=0`.
- **T-Learner**: trains separate outcome models for treatment and control groups, then estimates uplift as the difference between predicted treatment and control outcomes.
- **CausalForestDML / Double Machine Learning**: optionally uses `econml.dml.CausalForestDML` to estimate heterogeneous treatment effects with nuisance models for outcome and treatment assignment.

## 4. Evaluation Metrics

- **Correlation with true uplift**: compares estimated uplift with the simulated ground-truth `true_tau`.
- **Top-k uplift**: evaluates the average true uplift among the top 10%, 20%, 30%, 40%, and 50% users ranked by estimated uplift.
- **Cumulative uplift curve**: measures how much true uplift is captured as more users are targeted.
- **Uplift distribution**: visualizes the spread of estimated incremental effects across users.

## 5. Results

![Top-k Uplift](outputs/topk_uplift_performance.png)

![Cumulative Uplift Curve](outputs/cumulative_uplift_curve.png)

![Uplift Distribution](outputs/uplift_distribution.png)

The generated dataset includes selection bias in treatment assignment: active, high-spend, and discount-sensitive users are more likely to receive campaigns. The simulated `true_tau` is heterogeneous, making the task closer to a realistic targeting problem rather than a pure randomized experiment.

## 6. Business Insights

- Distinguish **natural buyers** from **persuadable users**.
- Avoid wasting coupons on users who would purchase without marketing exposure.
- Identify user segments whose conversions are truly influenced by campaigns.
- Support campaign evaluation, budget allocation, and targeted audience selection.

## 7. How to Run

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train_uplift_models.py
```

`CausalForestDML` is optional. If `econml` installation fails, the S-Learner and T-Learner parts can still run. The training script catches missing or failed `econml` execution and continues producing the main outputs.

Generated files:

- `data/simulated_marketing_data.csv`
- `outputs/uplift_result.csv`
- `outputs/topk_uplift_table.csv`
- `outputs/topk_uplift_performance.png`
- `outputs/cumulative_uplift_curve.png`
- `outputs/uplift_distribution.png`

## 8. Resume Description

基于因果推断的电商营销活动增量效果评估：面向电商优惠券/促销活动场景，构建 uplift modeling 框架评估营销活动对用户转化的真实增量影响。基于用户历史消费、访问频次、最近购买间隔、折扣敏感度等特征，使用 S-Learner、T-Learner 与 CausalForestDML 估计用户级 CATE/uplift，并通过 Top-k Uplift、累计 Uplift Curve 等指标评估模型对高增量用户的识别能力。项目重点区分“自然转化用户”与“营销驱动转化用户”，用于支持营销活动效果评估与定向人群筛选。

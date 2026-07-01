# Project Summary

## Overview

This project implements an end-to-end uplift modeling workflow for e-commerce campaign evaluation. It simulates non-random campaign assignment, trains causal uplift models, and evaluates how well each model identifies users with high incremental purchase probability.

## Business Question

Instead of predicting who will purchase, the project estimates who will purchase because of marketing exposure. This distinction is important for coupon allocation, campaign ROI analysis, and targeted operation strategies.

## Data Design

The simulated data contains 30,000 user-level observations with:

- Historical consumption behavior
- Recent activity and category interest
- Discount sensitivity
- Campaign exposure with selection bias
- Purchase outcome
- Ground-truth heterogeneous uplift

## Models

- Purchase prediction baseline
- S-Learner
- T-Learner
- Optional CausalForestDML

## Outputs

The pipeline exports user-level uplift predictions, Top-k uplift performance, cumulative uplift curve, and uplift distribution plots.

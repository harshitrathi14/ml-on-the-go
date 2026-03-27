"""
Python-only fallback AI client.
Returns static placeholder responses — no external calls, no API keys required.
Used when no AI provider is configured.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd

from .base import AIClient
from ._helpers import fallback_analysis, fallback_explain, fallback_suggestions


class NoOpAIClient(AIClient):
    """
    Works without any API key or external service.
    /upload-csv still works; ai_analysis fields are clearly labelled as unavailable.
    """

    def analyze_csv_metadata(self, df: pd.DataFrame) -> dict:
        cols = list(df.columns)
        # Simple heuristic: pick the last column that looks like a binary/label col
        suggested = _guess_target(df)
        cardinality = int(df[suggested].nunique(dropna=True)) if suggested else 0
        if cardinality == 2:
            strategy = "already_binary"
            problem_type = "binary_classification"
            confidence = "medium"
        elif cardinality > 2 and df[suggested].dtype == object:
            strategy = "label_encode"
            problem_type = "binary_classification"
            confidence = "low"
        else:
            strategy = "threshold"
            problem_type = "regression"
            confidence = "low"

        return {
            "suggested_target_col": suggested or cols[-1],
            "confidence": confidence,
            "problem_type": problem_type,
            "binarization_strategy": {
                "strategy": strategy,
                "positive_class": None,
                "threshold": None,
                "notes": "Heuristic guess — no AI provider configured. Please verify.",
            },
            "data_quality_issues": _basic_quality_checks(df),
            "feature_notes": [
                "No AI provider configured — analysis is rule-based only.",
                f"Dataset has {len(cols)} columns and {len(df):,} rows.",
                "Configure ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, or set AI_PROVIDER=ollama/lmstudio for richer analysis.",
            ],
            "recommendation": (
                "No AI provider is configured. The target column was guessed heuristically. "
                "Please review the column selection and set up an AI provider for smarter recommendations."
            ),
        }

    def explain_model_results(
        self,
        leaderboard: List[dict],
        results: List[dict],
        dataset_summary: Optional[dict] = None,
    ) -> dict:
        best = leaderboard[0] if leaderboard else {}
        model_name = best.get("model", "N/A")
        auc = best.get("roc_auc", 0)
        return {
            "executive_summary": (
                f"Training completed with {len(leaderboard)} models. "
                f"Best model: {model_name} (ROC-AUC {auc:.3f}). "
                "Configure an AI provider for a richer analysis."
            ),
            "best_model_analysis": (
                f"{model_name} achieved the highest ROC-AUC of {auc:.3f}. "
                "No AI provider is configured, so a detailed analysis is unavailable."
            ),
            "feature_insights": [
                "Feature analysis requires an AI provider.",
                "Check the feature importance chart in the dashboard for top drivers.",
                "Configure ANTHROPIC_API_KEY or OPENAI_API_KEY for automated insights.",
            ],
            "risk_flags": _basic_risk_flags(leaderboard, results),
            "recommendations": [
                "Review all split metrics (train/test/OOT) for consistency.",
                "Investigate features with high importance for business plausibility.",
                "Configure an AI provider to get automated plain-English explanations.",
            ],
        }


    def suggest_features(
        self,
        business_type: str,
        prediction_goal: str,
        current_fields: List[str],
        description: str = "",
    ) -> dict:
        """Rule-based field suggestions by business type keyword matching."""
        bt = business_type.lower()
        current_lower = {f.lower() for f in current_fields}

        # Pick the best matching template
        all_fields = []
        tips = []
        advice = ""

        if any(k in bt for k in ("gym", "fitness", "sport", "yoga", "swim")):
            all_fields, tips, advice = _gym_suggestions()
        elif any(k in bt for k in ("café", "cafe", "coffee", "bakery", "baker", "restaurant", "food", "canteen")):
            all_fields, tips, advice = _food_suggestions()
        elif any(k in bt for k in ("shop", "retail", "store", "boutique", "kirana", "supermarket")):
            all_fields, tips, advice = _retail_suggestions()
        elif any(k in bt for k in ("tuition", "school", "coaching", "education", "class", "training")):
            all_fields, tips, advice = _education_suggestions()
        elif any(k in bt for k in ("vendor", "supplier", "wholesale", "distributor", "chaat", "street")):
            all_fields, tips, advice = _vendor_suggestions()
        elif any(k in bt for k in ("loan", "credit", "finance", "bank", "lending", "nbfc")):
            all_fields, tips, advice = _finance_suggestions()
        else:
            return fallback_suggestions()

        # Filter out already-collected fields
        new_fields = [
            f for f in all_fields
            if f["field_name"].lower() not in current_lower
        ][:10]

        return {
            "suggested_fields": new_fields,
            "data_collection_tips": tips,
            "overall_advice": advice + " (Rule-based suggestions — configure an AI provider for personalised recommendations.)",
        }


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------


def _guess_target(df: pd.DataFrame) -> str:
    """Guess target column by name patterns then by low-cardinality last column."""
    target_hints = {"target", "label", "class", "y", "outcome", "default", "churn",
                    "fraud", "survived", "species", "diagnosis"}
    for col in df.columns:
        if col.lower() in target_hints:
            return col
    # Low-cardinality columns are often targets
    low_card = [c for c in df.columns if df[c].nunique(dropna=True) <= 10]
    if low_card:
        return low_card[-1]
    return df.columns[-1]


def _basic_quality_checks(df: pd.DataFrame) -> list:
    issues = []
    for col in df.columns:
        null_pct = float(df[col].isna().mean())
        if null_pct > 0.3:
            issues.append({
                "column": col,
                "issue_type": "high_nulls",
                "severity": "high",
                "description": f"{null_pct:.1%} missing values.",
            })
        elif df[col].nunique(dropna=True) == 1:
            issues.append({
                "column": col,
                "issue_type": "constant_column",
                "severity": "medium",
                "description": "Column has only one unique value.",
            })
    return issues


def _gym_suggestions():
    fields = [
        {"field_name": "days_since_last_visit", "data_type": "number", "description": "Days since member last checked in", "business_rationale": "Recency is the #1 churn signal — members who stop visiting are likely to cancel", "priority": "high", "example_values": ["2", "14", "45"]},
        {"field_name": "visits_last_30d", "data_type": "number", "description": "Number of gym visits in the last 30 days", "business_rationale": "Frequency of use directly correlates with retention probability", "priority": "high", "example_values": ["12", "4", "0"]},
        {"field_name": "membership_type", "data_type": "category", "description": "Type of membership plan (monthly, annual, student)", "business_rationale": "Annual members churn less; monthly members are at higher risk each renewal", "priority": "high", "example_values": ["annual", "monthly", "student"]},
        {"field_name": "membership_duration_months", "data_type": "number", "description": "How many months the member has been active", "business_rationale": "Longer tenure means stronger habit formation and lower churn risk", "priority": "high", "example_values": ["3", "18", "36"]},
        {"field_name": "classes_booked_last_30d", "data_type": "number", "description": "Number of group classes booked in the last 30 days", "business_rationale": "Class participation creates social bonds and increases switching cost", "priority": "medium", "example_values": ["8", "2", "0"]},
        {"field_name": "personal_trainer_sessions", "data_type": "number", "description": "Total personal trainer sessions purchased", "business_rationale": "PT clients have higher investment and tend to have lower churn rates", "priority": "medium", "example_values": ["10", "0", "3"]},
        {"field_name": "payment_method", "data_type": "category", "description": "How they pay (auto-debit, cash, UPI)", "business_rationale": "Auto-debit members tend to have better retention than manual payers", "priority": "medium", "example_values": ["auto-debit", "cash", "UPI"]},
        {"field_name": "goal_type", "data_type": "category", "description": "Member's stated fitness goal (weight loss, muscle, cardio)", "business_rationale": "Members without a clear goal are more likely to drop out", "priority": "low", "example_values": ["weight_loss", "muscle_gain", "general_fitness"]},
        {"field_name": "referral_source", "data_type": "category", "description": "How the member heard about the gym", "business_rationale": "Referred members tend to be more loyal than walk-in or ad-acquired members", "priority": "low", "example_values": ["friend_referral", "instagram", "walk_in"]},
    ]
    tips = [
        "Install a digital check-in system (even a simple app) — automatic timestamps give you visit frequency and recency for free.",
        "Record membership type and start date at sign-up; this unlocks tenure and renewal-risk features.",
        "Send a short 3-question onboarding form (goal, fitness level, motivation) — this data pays dividends in predictions.",
    ]
    advice = "For gym churn prediction, visit recency and frequency are by far the most powerful signals. Even collecting just 'last visit date' and 'visits this month' will dramatically improve your model."
    return fields, tips, advice


def _food_suggestions():
    fields = [
        {"field_name": "orders_last_30d", "data_type": "number", "description": "Number of orders placed in the last 30 days", "business_rationale": "Frequency is the core driver of revenue prediction for food businesses", "priority": "high", "example_values": ["8", "2", "0"]},
        {"field_name": "avg_order_value", "data_type": "number", "description": "Average spend per order (in rupees)", "business_rationale": "High-value customers have different loyalty patterns than budget buyers", "priority": "high", "example_values": ["320", "85", "650"]},
        {"field_name": "days_since_last_order", "data_type": "number", "description": "Days since the customer last placed an order", "business_rationale": "Recency tells you how at-risk the customer is of churning", "priority": "high", "example_values": ["1", "7", "30"]},
        {"field_name": "preferred_time_of_day", "data_type": "category", "description": "When they usually order (morning, lunch, evening, night)", "business_rationale": "Time-based habits help predict when and whether they will order again", "priority": "medium", "example_values": ["lunch", "evening", "morning"]},
        {"field_name": "order_channel", "data_type": "category", "description": "How they order (walk-in, phone, Zomato, Swiggy, website)", "business_rationale": "Online customers have different repeat-purchase rates than walk-in customers", "priority": "medium", "example_values": ["walk-in", "Zomato", "phone"]},
        {"field_name": "top_item_category", "data_type": "category", "description": "The category they order most (snacks, meals, drinks)", "business_rationale": "Category preference predicts upsell potential and seasonal demand", "priority": "medium", "example_values": ["meals", "snacks", "beverages"]},
        {"field_name": "complaint_count", "data_type": "number", "description": "Number of complaints or bad ratings in the last 6 months", "business_rationale": "Even one unresolved complaint dramatically increases churn risk", "priority": "medium", "example_values": ["0", "1", "3"]},
        {"field_name": "loyalty_points_balance", "data_type": "number", "description": "Current loyalty points balance", "business_rationale": "Customers with high unredeemed points are less likely to churn", "priority": "low", "example_values": ["250", "0", "1200"]},
    ]
    tips = [
        "Assign a customer ID or phone number to every order — this is the single most important step to enable per-customer analytics.",
        "Record date and time for every transaction; this automatically gives you recency, frequency, and time-of-day patterns.",
        "Log the channel (walk-in, Zomato, phone) on each order — this segmentation alone can double the predictive power of your model.",
    ]
    advice = "For a café or restaurant, the RFM triad (Recency, Frequency, Monetary value) explains most of customer behaviour. Start by linking every order to a customer and recording the amount and timestamp."
    return fields, tips, advice


def _retail_suggestions():
    fields = [
        {"field_name": "days_since_last_purchase", "data_type": "number", "description": "Days since the customer last bought something", "business_rationale": "Customers who haven't purchased recently are at highest risk of lapsing", "priority": "high", "example_values": ["3", "21", "90"]},
        {"field_name": "purchase_count_last_90d", "data_type": "number", "description": "Number of purchases in the last 90 days", "business_rationale": "Frequency is a leading indicator of customer lifetime value", "priority": "high", "example_values": ["12", "3", "0"]},
        {"field_name": "total_spend_last_90d", "data_type": "number", "description": "Total amount spent in the last 90 days (₹)", "business_rationale": "High spenders have more to lose and tend to be more loyal", "priority": "high", "example_values": ["4500", "800", "0"]},
        {"field_name": "product_category", "data_type": "category", "description": "Primary category of items purchased", "business_rationale": "Category preference predicts which promotions will resonate", "priority": "medium", "example_values": ["groceries", "household", "personal_care"]},
        {"field_name": "payment_method", "data_type": "category", "description": "How they pay (cash, UPI, credit card)", "business_rationale": "UPI and card users tend to be higher-frequency shoppers", "priority": "medium", "example_values": ["UPI", "cash", "credit_card"]},
        {"field_name": "return_count", "data_type": "number", "description": "Number of returns or refund requests", "business_rationale": "High return rates signal dissatisfaction and churn risk", "priority": "medium", "example_values": ["0", "1", "4"]},
        {"field_name": "discount_usage_rate", "data_type": "number", "description": "Fraction of purchases made with a discount (0–1)", "business_rationale": "Discount-driven buyers have lower loyalty and higher price sensitivity", "priority": "medium", "example_values": ["0.8", "0.2", "0.0"]},
        {"field_name": "basket_size_avg", "data_type": "number", "description": "Average number of items per visit", "business_rationale": "Larger baskets indicate a primary shopper, a more valuable and loyal customer", "priority": "low", "example_values": ["15", "4", "1"]},
    ]
    tips = [
        "Implement a simple loyalty card or phone-number lookup at checkout — this links every transaction to a person.",
        "Record the bill amount and date for every transaction; these two fields alone enable RFM analysis.",
        "Track payment method — it's free to record and adds a powerful segmentation dimension.",
    ]
    advice = "Retail churn prediction is most accurate when you can compute RFM (Recency, Frequency, Monetary) scores per customer. The highest priority is linking transactions to individual customers using a phone number or loyalty ID."
    return fields, tips, advice


def _education_suggestions():
    fields = [
        {"field_name": "attendance_rate_last_month", "data_type": "number", "description": "Fraction of classes attended in the last month (0–1)", "business_rationale": "Falling attendance is the earliest and strongest dropout signal", "priority": "high", "example_values": ["0.95", "0.6", "0.2"]},
        {"field_name": "assignment_submission_rate", "data_type": "number", "description": "Fraction of assignments submitted on time (0–1)", "business_rationale": "Students who stop submitting work are at high dropout risk", "priority": "high", "example_values": ["1.0", "0.7", "0.3"]},
        {"field_name": "fee_payment_status", "data_type": "category", "description": "Whether the current term's fee is paid (paid, partial, pending)", "business_rationale": "Fee non-payment often precedes dropout", "priority": "high", "example_values": ["paid", "pending", "partial"]},
        {"field_name": "avg_test_score", "data_type": "number", "description": "Average score across tests in the current term (0–100)", "business_rationale": "Consistently low scores correlate with disengagement and dropout", "priority": "medium", "example_values": ["82", "54", "41"]},
        {"field_name": "parent_contact_count", "data_type": "number", "description": "Number of times parents were contacted this term", "business_rationale": "Proactive parent contact reduces dropout; high contact can indicate struggling students", "priority": "medium", "example_values": ["0", "2", "5"]},
        {"field_name": "subject_enrolled_count", "data_type": "number", "description": "Number of subjects or courses the student is enrolled in", "business_rationale": "Students enrolled in more subjects have higher switching cost", "priority": "medium", "example_values": ["5", "3", "1"]},
        {"field_name": "days_since_last_attendance", "data_type": "number", "description": "Days since the student last attended a class", "business_rationale": "Consecutive absences are a leading dropout signal", "priority": "high", "example_values": ["1", "7", "21"]},
        {"field_name": "sibling_enrolled", "data_type": "boolean", "description": "Whether a sibling is also enrolled at the same institution", "business_rationale": "Multi-student families have higher retention due to family routine", "priority": "low", "example_values": ["true", "false"]},
    ]
    tips = [
        "Record attendance digitally for every class session — even a simple register app gives you powerful recency and frequency signals.",
        "Track fee payment dates, not just status; the gap between due date and payment date is a useful stress signal.",
        "Store test scores by subject and date so you can compute score trends (improving vs declining) as a feature.",
    ]
    advice = "For education dropout prediction, attendance trend and fee payment are the two most reliable early-warning indicators. If you can only track two things, track those."
    return fields, tips, advice


def _vendor_suggestions():
    fields = [
        {"field_name": "orders_last_30d", "data_type": "number", "description": "Number of orders placed with this vendor in the last 30 days", "business_rationale": "Order frequency tracks the health and demand of the vendor relationship", "priority": "high", "example_values": ["15", "4", "0"]},
        {"field_name": "avg_order_value", "data_type": "number", "description": "Average order value per transaction (₹)", "business_rationale": "Order size trends reveal vendor growth or decline", "priority": "high", "example_values": ["2400", "850", "5500"]},
        {"field_name": "days_since_last_order", "data_type": "number", "description": "Days since the last order was placed", "business_rationale": "A long gap may indicate the vendor is losing business or supply issues", "priority": "high", "example_values": ["2", "10", "45"]},
        {"field_name": "payment_delay_days_avg", "data_type": "number", "description": "Average days between invoice and payment", "business_rationale": "Late payments signal cash-flow stress and relationship deterioration", "priority": "high", "example_values": ["0", "5", "30"]},
        {"field_name": "complaint_count", "data_type": "number", "description": "Number of quality complaints in the last 6 months", "business_rationale": "Quality issues precede relationship breakdown and vendor switches", "priority": "medium", "example_values": ["0", "2", "6"]},
        {"field_name": "on_time_delivery_rate", "data_type": "number", "description": "Fraction of deliveries that arrived on time (0–1)", "business_rationale": "Delivery reliability is a primary factor in vendor loyalty", "priority": "medium", "example_values": ["0.98", "0.75", "0.50"]},
        {"field_name": "product_category", "data_type": "category", "description": "Primary category of goods supplied", "business_rationale": "Category affects seasonal demand patterns and substitutability", "priority": "medium", "example_values": ["dairy", "vegetables", "packaging"]},
        {"field_name": "exclusive_supplier", "data_type": "boolean", "description": "Whether this vendor is the only source for this product", "business_rationale": "Exclusive suppliers carry higher continuity risk if they exit", "priority": "low", "example_values": ["true", "false"]},
    ]
    tips = [
        "Log every order with a timestamp and amount — this gives you RFM signals on your vendor relationships automatically.",
        "Track payment dates separately from due dates; the delta (delay) is a powerful risk signal.",
        "Record delivery date alongside order date — on-time delivery rate is a key predictor of vendor reliability.",
    ]
    advice = "For vendor/supplier analytics, the most predictive signals are payment behaviour (delays), order frequency, and delivery reliability. Start by ensuring every transaction is timestamped and linked to a vendor ID."
    return fields, tips, advice


def _finance_suggestions():
    fields = [
        {"field_name": "credit_utilisation_ratio", "data_type": "number", "description": "Current credit used / total credit limit (0–1)", "business_rationale": "High utilisation (>0.8) is one of the strongest default predictors", "priority": "high", "example_values": ["0.35", "0.82", "0.15"]},
        {"field_name": "months_on_book", "data_type": "number", "description": "How many months the customer has had this account", "business_rationale": "Newer accounts have less track record and higher default rates", "priority": "high", "example_values": ["6", "24", "60"]},
        {"field_name": "dpd_last_6m", "data_type": "number", "description": "Maximum days past due in the last 6 months", "business_rationale": "Any DPD in recent history is a strong default signal", "priority": "high", "example_values": ["0", "30", "90"]},
        {"field_name": "num_active_loans", "data_type": "number", "description": "Number of other active loan accounts", "business_rationale": "Multiple open accounts indicate higher debt burden and default risk", "priority": "high", "example_values": ["1", "3", "6"]},
        {"field_name": "monthly_income", "data_type": "number", "description": "Customer's reported monthly income (₹)", "business_rationale": "Income-to-EMI ratio is a fundamental credit affordability indicator", "priority": "high", "example_values": ["25000", "65000", "120000"]},
        {"field_name": "loan_to_income_ratio", "data_type": "number", "description": "Total loan amount / annual income", "business_rationale": "Over-leveraged customers have much higher default probabilities", "priority": "medium", "example_values": ["0.4", "1.2", "3.0"]},
        {"field_name": "employment_type", "data_type": "category", "description": "Employment status (salaried, self-employed, business owner)", "business_rationale": "Income stability varies by employment type and affects repayment reliability", "priority": "medium", "example_values": ["salaried", "self_employed", "business"]},
        {"field_name": "repayment_consistency_score", "data_type": "number", "description": "Fraction of EMIs paid on time historically (0–1)", "business_rationale": "Past repayment behaviour is the strongest predictor of future behaviour", "priority": "high", "example_values": ["1.0", "0.85", "0.6"]},
    ]
    tips = [
        "Pull bureau data (CIBIL/Experian) at origination — DPD history and number of open accounts are critical features you cannot derive internally.",
        "Record income and employment type at application; even self-reported income significantly improves model accuracy.",
        "Track every repayment event with date and amount; this enables you to compute recency, frequency, and consistency of payment behaviour.",
    ]
    advice = "For credit default prediction, DPD history and credit utilisation ratio are the two highest-signal features. Supplementing internal data with bureau scores will typically deliver the largest accuracy improvement."
    return fields, tips, advice


def _basic_risk_flags(leaderboard: list, results: list) -> list:
    flags = []
    if leaderboard:
        best_auc = leaderboard[0].get("roc_auc", 1.0)
        if best_auc < 0.65:
            flags.append(f"Low best model AUC ({best_auc:.3f}) — models may lack predictive power.")
    # Check for large train/test gap
    for r in results[:2]:
        train_auc = (r.get("metrics") or {}).get("train", {}).get("roc_auc")
        test_auc = (r.get("metrics") or {}).get("test", {}).get("roc_auc")
        if train_auc and test_auc and (train_auc - test_auc) > 0.1:
            flags.append(f"{r['name']}: train/test AUC gap of {train_auc - test_auc:.3f} suggests overfitting.")
            break
    if not flags:
        flags.append("No obvious risk flags detected (rule-based check only).")
    return flags

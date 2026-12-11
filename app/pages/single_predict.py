import streamlit as st
from html import escape
from pathlib import Path
import pandas as pd
import math
from app.model_registry import get_model_registry
from app.utils.input_validation import validate_customer_input
from app.utils.multi_model_predict import(
    run_model_predictions, 
    summarize_model_agreement
)
import json

# ==================================================
# 1. Model Design Configuration
# ==================================================

MODEL_IDS = {
    "SVM": "svm",
    "ANN": "ann",
    "NB": "naive_bayes",
    "DT": "decision_tree"
}

MODELS = {
    "SVM": {
        "name": "Support Vector Machine",
        "color": "#C4D9DF",
        "description": (
            "Uses a decision boundary to distinguish customers who are likely "
            "to repay from those who may miss their next payment."
        )
    },
    "ANN": {
        "name": "Artificial Neural Network",
        "color": "#E5B8B5",
        "description": (
            "Learns complex patterns in customer profiles, repayment history "
            "and financial records to predict missed payments."
        )
    },
    "NB": {
        "name": "Naive Bayes",
        "color": "#EBDDAD",
        "description": (
            "Uses probability-based calculations and conditional independence "
            "assumptions to estimate missed payment risk from customer records."
        )
    },
    "DT": {
        "name": "Decision Tree",
        "color": "#D6CBE2",
        "description": (
            "Applies a series of decision rules based on customer characteristics "
            "and financial records to predict repayment outcomes."
        )
    }
}


# ==================================================
# 2. Session State
# ==================================================
def initialize_state():
    defaults = dict(prediction_completed=False, editing_customer=True,
                    submitted_customer=None, validated_features=None,
                    prediction_results=None, prediction_statuses=None,
                    model_agreement=None)
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def execute_predictions(registry=None, selected_model="All Models"):
    if registry is None:
        registry = get_model_registry()

    features = st.session_state.validated_features

    if features is None:
        return

    if selected_model == "All Models":
        model_ids = list(MODEL_IDS.values())

    else:
        model_ids = [MODEL_IDS[selected_model]]

    old_predictions = st.session_state.get("prediction_results")
    old_statuses = st.session_state.get("prediction_statuses")

    # Cache only successfully completed predictions
    completed_models = set()

    if old_predictions is not None and not old_predictions.empty:
        completed_models = set(old_predictions["model_id"])

    # Execute models without successful cached predictions
    remaining_models = [
        model_id for model_id in model_ids
        if model_id not in completed_models
    ]

    if not remaining_models:
        return

    predictions, statuses = run_model_predictions(
        features,
        remaining_models,
        registry
    )

    # Preserve previous prediction results
    if old_predictions is not None:
        predictions = pd.concat(
            [old_predictions, predictions],
            ignore_index=True
        ).drop_duplicates(subset="model_id", keep="last")

    # Preserve and update model statuses
    if old_statuses is not None:
        statuses = pd.concat(
            [old_statuses, statuses],
            ignore_index=True
        ).drop_duplicates(subset="model_id", keep="last")

    agreement = summarize_model_agreement(
        predictions,
        statuses
    )

    st.session_state.prediction_results = predictions
    st.session_state.prediction_statuses = statuses
    st.session_state.model_agreement = agreement
    
def edit_customer():
    st.session_state.customer_validation_errors = []
    st.session_state.editing_customer = True
    st.session_state.prediction_completed = False
    for key in ("validated_features", "prediction_results", "prediction_statuses", "model_agreement"):
        st.session_state[key] = None


# ==================================================
# 4. Page Header
# ==================================================

def render_header():

    st.html(
        """
        <div class="prediction-eyebrow">
            01 / CREDIT ASSESSMENT
        </div>

        <div class="prediction-heading">
            Customer assessment.
        </div>

        <div class="prediction-subheading">
            One customer. Four models. Multiple perspectives.
        </div>
        """
    )


# ==================================================
# 5. Customer Information Form
# ==================================================

def load_demo_customers():
    demo_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "demo_customers.json"
    )

    with demo_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def apply_demo_customer(features):
    edit_customer()

    st.session_state.submitted_customer = features.copy()

    for field, value in features.items():
        st.session_state[f"customer_{field}"] = value if field in {"SEX", "EDUCATION", "MARRIAGE"} else str(value)
def render_customer_form(registry=None):

    try:
        demo_customers = load_demo_customers()
    except (OSError, ValueError):
        demo_customers = []
        st.warning("Demo customers are currently unavailable.")

    if demo_customers:
        left, right = st.columns(
            [3, 1],
            vertical_alignment="bottom"
        )

        with left:
            selected_demo = st.selectbox(
                "Demo customer",
                options=range(len(demo_customers)),
                format_func=lambda i: demo_customers[i]["name"],
                index=None,
                placeholder="Select a demo customer"
            )

        with right:
            st.button(
                "Load Demo Customer",
                disabled=selected_demo is None,
                use_container_width=True,
                on_click=apply_demo_customer,
                args=(
                    demo_customers[selected_demo]["features"]
                    if selected_demo is not None else {},
                )
            )

    previous = st.session_state.submitted_customer or {}


    with st.form("customer_information", enter_to_submit=False):

        st.html('<div class="form-heading">Customer profile</div>')
        st.caption("01 / Personal and credit information")

        c1, c2, c3, c4, c5 = st.columns(5)

        with c1, st.container(key="validation_LIMIT_BAL"):
            limit_bal = st.text_input(
                "Credit limit (NT$)",
                value=str(previous.get("LIMIT_BAL", 200000)),
                key="customer_LIMIT_BAL"
            )
            st.caption("Whole number greater than 0.")

        with c2, st.container(key="validation_AGE"):
            age = st.text_input(
                "Age",
                value=str(previous.get("AGE", 35)),
                key="customer_AGE"
            )
            st.caption("Allowed range: 18–100.")

        with c3, st.container(key="validation_SEX"):
            sex = st.selectbox(
                "Sex",
                [1, 2],
                index=previous.get("SEX", 2) - 1,
                format_func=lambda x: {
                    1: "Male (1)",
                    2: "Female (2)"
                }[x],
                key="customer_SEX"
            )

        with c4, st.container(key="validation_EDUCATION"):
            education = st.selectbox(
                "Education",
                [0, 1, 2, 3, 4],
                index=previous.get("EDUCATION", 2),
                format_func=lambda x: {
                    0: "Unknown (0)",
                    1: "Graduate school (1)",
                    2: "University (2)",
                    3: "High school (3)",
                    4: "Others (4)"
                }[x],
                key="customer_EDUCATION"
            )

        with c5, st.container(key="validation_MARRIAGE"):
            marriage = st.selectbox(
                "Marital status",
                [0, 1, 2, 3],
                index=previous.get("MARRIAGE", 1),
                format_func=lambda x: {
                    0: "Unknown (0)",
                    1: "Married (1)",
                    2: "Single (2)",
                    3: "Others (3)"
                }[x],
                key="customer_MARRIAGE"
            )

        customer = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age
        }

        st.divider()

        st.html('<div class="form-heading">Financial history</div>')
        st.caption(
            "02 / Six months of repayment and financial records"
        )

        months = ["Latest Month", "1 Month Ago", "2 Months Ago", "3 Months Ago", "4 Months Ago", "5 Months Ago"]
        repayment_fields = [
            "PAY_0", "PAY_2", "PAY_3",
            "PAY_4", "PAY_5", "PAY_6"
        ]

        rows = [
            (
                "Repayment status",
                repayment_fields,
                0,
                -2,
                9
            ),
            (
                "Bill amount (NT$)",
                [f"BILL_AMT{i}" for i in range(1, 7)],
                50000,
                None,
                None
            ),
            (
                "Payment amount (NT$)",
                [f"PAY_AMT{i}" for i in range(1, 7)],
                5000,
                0,
                None
            )
        ]

        with st.container(key="financial_history_scroll"):
            header = st.columns([1.7, 1, 1, 1, 1, 1, 1])

            for col, month in zip(header[1:], months):
                col.markdown(f"**{month}**")

            for label, fields, default, minimum, maximum in rows:

                columns = st.columns([1.7, 1, 1, 1, 1, 1, 1])

                row_color = {"Repayment status": "#D6CBE2", "Bill amount (NT$)": "#EBDDAD", "Payment amount (NT$)": "#B6D3AC"}[label]
                hint = {"Repayment status": "Whole numbers: −2 to 9", "Bill amount (NT$)": "Whole numbers; negatives allowed", "Payment amount (NT$)": "Whole numbers: 0 or more"}[label]
                columns[0].html(f'<div class="financial-label" style="background:{row_color}">{escape(label)}</div><div class="validation-hint">{escape(hint)}</div>')

                for col, field in zip(columns[1:], fields):

                    with col, st.container(key=f"validation_{field}"):
                        customer[field] = st.text_input(
                            field,
                            value=str(previous.get(field, default)),
                            key=f"customer_{field}",
                            label_visibility="collapsed"
                        )

                    
        with st.expander("Repayment status guide"):
            st.markdown("""
            - **−2:** May indicate no outstanding payment due or a cleared balance.
            - **−1:** Payment made duly.
            - **0:** May indicate minimum or partial payment.
            - **1–8:** Payment delay of 1 to 8 months.
            - **9:** Accepted original code; no confirmed meaning assigned here.

            The meanings of −2 and 0 are interpretations from our data investigation, not confirmed official definitions. All original codes remain unchanged.
            """)

        st.caption(
                        "Please enter all financial amounts in whole NT dollars. Bill amounts may be negative."
        )

        with st.container(key="prediction_model_selector"):
            selected_model = st.segmented_control(
                "Prediction model",
                options=["All Models", "SVM", "ANN", "NB", "DT"],
                default="All Models",
                selection_mode="single",
                key="prediction_model_choice",
                width="stretch"
            ) or "All Models"

        error_summary = st.empty()
        note, action = st.columns([3, 1], vertical_alignment="center")
        note.caption("23 predictors · All fields required")
        with action:
            submitted = st.form_submit_button("Run Prediction", type="primary", use_container_width=True)

    if submitted:
        features, errors = validate_customer_input(
            list(customer.items())
        )

        st.session_state.prediction_completed = False
        st.session_state.prediction_results = None
        st.session_state.prediction_statuses = None
        st.session_state.model_agreement = None
        st.session_state.validated_features = None

        st.session_state.customer_validation_errors = errors


        if not errors:
            st.session_state.submitted_customer = features.iloc[0].to_dict()
            st.session_state.validated_features = features

            with st.spinner("Analysing customer profile..."):
                execute_predictions(registry, selected_model)

            st.session_state.prediction_completed = True
            st.session_state.editing_customer = False

            st.session_state.initial_result_tab = (
                "All Models" if selected_model == "All Models" else selected_model
            )
            st.session_state.result_tab_generation = st.session_state.get("result_tab_generation", 0) + 1
            st.rerun()

    errors = st.session_state.get("customer_validation_errors", [])
    if errors:
        names = {"LIMIT_BAL": "Credit limit", "AGE": "Age", "SEX": "Sex", "EDUCATION": "Education", "MARRIAGE": "Marital status"}
        groups = {}
        for error in errors:
            field = error["field"]
            message = error["message"]
            if field == "AGE":
                message = "Enter a whole number from 18 to 100."
            elif field == "LIMIT_BAL":
                message = "Enter a positive whole number."
            elif field in repayment_fields:
                message = "Enter a whole number from −2 to 9."
            elif field.startswith("PAY_AMT"):
                message = "Enter a whole number of 0 or more."
            elif field.startswith("BILL_AMT"):
                message = "Enter a whole number."
            for label, fields, *_ in rows:
                if field in fields:
                    groups.setdefault((label, message), []).append(months[fields.index(field)])
                    break
            else:
                groups.setdefault((names.get(field, field), message), [])
        lines = []
        for (label, message), affected in groups.items():
            suffix = f" ({', '.join(dict.fromkeys(affected))})" if affected else ""
            lines.append(f"- **{label}{suffix}:** {message}")
        count = len({error["field"] for error in errors})
        error_summary.error(f"Please correct {count} invalid field{'s' if count != 1 else ''}.\n\n" + "\n".join(lines))

        # Target the keyed widget itself, rather than its BaseWeb internals.
        # Match container keys as well for compatibility across Streamlit versions.
        known_fields = set(customer)
        fields = sorted({error["field"] for error in errors} & known_fields)
        rules = []
        for field in fields:
            scope = f':is([class~="st-key-validation_{field}" i], [class~="st-key-customer_{field}" i])'
            widget = f':is({scope}[data-testid="stTextInput"], {scope} [data-testid="stTextInput"])'
            rules.append(f"""
                {widget} {{position:relative !important;}}
                {widget} [data-testid="stNumberInputContainer"],
                {widget} [data-baseweb="input"] {{
                    background:#FBEDEC !important;
                    border-color:#934A56 !important;
                    box-shadow:inset 0 0 0 1px #934A56 !important;
                    border-radius:8px !important;
                }}
                {widget} input {{color:#934A56 !important; background:#FBEDEC !important; padding-right:26px !important;}}
                {widget} [data-baseweb="input"] {{position:relative !important;}}
                {widget} [data-baseweb="input"]::after {{
                    content:"!" !important; position:absolute; right:8px; top:50%;
                    transform:translateY(-50%); z-index:5; width:15px; height:15px;
                    border:1.5px solid #934A56; border-radius:50%; color:#934A56;
                    font-size:11px; font-weight:700; line-height:12px;
                    text-align:center; pointer-events:none; box-sizing:border-box;
                }}
                {scope} [data-baseweb="select"] > div {{border-color:#934A56 !important; background:#FBEDEC !important;}}
            """)
        if rules:
            st.html("<style>" + "\n".join(rules) + "</style>")

# ==================================================
# 6. Collapsed Customer Summary
# ==================================================

def render_customer_summary():

    customer = st.session_state.submitted_customer

    if customer is None:
        return

    with st.container(border=True):

        left, right = st.columns(
            [5, 1],
            vertical_alignment="center"
        )

        with left:

            st.caption("CUSTOMER PROFILE / SUBMITTED")

            st.markdown(
                f"**NT$ {customer['LIMIT_BAL']:,}**"
                f"　·　Age {customer['AGE']}"
                f"　·　23 customer predictors"
            )

        with right:

            st.button(
                "Edit information",
                on_click=edit_customer,
                use_container_width=True
            )


# ==================================================
# 7. Score Formatting
# ==================================================

def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def get_result(model):
    results = st.session_state.prediction_results
    statuses = st.session_state.prediction_statuses
    model_id = MODEL_IDS[model]
    result = None
    status, message = "unavailable", "No prediction available."
    if statuses is not None:
        rows = statuses[statuses.model_id == model_id]
        if not rows.empty:
            status, message = rows.iloc[0]["status"], rows.iloc[0]["message"]
    if results is not None and status == "success":
        rows = results[results.model_id == model_id]
        if not rows.empty:
            result = rows.iloc[0].to_dict()
    return result, status, message


def format_score(result):
    v = number(result.get("score"))
    if v is None:
        return "—"
    return f"{v:.2%}" if result.get("score_type") == "probability" else f"{v:.4f}"


def display_prediction(result):
    return "Predicted Missed Payment" if int(result["prediction"]) == 1 else "Predicted Repayment"


def format_threshold(result):
    value = number(result.get("threshold"))
    if value is None:
        return "—"
    return f"{value:.2%}" if result.get("score_type") == "probability" else f"{value:.4f}"


def score_label(result):
    return {"probability": "Missed payment probability", "decision_score": "Decision score"}.get(result.get("score_type"), "—")


def render_comparison():
    a = st.session_state.model_agreement or {}
    d, n = a.get("default_count", 0), a.get("non_default_count", 0)
    count = d + n
    requested = a.get("requested_count", 4)
    agreement = escape({
        "All Predict Default": "All evaluated models predict missed payment",
        "All Predict Non-default": "All evaluated models predict repayment",
    }.get(a.get("agreement"), str(a.get("agreement", "Unavailable"))))
    dw = 100*d/count if count else 0
    nw = 100*n/count if count else 0
    st.html(f"""<div class="agreement-panel"><div><div class="analysis-label">MODEL AGREEMENT</div>
    <div class="agreement-title">{agreement}</div>
    <div class="analysis-muted">{count} of {requested} models successfully evaluated</div>
    <div class="analysis-muted">
        Agreement is based on successful model predictions only.<br>
        It does not represent the probability of missed payment.<br>
        Results are intended for human review.
    </div></div>    
    <div class="agreement-distribution"><div class="agreement-labels"><span><strong>{d}</strong> Missed payment</span><span><strong>{n}</strong> Repayment</span></div>
    <div class="agreement-bar"><div style="width:{dw}%;background:#E5B8B5"></div><div style="width:{nw}%;background:#B6D3AC"></div></div></div></div>""")
    headers = ''.join(f'<th><div class="model-table-heading" style="background:{info["color"]}">{model}</div></th>' for model, info in MODELS.items())
    data = {m: get_result(m) for m in MODELS}
    rows = ''
    for label in ("Prediction", "Model score", "Score type", "Threshold", "Status"):
        cells = ''
        for model, (r, status, message) in data.items():
            if label == "Status":
                value = escape("Completed" if status == "success" else str(status).capitalize())
            elif r is None:
                value = "—"
            elif label == "Prediction":
                cls = "default" if r["label"] == "Default" else "non-default"
                value = f'<span class="status-pill {cls}">{escape(display_prediction(r))}</span>'
            elif label == "Model score":
                value = format_score(r)
            elif label == "Threshold":
                value = format_threshold(r)
            else:
                value = score_label(r)
            cells += f'<td>{value}</td>'
        rows += f'<tr><td class="comparison-label">{label}</td>{cells}</tr>'
    st.html(f'<div class="comparison-wrapper"><table class="comparison-table"><thead><tr><th>Assessment</th>{headers}</tr></thead><tbody>{rows}</tbody></table></div>')
    st.caption("Decision scores and probabilities are not directly comparable across models. A dash indicates unavailable information.")
    for model, (r, status, message) in data.items():
        if status != "success":
            st.caption(f"{model} prediction is pending." if status == "pending" else f"{model}: {status.capitalize()} — {message}")


def render_single_model(model):
    info = MODELS[model]
    r, status, message = get_result(model)
    st.html(f'<div class="model-name">{escape(info["name"])}</div>')
    if r is None:
        st.info(f"{status.capitalize()} — {message}")
    else:
        ink = {"SVM":"#304D60","ANN":"#613D43","NB":"#65552D","DT":"#514363"}[model]
        score, threshold = number(r.get("score")), number(r.get("threshold"))
        formatted = format_score(r)
        mechanism = '<div class="mechanism-title">Classification rule</div><div class="analysis-muted">No separate decision threshold is available.</div>'
        if r.get("score_type") == "probability" and score is not None and threshold is not None and 0 <= score <= 1 and 0 <= threshold <= 1:
            t, p = threshold*100, score*100
            relation = "below" if score < threshold else "at or above"
            mechanism = f"""<div class="integrated-mechanism-heading"><div class="mechanism-title">Classification threshold</div><div class="integrated-threshold">Threshold <strong>{threshold:.2%}</strong></div></div><div class="threshold-track" style="background:linear-gradient(to right,#B6D3AC {t}%,#E5B8B5 {t}%)"><span class="threshold-marker" style="left:{t}%" title="Threshold: {threshold:.2%}"></span><span class="score-marker" style="left:{p}%" title="Estimated probability: {formatted}"></span></div><div class="threshold-legend"><span>0% · Repayment region</span><span>Missed payment region · 100%</span></div><div class="integrated-rule">The estimated probability is {relation} the decision threshold.</div>"""
        elif r.get("score_type") == "decision_score" and score is not None:
            boundary = "—" if threshold is None else f"{threshold:.4f}"
            operator = "—" if threshold is None else ("&lt;" if score < threshold else "≥")
            repayment_active = " svm-rule-active" if threshold is not None and score < threshold else ""
            missed_active = " svm-rule-active" if threshold is not None and score >= threshold else ""
            mechanism = f"""<div class="mechanism-title">Decision boundary</div><div class="svm-comparison"><div class="svm-number svm-score"><span>Customer decision score</span><strong>{formatted}</strong></div><div class="svm-operator">{operator}</div><div class="svm-number"><span>Decision threshold</span><strong>{boundary}</strong></div></div><div class="svm-rules"><div class="svm-rule{repayment_active}"><strong>Repayment</strong><span>Score below threshold</span></div><div class="svm-rule{missed_active}"><strong>Missed Payment</strong><span>Score at or above threshold</span></div></div><div class="integrated-rule">A decision score can be positive or negative and does not represent a probability.{" No separate threshold is available." if threshold is None else ""}</div>"""

        interpretation = (
            "The model predicts that this customer may miss the required payment next month."
            if int(r["prediction"]) == 1 else
            "The model predicts repayment next month."
        )
        label = "Estimated missed payment probability" if r.get("score_type") == "probability" else score_label(r)
        score_html = f'<div class="integrated-score"><div class="result-score">{formatted}</div><div class="result-label">{escape(label)}</div></div>' if score is not None and r.get('score_type') != 'decision_score' else ''
        st.html(f"""<div class="integrated-result"><div class="integrated-hero" style="background:{info['color']};color:{ink}"><div class="result-label">01 / NEXT-MONTH REPAYMENT PREDICTION</div><div class="integrated-hero-row"><div><div class="result-class">{escape(display_prediction(r))}</div><div class="integrated-interpretation">{escape(interpretation)}</div></div>{score_html}</div></div><div class="integrated-mechanism"><div class="analysis-label">02 / DECISION MECHANISM</div>{mechanism}</div></div>""")
        st.caption(
            "The estimated probability reflects the model's estimate, not a guaranteed outcome."
            if r.get("score_type") == "probability"
            else "Model predictions are estimates, not guaranteed outcomes."
        )
        st.html(f'<div class="explanation-card"><div class="analysis-label">03 / MODEL PRINCIPLE</div><div class="form-heading">How this model works</div>{escape(info["description"])}</div>')
    st.caption("See the Performance page for held-out test metrics and operational targets.")


def render_prediction(registry=None):
    initialize_state()
    render_header()
    if st.session_state.editing_customer:
        render_customer_form(registry)
    elif st.session_state.prediction_completed:
        render_customer_summary()
        with st.container(key="prediction_workspace"):
            tabs = st.tabs(
                ["All Models", "SVM", "ANN", "NB", "DT"],
                default=st.session_state.get("initial_result_tab", "All Models"),
                key=f"prediction_tabs_{st.session_state.get('result_tab_generation', 0)}",
                on_change="rerun"
            )
            with tabs[0]:
                if tabs[0].open:
                    execute_predictions(registry, "All Models")
                    render_comparison()

            for tab, model in zip(tabs[1:], MODELS):
                with tab:
                    if tab.open:
                        execute_predictions(registry, model)
                        render_single_model(model)
    st.divider()
    st.caption("CREDORA. / CREDIT RISK INTELLIGENCE / EDUCATIONAL PROTOTYPE / DECISION SUPPORT ONLY")

"""Credora overview: descriptive dataset statistics and prototype scope."""
from pathlib import Path
from html import escape
import pandas as pd
import streamlit as st
from app.utils.ui_components import page_header, page_footer, MODEL_INFO

DATA_PATH = Path(__file__).resolve().parents[2] / 'data' / 'processed' / 'credit_card_cleaned.csv'
TARGET_COL = 'default payment next month'

@st.cache_data
def _load_counts():
    df = pd.read_csv(DATA_PATH, usecols=[TARGET_COL])
    if df.empty or not df[TARGET_COL].isin([0, 1]).all():
        raise ValueError('Missing or invalid target labels')
    counts = df[TARGET_COL].value_counts()
    return int(counts.get(0, 0)), int(counts.get(1, 0))

STYLE = '''<style>
.ov-card{background:#F5F5E9;border:1px solid #C4D2BD;border-radius:15px;padding:16px 20px;box-sizing:border-box;height:100%;color:#354A38}
.ov-grid{display:grid;gap:14px;margin:6px 0 12px;align-items:stretch}.ov-two{grid-template-columns:repeat(2,minmax(0,1fr))}.ov-purpose{grid-template-columns:2fr 3fr}.ov-four{grid-template-columns:repeat(4,minmax(0,1fr))}.ov-three{grid-template-columns:repeat(3,minmax(0,1fr))}
.ov-kicker{font-size:12px;letter-spacing:1.4px;color:#61715B;margin-bottom:9px}.ov-heading{font-family:Georgia,serif;font-size:25px;margin-bottom:10px}.ov-copy{font-size:15px;line-height:1.6}.ov-value{font-size:32px;font-weight:650;line-height:1.3}.ov-label{font-size:13px;color:#61715B}.ov-model{border:0}.ov-donut{display:flex;align-items:center;gap:24px;flex-wrap:wrap}.ov-ring{width:174px;aspect-ratio:1;flex-shrink:0;border-radius:50%;display:grid;place-items:center}.ov-ring-center{width:72%;aspect-ratio:1;border-radius:50%;background:#F5F5E9;display:flex;flex-direction:column;align-items:center;justify-content:center}.ov-ring-center strong{font-size:24px}.ov-model .ov-copy{font-size:14px}.ov-steps .ov-heading{font-size:21px}.ov-steps{padding:14px 18px}.ov-legend{flex:1;min-width:120px}.ov-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}.ov-note{font-size:13px;color:#61715B;line-height:1.5;margin:10px 0}.ov-divider{border-top:1px solid #C4D2BD;margin:12px 0}
@media(max-width:850px){.ov-four,.ov-three{grid-template-columns:repeat(2,minmax(0,1fr))}.ov-two,.ov-purpose{grid-template-columns:1fr}}@media(max-width:480px){.ov-four,.ov-three{grid-template-columns:1fr}}
</style>'''

def card(content, extra='', style=''):
    return f'<div class="ov-card {extra}" style="{style}">{content}</div>'

def grid(items, layout='two'):
    st.html(f'<div class="ov-grid ov-{layout}">{"".join(items)}</div>')

def metric(label, value):
    return card(f'<div class="ov-label">{label}</div><div class="ov-value">{value}</div>')

def render_overview():
    st.html(STYLE)
    page_header('Credit Card Repayment Prediction Prototype', 'BMDS2003 Data Science · Educational decision-support prototype')
    grid([
        card('<div class="ov-kicker">01 / PURPOSE</div><div class="ov-heading">Earlier risk identification</div><div class="ov-copy">Missed credit card payments are a major credit risk for banks. Credora uses historical customer information to support early risk review by bank credit risk management staff.</div>'),
        card('<div class="ov-kicker">02 / PROJECT OBJECTIVES</div><div class="ov-copy"><strong>Main objective</strong><br>Predict whether a customer will miss the required payment next month.<div class="ov-divider"></div><strong>Supporting objective</strong><br>Compare observed missed payment rates across customer groups based on financial and repayment characteristics in the assignment analysis.</div>')], 'purpose')
    st.subheader('Understanding the dataset')
    try:
        repaid, missed = _load_counts()
    except (OSError, ValueError, pd.errors.ParserError):
        st.warning('Dataset counts are unavailable. Check the cleaned dataset and target column.')
        repaid = missed = None
    if repaid is not None:
        total = repaid + missed
        rate = missed / total * 100
        grid([metric('Customers',f'{total:,}'),metric('Input features','23'),metric('Customers with missed payments',f'{missed:,}'),metric('Missed payment rate',f'{rate:.2f}%')], 'four')
        donut = f'''<div class="ov-heading">Actual repayment distribution</div><div class="ov-donut"><div class="ov-ring" role="img" aria-label="Repayment {100-rate:.2f} percent; missed payment {rate:.2f} percent" style="background:conic-gradient(#B6D3AC 0% {100-rate:.6f}%,#E5B8B5 {100-rate:.6f}% 100%);"><div class="ov-ring-center"><strong>{total:,}</strong><span class="ov-label">Customers</span></div></div><div class="ov-legend"><div><span class="ov-dot" style="background:#B6D3AC"></span>Repayment</div><div class="ov-value" style="color:#345E48">{100-rate:.2f}%</div><div class="ov-label">{repaid:,} customers</div><div class="ov-divider"></div><div><span class="ov-dot" style="background:#E5B8B5"></span>Missed payment</div><div class="ov-value" style="color:#934A56">{rate:.2f}%</div><div class="ov-label">{missed:,} customers</div></div></div><div class="ov-note">The classes are imbalanced, so accuracy alone is insufficient for model evaluation.</div>'''
    else:
        donut = '<div class="ov-heading">Actual repayment distribution</div><div class="ov-copy">Distribution unavailable.</div>'
    grid([card(donut),card('<div class="ov-heading">About the data</div><div class="ov-copy">UCI Machine Learning Repository · Default of Credit Card Clients · Taiwan<div class="ov-divider"></div><strong>23 predictors</strong><br>Customer profile: credit limit, sex, education, marital status and age.<br>Six months of repayment status, bill amounts and payment amounts.<div class="ov-divider"></div><strong>Target</strong><br>Whether the required payment is missed in the following month.</div>')])
    st.subheader('Machine learning models')
    st.caption('The prototype is designed to support four classifiers using a shared data split and model-specific fitted preprocessing and decision rules.')
    descriptions = {'svm':'Uses a decision boundary to distinguish repayment outcomes.','ann':'Learns complex patterns in customer profiles and financial records.','naive_bayes':'Uses Bayes’ rule with a conditional independence assumption to classify customers.','decision_tree':'Applies a sequence of decision rules to classify repayment outcomes.'}
    inks = {'svm':'#304D60','ann':'#613D43','naive_bayes':'#65552D','decision_tree':'#514363'}
    grid([card(f'<div class="ov-value">{escape(m["short_name"])}</div><div class="ov-copy"><strong>{escape(m["name"])}</strong><br>{descriptions[k]}</div>', 'ov-model',f'background:{m["color"]};color:{inks[k]}') for k,m in MODEL_INFO.items()], 'four')
    st.subheader('Shared evaluation criteria')
    grid([metric('Shared hold-out test customers','6,000'),metric('Accuracy target','≥70%'),metric('Missed payment recall target','≥65%')],'three')
    st.caption('Both targets must be met by the same model under the same decision rule. Detailed metrics, confusion matrices and the majority-class baseline are available on the Performance page.')
    st.subheader('How to use Credora')
    grid([card('<div class="ov-kicker">01 / INPUT</div><div class="ov-heading">Enter customer data</div><div class="ov-copy">Enter all 23 predictors or load and edit a demo customer.</div>', 'ov-steps'),card('<div class="ov-kicker">02 / PREDICT</div><div class="ov-heading">Run prediction</div><div class="ov-copy">Validate the inputs and run one or all available models.</div>', 'ov-steps'),card('<div class="ov-kicker">03 / REVIEW</div><div class="ov-heading">Review results</div><div class="ov-copy">Explore predictions, decision rules and descriptive model agreement. Compare test metrics on the Performance page.</div>', 'ov-steps')],'three')
    st.caption('This educational prototype supports human review. Predictions are not guaranteed outcomes and must not be used for automatic credit approval or rejection.')
    page_footer()

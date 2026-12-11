"""Credora About and limitations page."""
from html import escape
import streamlit as st
from app.utils.ui_components import page_header, page_footer

TEAM = [
    (
        "Chai Jia Xuan",
        "Coordinated the team, maintained the README and led the final technical review. "
        "Defined project objectives, checked outliers, split and preprocessed the data "
        "and analysed repayment status vs default. Built shared validation and prediction tools. "
        "Developed the SVM and used Pearson's chi-square test of independence.",
    ),
    (
        "Chew Xin Lun",
        "Reviewed CRISP-DM and data preparation, documented PAY_X and created the "
        "default-rate heatmap by repayment status and credit limit. Built the Overview "
        "and About pages and prepared demo profiles and test cases. "
        "Developed the Decision Tree and used a paired-samples t-test.",
    ),
    (
        "Ng Le Yi",
        "Led data understanding, inspection and cleaning. Investigated PAY_X and "
        "analysed credit limit vs default. Designed the Streamlit interface and "
        "built the prediction page. Developed the ANN and used Welch's ANOVA.",
    ),
    (
        "Sydney Jee Seu Ning",
        "Planned modelling and deployment, validated the cleaned data and analysed "
        "age vs default. Built the main app, model registry and Model Performance "
        "page and managed dependencies. Developed Gaussian Naive Bayes and used "
        "Welch's two-sample t-test.",
    ),
]
STYLE = """<style>
.ab-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:6px 0 12px;align-items:stretch}.ab-team-grid{grid-auto-rows:1fr}.ab-card{background:#F5F5E9;border:1px solid #C4D2BD;border-radius:15px;padding:16px 20px;color:#354A38;box-sizing:border-box;font-size:15px;line-height:1.6}.ab-title{font-family:Georgia,serif;font-size:23px;margin-bottom:8px}.ab-card ul{margin:0;padding-left:20px}.ab-card li+li{margin-top:5px}.ab-team{padding:0;overflow:hidden}.ab-team-head{padding:12px 20px;font-size:18px;font-weight:600;display:flex;justify-content:space-between;gap:12px}.ab-team-body{padding:14px 20px}.ab-tech{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:6px 0 12px}.ab-tech .ab-card{padding:12px 16px}.ab-muted{color:#61715B;font-size:13px}@media(max-width:750px){.ab-grid,.ab-tech{grid-template-columns:1fr}.ab-team-grid{grid-auto-rows:auto}}
</style>"""

def card(title, content):
    return f'<div class="ab-card"><div class="ab-title">{escape(title)}</div>{content}</div>'

def bullets(items):
    return '<ul>'+''.join(f'<li>{escape(x)}</li>' for x in items)+'</ul>'

def grid(items, cls='ab-grid'):
    st.html(f'<div class="{cls}">'+''.join(items)+'</div>')

def render_about():
    st.html(STYLE)
    page_header('About & Limitations', 'BMDS2003 Data Science · Project documentation')
    st.html(card('Educational prototype', 'Credora supports academic exploration and human review. It is not a production-ready banking system and must not be used for real credit decisions.'))
    st.subheader('Meet the team')
    colors = [('#C4D9DF','#304D60','SVM'),('#D6CBE2','#514363','DT'),('#E5B8B5','#613D43','ANN'),('#EBDDAD','#65552D','NB')]
    cards = []
    for (name, responsibility),(color,ink,model) in zip(TEAM,colors):
        cards.append(f'<div class="ab-card ab-team"><div class="ab-team-head" style="background:{color};color:{ink}"><span>{escape(name)}</span><span>{model}</span></div><div class="ab-team-body">{escape(responsibility)}</div></div>')
    grid(cards, "ab-grid ab-team-grid")
    st.subheader('Technology stack')
    grid([card(n,escape(d)) for n,d in [('Python','Core programming language'),('pandas & NumPy','Data handling and numerical operations'),('scikit-learn','Model training and evaluation'),('Streamlit','Application interface'),('joblib','Model and preprocessing persistence')]],'ab-tech')
    st.caption('See requirements.txt for dependency versions.')
    st.subheader('Understanding the limitations')
    grid([
        card('Operational limitations',bullets(['One customer at a time; batch upload is not supported.','All 23 predictors must be valid.','The application uses pre-trained models and fitted preprocessing components. No retraining is performed within the application.'])),
        card('Model limitations',bullets(['False alarms and missed payment cases not detected are possible.','Probability estimates have not been verified for calibration. SVM decision scores are not probabilities.','Model scores are not compared or averaged.','Meeting benchmarks alone does not establish the best model.'])),
        card('Data & generalisation',bullets(['Historical data from a limited customer population may not reflect current economic conditions.','Results may not generalise to other banks, countries or customer groups.','Rare or unusual profiles may be predicted less reliably.'])),
        card('Bias & fairness',bullets(['Inputs include sex, education, marital status and age. Historical patterns may affect demographic groups differently.','Similar predictive performance across demographic groups cannot be assumed without dedicated fairness evaluation.','Human review alone does not establish fairness.']))])
    st.subheader('Responsible use')
    st.html(card('Human review and privacy',bullets(['Predictions are estimates, not guaranteed outcomes.','The application never approves or rejects credit automatically.','Demo customers are fictional; their predictions are not model evaluation results.','Real customer personal information must not be used in demonstrations.'])))
    st.subheader('Project documentation')
    with st.expander('Dataset background'):
        st.markdown('The *Default of Credit Card Clients* dataset from the UCI Machine Learning Repository contains 30,000 credit card customers in Taiwan, with 23 predictors and a next-month payment target. See Overview for the distribution.')
        st.write('Repayment status codes −2 and 0 are not explicitly defined in the official dataset documentation. They are retained as separate categories without assuming exact meanings beyond what the data supports.')
    with st.expander('Customer input requirements'):
        st.markdown("""- All 23 predictors are required as whole numbers in the shared input format.
- Sex: 1 or 2; education: 0–4; marital status: 0–3; age: 18–100.
- Credit limit must be greater than zero.
- Repayment status codes: −2 to 9.
- Payment amounts must be non-negative; bill amounts may be negative, zero or positive.
- Invalid values are rejected with an explanation and are not automatically corrected.""")
    with st.expander('Academic disclaimer'):
        st.write('Developed for the BMDS2003 Data Science assignment. AI assistance must comply with the lecturer’s permitted scope and be appropriately declared in the team’s AI Usage Disclosure Forms.')
    with st.expander('References'):
        st.markdown('Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480.')
        st.markdown('UCI Machine Learning Repository. [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).')
    page_footer()

if __name__ == '__main__':
    render_about()

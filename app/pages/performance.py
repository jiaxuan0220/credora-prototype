from pathlib import Path
import pandas as pd
import streamlit as st
from html import escape

METRICS_PATH = Path(__file__).resolve().parents[1] / 'assets' / 'model_metrics.csv'
MODELS = [('svm','SVM','#C4D9DF'), ('ann','ANN','#E5B8B5'), ('naive_bayes','NB','#EBDDAD'), ('decision_tree','DT','#D6CBE2')]
TARGET_ACCURACY, TARGET_RECALL = .70, .65
BASELINE_ACCURACY = 4673 / 6000
NUMERIC = ['test_size','accuracy','default_precision','default_recall','default_f1','roc_auc','tp','tn','fp','fn']

def pct(v):
    return '—' if pd.isna(v) else f'{v:.2%}'

def panel(label, value, detail):
    st.html(f'<div class="perf-card"><div class="perf-muted">{label}</div><div class="perf-number">{value}</div><div class="perf-muted">{detail}</div></div>')

def chart(df, metric, title, target, baseline):
    # CSS bars share a fixed 0–100% scale; the dashed line marks the target.
    rows = []
    for key, name, color in MODELS + [('baseline','Baseline','#C8CEC3')]:
        v = baseline if key == 'baseline' else df.loc[key,metric]
        bar = '<span class="perf-pending">Pending</span>' if pd.isna(v) else f'<div class="perf-bar" style="width:{v*100:.6f}%;background:{color}"></div>'
        rows.append(f'<div class="perf-chart-row"><span>{name}</span><div class="perf-track">{bar}<i style="left:{target*100}%"></i></div><strong>{pct(v)}</strong></div>')
    st.html(f'<div class="perf-card"><h3>{title}</h3><div class="perf-muted">Target ≥ {target:.0%}</div>{"".join(rows)}<div class="perf-axis"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div><div class="perf-muted">┄ Project benchmark · {target:.0%}</div></div>')

def render_performance():
    st.title('Model Performance.')
    st.caption('Compare model performance on the shared hold-out test set.')
    try:
        df = pd.read_csv(METRICS_PATH)
        required = {'model_id','model_name',*NUMERIC}
        if not required.issubset(df.columns) or df.model_id.duplicated().any():
            raise ValueError('Missing required columns or duplicate model IDs.')
        for col in NUMERIC:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.set_index('model_id').reindex([m[0] for m in MODELS])
    except (OSError, ValueError) as exc:
        st.error(f'Unable to load evaluation metrics: {exc}')
        return
    ready = df.dropna(subset=['accuracy','default_recall'])
    met = int(((ready.accuracy >= TARGET_ACCURACY) & (ready.default_recall >= TARGET_RECALL)).sum())
    for col, args in zip(st.columns(4), [('Test customers','6,000','Shared hold-out test set'),('Accuracy target','≥70%','Overall correctness'),('Recall target','≥65%','Missed payment detection'),('Targets achieved',f'{met} / {len(ready)}',f'{4-len(ready)} model' + (' pending' if len(ready)==3 else 's pending'))]):
        with col: panel(*args)
    st.html(f'''<div class="perf-card perf-baseline"><h3>Why accuracy alone is not enough</h3><div class="perf-baseline-grid"><div><div class="perf-number">{BASELINE_ACCURACY:.2%}</div><div class="perf-muted">Baseline accuracy</div></div><div><div class="perf-number" style="color:var(--default-text)">0.00%</div><div class="perf-muted">Baseline missed payment recall</div></div><div>Predicting repayment for all 6,000 customers correctly classifies 4,673 but misses all 1,327 actual missed payment cases.</div></div></div>''')
    st.subheader('Benchmark Comparison')
    a,b = st.columns(2)
    with a: chart(df,'accuracy','Overall Accuracy',TARGET_ACCURACY,BASELINE_ACCURACY)
    with b: chart(df,'default_recall','Missed Payment Recall',TARGET_RECALL,0.)
    st.caption('Both benchmarks must be achieved under the same model decision rule.')
    st.subheader('Evaluation Summary')
    rows=[]
    for key,name,color in MODELS:
        r=df.loc[key]
        pending=pd.isna(r.accuracy) or pd.isna(r.default_recall)
        count=int(r.accuracy>=TARGET_ACCURACY)+int(r.default_recall>=TARGET_RECALL)
        status='Pending' if pending else ('2 of 2 · Met' if count==2 else f'{count} of 2 · Unmet')
        cells=[]
        for field,target in [('accuracy',TARGET_ACCURACY),('default_precision',None),('default_recall',TARGET_RECALL),('default_f1',None)]:
            v=r[field]; cls='' if target is None or pd.isna(v) else ('perf-pass' if v>=target else 'perf-fail')
            cells.append(f'<td class="{cls}">{pct(v)}</td>')
        auc='—' if pd.isna(r.roc_auc) else f'{r.roc_auc:.4f}'
        rows.append(f'<tr><td><span class="perf-dot" style="background:{color}"></span>{name}</td>{"".join(cells)}<td>{auc}</td><td>{status}</td></tr>')
    st.html('<div class="perf-card perf-table-wrap"><table class="perf-table"><thead><tr>'+''.join(f'<th>{h}</th>' for h in ['Model','Accuracy','Precision','Recall','F1','ROC-AUC','Targets'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>')
    st.caption('Precision, Recall and F1 refer to the missed payment class. ROC-AUC uses a 0–1 scale. Benchmark status uses unrounded values.')
    st.subheader('Confusion Matrix')
    st.caption('Understand where each model makes correct and incorrect predictions.')
    with st.container(key='performance_model_selector'):
        selected=st.segmented_control('Model', [m[1] for m in MODELS], default='SVM', key='performance_cm_model', label_visibility='collapsed', width='stretch') or 'SVM'
    key=next(m[0] for m in MODELS if m[1]==selected)    
    r=df.loc[key]
    if r[['tn','fp','fn','tp']].isna().any():
        st.html('<div class="perf-card">Evaluation results pending. The confusion matrix will appear when metrics are available.</div>')
    else:
        tn,fp,fn,tp=(int(r[k]) for k in ['tn','fp','fn','tp'])
        def cell(n, label, detail, cls):
            return f'<div class="perf-cell {cls}"><small>{label}</small><div class="perf-number">{n:,}</div><small>{detail}</small></div>'
        matrix = '<div class="perf-card"><div class="perf-matrix"><div></div><div>Predicted Repayment</div><div>Predicted Missed Payment</div><div>Actual Repayment</div>'+cell(tn,'TN','Correct repayment','correct')+cell(fp,'FP','False alarm','alarm')+'<div>Actual Missed Payment</div>'+cell(fn,'FN','Missed case','missed')+cell(tp,'TP','Correct detection','correct')+'</div></div>'
        items = [(tp,'Correct detection (TP)','Correctly identified actual missed payments.','perf-pass'),(fn,'Missed cases (FN)','Failed to detect actual missed payments.','perf-fail'),(fp,'False alarms (FP)','Incorrectly flagged customers who repaid.','perf-alarm'),(tn,'Correct repayment (TN)','Correctly identified customers who repaid.','perf-pass')]
        details = ''.join(f'<div class="perf-explain-item"><strong class="{cls}">{n:,}</strong><b>{label}</b><span>{desc}</span></div>' for n,label,desc,cls in items)
        st.html(f'<div class="perf-cm-layout">{matrix}<div class="perf-card"><h3>Understanding the results</h3><div class="perf-explain-grid">{details}</div></div></div>')
    st.divider()
    st.caption('CREDORA · Credit Risk Intelligence · Educational prototype · Decision support only')

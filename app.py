"""SolarScope Studio: educational forecasting and underperformance modelling companion."""
from __future__ import annotations

import hashlib
import base64
import html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from data_utils import REPLIT_URL, FEATURES, latest_input, synthetic_data
from models import train_and_evaluate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).parent
NAVY = '#17243A'
ORANGE = '#F18B22'
TEAL = '#187F82'
LIGHT = '#F6F4EF'

st.set_page_config(page_title='SolarScope Studio | HCT Capstone', page_icon='☀️', layout='wide', initial_sidebar_state='expanded')

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"], [data-testid="stApp"] {font-family:'DM Sans',sans-serif;}
[data-testid="stAppViewContainer"] {background:#F6F4EF;}
.block-container {max-width:1460px; padding-top:2rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#17243A;}
[data-testid="stSidebar"] * {color:#EDEFF5!important;}
[data-testid="stSidebar"] [data-testid="stFileUploader"] {border-color:#627086;}
[data-testid="stSidebar"] [data-testid="stAlert"] * {color:#27374E!important;}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {border-radius:9px;}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {background:#293A55;}
[data-testid="stSidebar"] button[kind="secondary"] {background:#273850;}
[data-testid="stMetric"] {padding:17px 18px;background:#FFFFFF;border:1px solid #E2E0D8;border-radius:13px;box-shadow:0 4px 12px #17243A08;}
[data-testid="stMetricLabel"] p {color:#697387!important;font-size:.86rem;font-weight:600;}
[data-testid="stMetricValue"] {font-family:'Space Grotesk',sans-serif;font-size:clamp(1.1rem,2.25vw,1.85rem);overflow-wrap:anywhere;line-height:1.2;}
[data-testid="stMetricValue"]>div{white-space:normal!important;overflow-wrap:anywhere;}
[data-testid="stMetric"]{min-width:0;overflow:visible;}
[data-testid="stHorizontalBlock"]>div{min-width:0;}
[data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:14px;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif;letter-spacing:-.035em;color:#17243A;}
h1 {font-weight:700;}
.hero {padding:28px 30px;border-radius:17px;background:linear-gradient(112deg,#17243A 0%,#253B56 70%,#28525A 100%);color:#FFF;margin-bottom:23px;box-shadow:0 16px 35px #17243A19;}
.hero h1 {font-family:'Space Grotesk',sans-serif;color:#FFF;margin:0 0 5px;font-size:clamp(1.65rem,3vw,2.5rem);}
.hero p {color:#DEE7F0;margin:8px 0 0;line-height:1.6;}
.eyebrow {font-size:.7rem;letter-spacing:.20em;color:#E99535;font-weight:800;text-transform:uppercase;margin-bottom:9px;}
.section-eyebrow {color:#DC7720;font-size:.77rem;font-weight:800;letter-spacing:.16em;margin:16px 0 4px;}
.panel {background:#FFF;border:1px solid #E1DFD7;border-radius:13px;padding:21px;margin:12px 0;}
.panel h3 {margin:0 0 8px;font-size:1.15rem;}
.panel p {margin:0;color:#4D5B6E;line-height:1.6;}
.note {padding:14px 17px;background:#FFF6E9;border-left:4px solid #F18B22;border-radius:8px;color:#473D2F;margin:12px 0;}
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {border-radius:10px;}
[data-testid="stTabs"] [role="tablist"] {flex-wrap:wrap;}
[data-testid="stDataFrame"] {border:1px solid #DADDDC;border-radius:10px;overflow:hidden;}
[data-testid="stForm"] {background:#FFFFFF;border:1px solid #E1DFD7;padding:1.05rem;border-radius:13px;}
.small {font-size:.83rem;color:#677183;}
@media(max-width:680px){.block-container {padding:1rem .75rem 2rem}.hero{padding:22px 18px}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_demo_data():
    return synthetic_data()


def get_dataset():
    st.sidebar.markdown('### ☀️ SolarScope')
    st.sidebar.caption('HCT  ·  DUBAI ACADEMIC CITY')
    st.sidebar.markdown('**MODEL STUDIO**')
    st.sidebar.divider()
    # Public deployment uses embedded synthetic records only. No data uploader in sidebar.
    st.session_state['data_label']='SYNTHETIC EXAMPLE DATA'
    return load_demo_data(),[]


def get_results(df):
    # Cache only within this session; uploaded production data is not held in shared cache.
    fingerprint = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    if st.session_state.get('fingerprint') != fingerprint:
        with st.spinner('Evaluating chronological forecasting and classification models…'):
            st.session_state['result']=train_and_evaluate(df)
            st.session_state['fingerprint']=fingerprint
    return st.session_state['result']


def banner(tag, title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{tag}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def heading(kicker, title):
    st.markdown(f'<div class="section-eyebrow">{kicker}</div>',unsafe_allow_html=True)
    st.subheader(title)


def source_note():
    st.caption(f"SOURCE: {st.session_state['data_label']}   •   {len(DF):,} days   •   {DF.date.min():%d %b %Y} to {DF.date.max():%d %b %Y}")


def style_axes(ax):
    ax.set_facecolor('#FFFFFF')
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#CFD5DA')
    ax.grid(axis='y',alpha=.16,color=NAVY)
    ax.tick_params(labelsize=9,colors='#49566B')
    ax.set_axisbelow(True)


def render_figure(fig):
    """Server-rendered chart: avoids client-side Plotly module loading failures."""
    st.pyplot(fig, clear_figure=True, use_container_width=True)
    plt.close(fig)


def plot_energy(df, short=False):
    fig,ax=plt.subplots(figsize=(11,3.25 if short else 4.6),layout='constrained')
    ax.plot(df.date,df.production_kwh,color=ORANGE,lw=2.2,label='Actual energy')
    ax.plot(df.date,df.simulation_kwh,color=TEAL,lw=1.8,ls='--',label='Simulated reference')
    ax.fill_between(df.date,df.production_kwh,color=ORANGE,alpha=.10)
    ax.set_ylabel('Energy (kWh)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2,frameon=False,fontsize=9)
    style_axes(ax)
    return fig


def bar_comparison(comparison):
    fig,ax=plt.subplots(figsize=(6,3.2),layout='constrained')
    ax.barh(comparison['Method'],comparison['MAE (kWh)'],color=[ORANGE,TEAL][:len(comparison)])
    ax.set_xlabel('Mean absolute error (kWh) · lower is better')
    ax.invert_yaxis()
    style_axes(ax)
    return fig


def regression_comparison(predictions,method):
    fig,ax=plt.subplots(figsize=(10,4.1),layout='constrained')
    ax.plot(predictions['Date'],predictions['Actual kWh'],color=NAVY,lw=2.1,label='Actual production')
    ax.plot(predictions['Date'],predictions['Selected Forecast kWh'],color=ORANGE,lw=2.0,label='Prediction · '+method)
    ax.set_ylabel('Production (kWh)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.15),ncol=2,frameon=False,fontsize=9)
    style_axes(ax)
    return fig


def confusion_plot(cm):
    fig,ax=plt.subplots(figsize=(5,3.5),layout='constrained')
    mat=np.array(cm,dtype=float)
    ax.imshow(mat,cmap='Oranges',aspect='auto')
    for (r,c),v in np.ndenumerate(mat):
        ax.text(c,r,f'{int(v):,}',ha='center',va='center',fontweight='bold',fontsize=15,color=NAVY)
    ax.set_xticks([0,1],labels=['Predicted No','Predicted Yes'])
    ax.set_yticks([0,1],labels=['Actual No','Actual Yes'])
    ax.set_xlabel('Prediction')
    ax.set_ylabel('Observed proxy label')
    ax.tick_params(length=0,labelsize=9)
    for spine in ax.spines.values():spine.set_visible(False)
    return fig


def monthly_plot(monthly):
    labels=monthly['month'].astype(str).tolist()
    x=np.arange(len(monthly))
    width=.39
    fig,ax=plt.subplots(figsize=(10,4.0),layout='constrained')
    ax.bar(x-width/2,monthly['production_kwh'],width,label='Actual energy',color=ORANGE)
    ax.bar(x+width/2,monthly['simulation_kwh'],width,label='Simulated reference',color=TEAL)
    ax.set_xticks(x,labels=labels,rotation=35,ha='right')
    ax.set_ylabel('Energy (kWh)')
    ax.legend(loc='upper right',frameon=False,fontsize=9)
    style_axes(ax)
    return fig


def embedded_screenshot(name,caption):
    """Base64 inline media avoids file-storage lookup errors in Streamlit Cloud."""
    img=ROOT/'assets'/name
    if img.exists():
        encoded=base64.b64encode(img.read_bytes()).decode('ascii')
        st.markdown('<figure style="margin:0 0 20px"><img src="data:image/webp;base64,'+encoded+'" style="display:block;width:100%;max-width:100%;height:auto;border-radius:12px;border:1px solid #D7DADD" alt="SolarScope Replit dashboard screenshot, including navigation sidebar"/><figcaption style="margin-top:6px;font-size:.82rem;color:#66758A">'+html.escape(caption)+'</figcaption></figure>',unsafe_allow_html=True)
    else:
        st.info('The website screenshot is not in this GitHub repository. The Replit website link below still works independently.')


def page_home():
    banner('CIS4913 · CAPSTONE PROJECT I','SolarScope / Model Studio','Intelligent Solar Monitoring & Forecasting Platform · HCT Dubai Academic City')
    source_note()
    a,b,c,d=st.columns(4)
    a.metric('Records',f'{len(DF):,}')
    b.metric('Total energy',f'{DF.production_kwh.sum()/1000:,.1f} MWh')
    c.metric('Average daily yield',f'{DF.production_kwh.mean():,.0f} kWh')
    label=((DF.simulation_kwh>0)&((DF.simulation_kwh-DF.production_kwh)/DF.simulation_kwh>.2))
    d.metric('Potential shortfall days',f'{int(label.sum()):,}')
    st.info('Academic demonstration: these figures come from generated example records, not campus measurements.')
    heading('01 / SYSTEM AT A GLANCE','From rooftop solar data to decisions')
    l,r=st.columns([1.5,1])
    with l:
        render_figure(plot_energy(DF.tail(65),True))
    with r:
        st.markdown('''<div class="panel"><h3>01  ·  Predict energy</h3><p>Estimate the next day's solar production in kWh and compare Random Forest Regression against a historical-average baseline.</p></div><div class="panel"><h3>02  ·  Detect shortfall risk</h3><p>Experiment with Yes/No underperformance classification from prior-day signals. Separately apply the 20% and 30% observed alert rules.</p></div>''',unsafe_allow_html=True)
    heading('02 / PROJECT OBJECTIVES','What our platform aims to deliver')
    c1,c2,c3=st.columns(3)
    for c,title,desc in [(c1,'Next-day forecasting','Compare model predictions with observed energy on held-out calendar dates.'),(c2,'Underperformance insights','Identify potential low-production patterns and explain alert thresholds.'),(c3,'Operational dashboards','Present approved trends, model evidence and the linked SolarScope website.')]:
        with c:
            st.markdown(f'<div class="panel"><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    st.caption('General Services permitted use of campus solar data for the project, but third-party hosting permission should be confirmed separately.')


def prepare_sample(prefix, x, kind):
    """Explicit examples override only permissible lagged predictor values."""
    profile=st.session_state.get(prefix,'Latest observed day')
    a=x.copy()
    if profile=='Sunny / strong production':
        a.loc[:,'production_lag1']=min(8000.,max(3000.,float(x.production_lag1.iloc[0])*1.25))
        a.loc[:,'irradiation_lag1']=min(10000.,max(4500.,float(x.irradiation_lag1.iloc[0])*1.25))
        a.loc[:,'availability_lag1']=99.
        a.loc[:,'production_lag2']=a.production_lag1.iloc[0]*.95
        a.loc[:,'production_lag3']=a.production_lag1.iloc[0]*.90
        a.loc[:,'mean7']=a.production_lag1.iloc[0]*.92
    elif profile=='Low-production scenario':
        a.loc[:,'production_lag1']=max(100.,float(x.production_lag1.iloc[0])*.57)
        a.loc[:,'irradiation_lag1']=max(100.,float(x.irradiation_lag1.iloc[0])*.62)
        a.loc[:,'availability_lag1']=91.
        a.loc[:,'production_lag2']=a.production_lag1.iloc[0]*1.1
        a.loc[:,'production_lag3']=a.production_lag1.iloc[0]*1.15
        a.loc[:,'mean7']=a.production_lag1.iloc[0]*1.12
        if kind=='classification': a.loc[:,'shortfall_lag1']=1.
    return a


def sample_picker(prefix, x, kind):
    st.markdown('**Load an example profile**')
    choices=['Latest observed day','Sunny / strong production','Low-production scenario']
    if prefix not in st.session_state:st.session_state[prefix]=choices[0]
    cols=st.columns(3)
    for col,name in zip(cols,choices):
        with col:
            if st.button(name,key=f'{prefix}_{name}',use_container_width=True,type='primary' if st.session_state[prefix]==name else 'secondary'):
                st.session_state[prefix]=name
                st.rerun()
    st.caption('All three profiles are illustrative inputs; their values do not change the training dataset. Some engineered features are held constant for clarity.')
    return prepare_sample(prefix,x,kind)


def page_regression():
    banner('01 / MACHINE LEARNING','Solar Production · Regression','Predict next-day solar electricity production in kWh.')
    source_note()
    scores=RESULT.regression
    chosen=RESULT.forecast_method
    a,b,c,d=st.columns(4)
    a.metric('Forecast method','RF regression' if chosen=='Random Forest' else '7-day average')
    st.caption(f'Forecast method: {chosen}')
    b.metric('MAE',f"{scores[chosen]['MAE (kWh)']:,.1f} kWh")
    c.metric('RMSE',f"{scores[chosen]['RMSE (kWh)']:,.1f} kWh")
    d.metric('MAPE',f"{scores[chosen]['MAPE (%)']:.2f}%" if scores[chosen]['MAPE (%)'] is not None else 'N/A')
    st.caption('The method shown is selected on held-out test MAE, which can make the comparison optimistic. Use a new final period for independent validation.')
    heading('MODEL EVIDENCE','Actual vs predicted production')
    p=RESULT.predictions
    render_figure(regression_comparison(p,chosen))
    left,right=st.columns([1.2,1])
    with left:
        heading('TRY IT YOURSELF','Next-day prediction simulator')
        day,x=latest_input(DF)
        if x.isna().any(axis=None):
            st.error('Recent calendar days or features are incomplete; a next-day prediction cannot be calculated.')
        else:
            sample=sample_picker('reg_sample',x,'regression')
            with st.form('regression_inputs'):
                a,b=st.columns(2)
                prod=a.number_input('Yesterday · Production (kWh)',min_value=0.,value=float(sample.production_lag1.iloc[0]),step=100.)
                irr=b.number_input('Yesterday · Irradiation (Wh/m²)',min_value=0.,value=float(sample.irradiation_lag1.iloc[0]),step=100.)
                availability=a.slider('Yesterday · System availability (%)',0.,100.,float(sample.availability_lag1.iloc[0]),step=.5)
                submit=st.form_submit_button('Generate solar forecast',use_container_width=True,type='primary')
            if submit:
                sample.loc[:,'production_lag1']=prod
                sample.loc[:,'irradiation_lag1']=irr
                sample.loc[:,'availability_lag1']=availability
                rf=float(RESULT.forecast_model.predict(sample)[0])
                baseline=float(sample.mean7.iloc[0])
                st.session_state['reg_output']=(day,rf,baseline)
            out=st.session_state.get('reg_output')
            if out:
                st.metric(f'Selected-method estimate · {out[0]:%d %b %Y}',f'{out[1] if chosen=="Random Forest" else out[2]:,.0f} kWh')
                st.caption(f'Random Forest: {out[1]:,.0f} kWh  ·  Historical average: {out[2]:,.0f} kWh')
                if chosen!='Random Forest':st.info('The baseline uses the prior seven-day average; changing one lag input does not update that historical average.')
    with right:
        heading('COMPARE ALGORITHMS','Which model performs better?')
        comparison=pd.DataFrame(scores).T.reset_index(names='Method')
        st.dataframe(comparison,hide_index=True,use_container_width=True)
        render_figure(bar_comparison(comparison))
        st.info('No external future weather values or tomorrow’s measured irradiation are used as model inputs.')


def page_classification():
    banner('02 / MACHINE LEARNING','Underperformance · Classification','Experimental Yes / No estimation of next-day potential production shortfalls.')
    source_note()
    st.markdown('<div class="note"><b>Target:</b> Yes when observed actual production is over 20% below the same-day simulated-energy reference. This is a derived proxy, <b>not</b> an independently verified equipment fault.</div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    a.metric('Training positives',f'{RESULT.positive_train:,}')
    b.metric('Test positives',f'{RESULT.positive_test:,}')
    c.metric('Classifier trained','YES' if RESULT.classifier is not None else 'NO')
    if RESULT.classifier is None:
        st.error('The chronological training period contains only one label. There is not enough variation for a reliable Yes/No model.')
    else:
        threshold=st.slider('Experimental classification decision threshold',0.10,0.90,0.25,0.05,help='Lower thresholds find more potential shortfalls but can generate more false alarms. This slider is for exploration, not a validated operating setting.')
        probabilities=RESULT.predictions['Underperformance Probability'].to_numpy(float)
        targets=RESULT.predictions['Underperformance Actual'].to_numpy(int)
        classifications=(probabilities>=threshold).astype(int)
        ev={'accuracy':accuracy_score(targets,classifications), 'precision':precision_score(targets,classifications,zero_division=0), 'recall':recall_score(targets,classifications,zero_division=0), 'f1':f1_score(targets,classifications,zero_division=0), 'confusion':confusion_matrix(targets,classifications,labels=[0,1]).tolist()}
        st.caption('The default demonstration threshold is 0.25, chosen for interactive exploration; the model is not probability-calibrated. Adjustments are evaluated on the same holdout and do not establish operating performance.')
        a,b,c,d=st.columns(4)
        a.metric('Accuracy',f"{ev['accuracy']:.1%}")
        b.metric('Precision',f"{ev['precision']:.1%}")
        c.metric('Recall',f"{ev['recall']:.1%}" if RESULT.positive_test>0 else 'N/A')
        d.metric('F1-score',f"{ev['f1']:.1%}" if RESULT.positive_test>0 else 'N/A')
        if RESULT.positive_train<20 or RESULT.positive_test<5:
            st.warning('Too few positive cases to validate underperformance classification. In particular, test recall and F1 are not informative when no positive examples appear in the test window.')
        left,right=st.columns([1,1.15])
        with left:
            heading('MODEL EVIDENCE','Confusion matrix')
            cm=np.asarray(ev['confusion'])
            render_figure(confusion_plot(cm))
            st.caption('The model estimates a proxy shortfall label, not physical faults or cyber incidents.')
        with right:
            heading('TRY IT YOURSELF','Example risk scenarios')
            day,x=latest_input(DF)
            if x.isna().any(axis=None):
                st.warning('Prediction inputs are incomplete due to missing dates or values.')
            else:
                example=sample_picker('class_sample',x,'classification')
                with st.form('classification_inputs'):
                    prod=st.number_input('Yesterday · Energy production (kWh)',min_value=0.,value=float(example.production_lag1.iloc[0]),step=100.)
                    avail=st.slider('Yesterday · Availability (%)',0.,100.,float(example.availability_lag1.iloc[0]),step=.5)
                    was_flagged=st.checkbox('Yesterday had potential underperformance',value=bool(example.shortfall_lag1.iloc[0]))
                    submit=st.form_submit_button('Classify next-day risk',type='primary',use_container_width=True)
                if submit:
                    example.loc[:,'production_lag1']=prod
                    example.loc[:,'availability_lag1']=avail
                    example.loc[:,'shortfall_lag1']=int(was_flagged)
                    probability=float(RESULT.classifier.predict_proba(example)[0,list(RESULT.classifier.classes_).index(1)])
                    st.session_state['classification_output']=(day,probability)
                if 'classification_output' in st.session_state:
                    date,prob=st.session_state['classification_output']
                    if prob>=threshold:st.warning('Predicted class: YES · Potential shortfall')
                    else:st.success('Predicted class: NO · No shortfall predicted')
                    st.metric('Model-estimated Yes score',f'{prob:.1%}')
                    st.caption(f'Current demonstration threshold: {threshold:.0%}')
                    st.progress(max(0.,min(1.,prob)))
                    st.caption('Uncalibrated experimental score, not a verified probability of system failure.')
    heading('RULE ENGINE','Observed underperformance checker')
    st.write('When both actual and expected production are known, a straightforward rule is more transparent than predicting an already-observed outcome.')
    col1,col2=st.columns(2)
    expected=col1.number_input('Expected / simulated generation (kWh)',min_value=1.,value=5000.,step=100.,key='obs_expected')
    actual=col2.number_input('Actual generation (kWh)',min_value=0.,value=3750.,step=100.,key='obs_actual')
    shortfall=100*(expected-actual)/expected
    a,b=st.columns(2)
    a.metric('Observed shortfall',f'{shortfall:.1f}%')
    if shortfall>30:b.error('CRITICAL · More than 30% below expected')
    elif shortfall>20:b.warning('WARNING · More than 20% below expected')
    else:b.success('NORMAL · No 20% rule breached')
    st.caption('The 20% and 30% thresholds are proposed academic prototype rules; calibrate against forecast residuals and General Services review before operational use.')


def page_data():
    banner('03 / EXPLORE','Historical Data & Evaluation','Explore your selected sample, review data quality, and inspect the honest train/test split.')
    source_note()
    missing=pd.date_range(DF.date.min(),DF.date.max(),freq='D').difference(DF.date)
    a,b,c,d=st.columns(4)
    a.metric('Observations',len(DF))
    b.metric('Missing dates',len(missing))
    c.metric('Missing kWh cells',int(DF.production_kwh.isna().sum()))
    d.metric('Test sample size',len(RESULT.test))
    render_figure(plot_energy(DF))
    tab1,tab2,tab3=st.tabs(['Monthly performance','Evaluation records','Data dictionary'])
    with tab1:
        monthly=DF.assign(month=DF.date.dt.to_period('M').astype(str)).groupby('month',as_index=False)[['production_kwh','simulation_kwh']].sum()
        render_figure(monthly_plot(monthly))
        st.caption('Missing date(s): '+', '.join(d.strftime('%Y-%m-%d') for d in missing) if len(missing) else 'No missing calendar dates in the selected span.')
    with tab2:
        st.write(f'**Training window:** {RESULT.train.date.min():%d %b %Y} to {RESULT.train.date.max():%d %b %Y} · {len(RESULT.train)} rows')
        st.write(f'**Holdout window:** {RESULT.test.date.min():%d %b %Y} to {RESULT.test.date.max():%d %b %Y} · {len(RESULT.test)} rows')
        st.dataframe(RESULT.predictions,use_container_width=True,hide_index=True)
        st.download_button('Download evaluation CSV',RESULT.predictions.to_csv(index=False).encode(),file_name='solarscope_evaluation.csv',mime='text/csv')
    with tab3:
        st.dataframe(pd.DataFrame([
            ('production_kwh','Daily actual energy output','kWh'),('simulation_kwh','General Services simulated reference, or fictional demo reference','kWh'),('irradiation_whm2','Daily irradiation measurement','Wh/m²'),('availability_pct','Reported availability','%'),('underperformance','Derived observed >20% shortfall proxy','Yes / No'),('production_lag1','Previous calendar day actual production','kWh'),('mean7','Previous seven calendar days mean actual production','kWh')],columns=['Variable','Meaning','Unit']),hide_index=True,use_container_width=True)
    if ISSUES:
        with st.expander('Import warnings'):
            st.write(ISSUES[:25])


def page_site():
    banner('04 / CONNECTED PROJECT','The SolarScope Website','The production-facing website complements this Streamlit machine-learning laboratory.')
    embedded_screenshot('solarscope_0.webp','Screenshot from your existing SolarScope Replit website, with sidebar retained.')
    st.link_button('Open the SolarScope website',REPLIT_URL,type='primary',use_container_width=True)
    st.caption('Replit development links can expire or become unavailable when the workspace is stopped.')
    heading('HOW THE SYSTEMS RELATE','One project, two complementary applications')
    c1,c2=st.columns(2)
    with c1:st.markdown('<div class="panel"><h3>Replit · Operational dashboard</h3><p>Solar production, historic analytics, site-facing forecast display, simulated security center, alerts, faculty and public views.</p></div>',unsafe_allow_html=True)
    with c2:st.markdown('<div class="panel"><h3>Streamlit · Model laboratory</h3><p>Transparent regression and classification experiments with example forms, test metrics, prediction charts, and downloadable evaluation records.</p></div>',unsafe_allow_html=True)
    st.warning('These are currently separate applications. Streamlit does not automatically update the Replit site or its alert database.')
    cols=st.columns(2)
    with cols[0]:embedded_screenshot('solarscope_6.webp','Additional SolarScope interface screenshot.')
    with cols[1]:embedded_screenshot('solarscope_14.webp','Additional SolarScope interface screenshot.')


def page_about():
    banner('05 / DOCUMENTATION','About the Capstone','Project scope, system architecture, analytical methods, and limits.')
    st.markdown('### Intelligent Solar Monitoring and Forecasting Platform at HCT Dubai Academic City Campus')
    st.write('Our Data Science capstone explores how approved rooftop photovoltaic measurements can support next-day energy forecasting, potential underperformance indicators, and accessible analytical views. Existing campus monitoring remains the operational source; our prototype adds modelling and dashboards.')
    heading('WORKFLOW','How the model evidence is produced')
    for n,title,body in [('01','Data understanding','Inspect timestamps, energy generation, simulated reference, irradiation and availability.'),('02','Data preparation','Preserve chronological order, identify missing dates and construct prior-calendar-day features without future values.'),('03','Regression','Train Random Forest Regressor and compare it with the seven-day average benchmark.'),('04','Classification','Train an experimental Random Forest Classifier on a >20% shortfall proxy where at least two training classes exist.'),('05','Evaluation','Use a chronological 80/20 holdout; report MAE, RMSE, MAPE, accuracy, precision, recall and F1 as appropriate.'),('06','Demonstration','Offer two user-controlled prediction examples and connect readers with the separate Replit web dashboard.')]:
        st.markdown(f'<div class="panel"><h3>{n}  ·  {title}</h3><p>{body}</p></div>',unsafe_allow_html=True)
    heading('TEAM & PARTNERS','Capstone context')
    st.write('**Faculty mentor:** Anas Aram  ·  **Partner:** General Services, HCT Dubai Academic City Campus')
    st.write('**Project team:** Noorman Ghaith, Afra Saeed Khamis, Meera Mansor, Amna Yousef, Fatma Mahdi, Rafa Mohammed.')
    heading('SCIENTIFIC INTEGRITY','Important limitations')
    st.warning('Dataset defaults to fictional synthetic examples. The classification label is not a verified fault. Positive examples are scarce in the available campus sample. Security events belong to a separate fictional proof-of-concept, not these forecasting models.')
    st.write('The forecasts are research prototypes. The results should not be used for operational maintenance or security decisions without longer historical validation, stakeholder review, and data-use authorization.')

DF,ISSUES=get_dataset()
try:
    RESULT=get_results(DF)
except Exception as exc:
    st.error(f'Training or evaluation could not complete: {exc}')
    st.stop()

page=st.navigation({
    'PROJECT':[
        st.Page(page_home,title='Overview',icon=':material/home:',url_path='overview'),
        st.Page(page_about,title='About the Project',icon=':material/info:',url_path='about')],
    'MODEL LAB':[
        st.Page(page_regression,title='Regression · Solar kWh',icon=':material/trending_up:',url_path='regression'),
        st.Page(page_classification,title='Classification · Yes/No',icon=':material/rule:',url_path='classification'),
        st.Page(page_data,title='Data & Evaluation',icon=':material/monitoring:',url_path='evaluation')],
    'WEBSITE':[
        st.Page(page_site,title='SolarScope on Replit',icon=':material/open_in_new:',url_path='website')]
},position='sidebar')

st.sidebar.divider()
st.sidebar.caption('Example data only. No private campus measurements are included.')
page.run()
st.divider()
st.caption('SolarScope · CIS4913 Capstone Project I · Academic ML demonstration. Do not interpret proxy anomalies as confirmed faults or security incidents.')

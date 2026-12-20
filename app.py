import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from engine import STACK,MODELS,LABEL,UNIT,X,Y,template,read_data,demo,analyse,evaluate
from report import pdf

st.set_page_config(page_title='CompositeAI • Laminate lab',layout='wide',initial_sidebar_state='expanded')
st.markdown("""<style>
.block-container{max-width:1270px;padding-top:3.7rem}
[data-testid=stSidebar]{background:#fff;border-right:1px solid #dae4e9}
[data-testid=stSidebarContent] {padding-top:0}
.eyebrow{font:700 12px monospace;letter-spacing:1.6px;color:#08776d}
.hero{background:#142e43;border-radius:16px;color:white;padding:23px 26px;margin-bottom:5px}
.hero strong{font-size:30px;letter-spacing:-1px}
.card{background:white;padding:19px 21px;border:1px solid #dae4e9;border-radius:14px}
.card b{font-size:35px;letter-spacing:-1px}
.card small{font-size:14px;color:#526779}
.tag{display:inline-block;color:#824707;background:#fff0cd;border-radius:6px;padding:6px 11px;font:bold 12px monospace}
</style>""",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def simulated():
    return analyse(demo())

with st.sidebar:
    st.markdown('<div class="eyebrow">◆ &nbsp; COMPOSITE AI</div>',unsafe_allow_html=True)
    st.subheader('Panel settings')
    source = st.radio('Dataset',['Synthetic demo','Upload CSV'],horizontal=True)
    fake = source=='Synthetic demo'
    st.download_button('Download blank panel template',template().to_csv(index=False),'panels.csv','text/csv',width='stretch')
    if not fake:
        file = st.file_uploader('Completed panel template',type='csv')
        st.caption('Enter 54 independent panel means. Set approved to 1 on both rows only after independent validation for that combination.')
    st.divider()
    a = st.select_slider('NaOH • % of solution',[4,6,8],6)
    b = st.select_slider('Silane • % of dry fibre mass',[3,4,6],4)
    s = st.radio('Stacking sequence',STACK,index=1,horizontal=True)
    st.markdown(''.join(f'<div style="background:{("#1c4058" if c=="C" else "#ac6b29")};border-radius:4px;margin:3px 0;color:white;text-align:center;font:600 12px monospace;padding:4px">{("CARBON" if c=="C" else "JUTE")}</div>' for c in s),unsafe_allow_html=True)
    model = st.selectbox('Prediction and ranking model',MODELS)
    weight = st.slider('Strength weight (%)',0,100,50,5)
    st.caption(f'Moisture reduction receives {100-weight}% of the score.')

st.markdown(f"""<div class="hero"><div style="color:#8ae3d2" class="eyebrow">JUTE / CARBON &nbsp; • &nbsp; EPOXY LAMINATES</div>
<strong>Laminate performance</strong><br>{s} &nbsp; / &nbsp; {a}% NaOH &nbsp; / &nbsp; {b}% silane</div>""",unsafe_allow_html=True)
if fake:
    st.markdown('<span class="tag">SYNTHETIC DEMO</span> &nbsp; All measurements and rankings are simulated.',unsafe_allow_html=True)
    with st.spinner('Fitting both models…'):
        run = simulated()
else:
    if not file:
        st.info('Upload the completed 54-panel CSV in the sidebar. Keep independent holdouts separate.')
        st.stop()
    raw = file.getvalue()
    try:
        if st.session_state.get('raw')!=raw:
            with st.spinner('Checking panel IDs and fitting both models…'):
                st.session_state.run = analyse(read_data(raw),False)
                st.session_state.raw = raw
        run = st.session_state.run
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.info(f'Uploaded panels • {len(run["eligible"])} user-approved settings. The app cannot verify external validation.')
result = evaluate(run,(a,b,s),weight,model)
rows = result['estimates']
colors = ['#08776d','#5466bf']
for col,r in zip(st.columns(2),[r for r in rows if r['model']==model]):
    col.markdown(f"""<div class="card"><div class="eyebrow">{r['response'].upper()}</div>
    <b>{r['prediction']:.2f}</b> {r['unit']}<br><small>P90 absolute error &nbsp; {r['error90']:.2f} {r['unit']}</small></div>""",unsafe_allow_html=True)
if any(r['prediction']<0 for r in rows):
    st.warning('A model returned a negative estimate. Review the data and model fit before interpretation.')
st.caption(f'{model} • P90 summarises held-out panel errors across all settings. It is not a prediction interval.')
overview,importance,rank,data = st.tabs(['Model comparison','Factor importance','Treatment ranking','Panel data'])
with overview:
    st.subheader('Predictions by model')
    for j,col in enumerate(st.columns(2)):
        rr = rows[j::2]
        fig = go.Figure(go.Bar(x=['Regression','Random Forest'],y=[r['prediction'] for r in rr],
            marker_color=colors,width=.55,texttemplate='%{y:.2f}',textposition='inside',
            error_y=dict(type='data',array=[r['error90'] for r in rr],color='#183343')))
        fig.update_layout(height=245,title=f'{LABEL[j]} ({UNIT[j]})',margin=dict(l=10,r=10,t=55,b=15))
        col.plotly_chart(fig,width='stretch')
    st.caption('Whiskers show ± P90 error for scale. Both models use identical five-fold splits grouped by treatment and stack.')
    st.dataframe(pd.DataFrame([{k:r[k] for k in ['model','response','unit','mae','rmse','r2']} for r in rows]).rename(columns=str.upper).round(3),hide_index=True,width='stretch')
    st.caption('Lower MAE and RMSE indicate smaller errors. Higher R² indicates a better fit. Compare within each response.')
with importance:
    st.subheader('Which inputs affect predictions?')
    for j in range(2):
        fig = go.Figure()
        for n,r in enumerate(rows[j::2]):
            fig.add_bar(name=r['model'],x=list(r['importance']),y=list(r['importance'].values()),marker_color=colors[n])
        fig.update_layout(height=300,title=f"{LABEL[j]} • increase in MAE ({UNIT[j]})",legend=dict(orientation='h',y=-.2),margin=dict(t=55,b=10))
        st.plotly_chart(fig,width='stretch')
    st.caption('Each input is shuffled 20 times within held-out folds. Larger increases indicate greater reliance. Negative values can reflect noise. These are predictive associations.')
with rank:
    st.subheader('Simulated candidates' if fake else 'User-approved combinations')
    ranked = pd.DataFrame(result['ranking'])
    if ranked.empty:
        st.info('No eligible treatments. Check both approval flags per setting and predicted values.')
    else:
        top = ranked.iloc[0]
        st.write(f"**Highest score · {top['stack']} with {top.naoh_pct}% NaOH and {top.silane_pct}% silane**")
        st.caption(f'{model} • {weight}% strength and {100-weight}% lower moisture. Each goal is scaled from 0 to 1 across eligible settings. Constant goals contribute zero. Scores exclude uncertainty.')
        st.dataframe(ranked.round(3),hide_index=True,width='stretch')
        fig = go.Figure()
        for color,stack in zip(colors+['#af6827'],STACK):
            sub = ranked[ranked['stack']==stack]
            fig.add_scatter(x=sub[Y[1]],y=sub[Y[0]],name=stack,mode='markers',marker=dict(size=12,color=color),
                text=[f'{a}% NaOH / {b}% silane' for a,b in sub[X[:2]].values])
        fig.update_layout(xaxis_title='Moisture absorption (%)',yaxis_title='Flexural strength (MPa)',height=350)
        st.plotly_chart(fig,width='stretch')
        st.download_button('Export ranking CSV',ranked.assign(source=run['source'],model=model,strength_weight=weight).to_csv(index=False),f'{"demo" if fake else "uploaded"}_ranking.csv','text/csv')
with data:
    st.subheader('54 panels · 27 combinations')
    st.write('Each row represents an independent panel mean. Moisture is mass gain at equilibrium or the conditioning endpoint. Keep reference and holdout panels separate.')
    st.dataframe(demo() if fake else read_data(raw),hide_index=True,width='stretch')
    st.caption('Approval flags apply only to uploaded data. The demo ranks the entire simulated grid.')
st.download_button('Download technical report · PDF',pdf(result),f'{"DEMO" if fake else "Panels"}_{s}_N{a}_S{b}.pdf','application/pdf',type='primary')
st.caption('Exploratory research only • Independent validation required before engineering use.')

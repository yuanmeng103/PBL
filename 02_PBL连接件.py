"""Run: streamlit run 02_PBL连接件.py"""
from pathlib import Path
import base64
import json
import math
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
FEATURES = ['dp','np','t','hp','fyp','Ec','fcu','dr','fyr','Test_Type','Bearing_Flag']
RANGES = {
    'dp':(17.5,100.0), 'np':(1,6), 't':(5.0,46.0), 'hp':(80.0,300.0),
    'fyp':(240.75,454.0), 'Ec':(17.9,57.3), 'fcu':(20.1,75.4),
    'dr':(0.0,32.0), 'fyr':(0.0,493.0), 'Test_Type':(0,1), 'Bearing_Flag':(0,1),
}
# name, symbol HTML, unit, key, default, displayed database range
PARAMETERS = [
    ('孔径','<i>d</i><sub>p</sub>','mm','dp',60.0,'17.5–100'),
    ('孔数','<i>n</i><sub>p</sub>','','np',1,'1–6（整数）'),
    ('钢筋直径','<i>d</i><sub>r</sub>','mm','dr',20.0,'0 或 12–32'),
    ('PBL板厚','<i>t</i>','mm','t',20.0,'5–46'),
    ('PBL板高','<i>h</i><sub>p</sub>','mm','hp',150.0,'80–300'),
    ('试验类型','TT','','Test_Type',0,'0 或 1'),
    ('PBL板屈服强度','<i>f</i><sub>yp</sub>','MPa','fyp',345.0,'240.75–454'),
    ('混凝土弹性模量','<i>E</i><sub>c</sub>','GPa','Ec',30.0,'17.9–57.3'),
    ('端部是否承压','BF','','Bearing_Flag',0,'0 或 1'),
    ('混凝土立方体抗压强度','<i>f</i><sub>cu</sub>','MPa','fcu',50.0,'20.1–75.4'),
    ('钢筋屈服强度','<i>f</i><sub>yr</sub>','MPa','fyr',400.0,'0 或 335–493'),
]

def validate_values(values):
    errors=[]
    names={row[3]:row[0] for row in PARAMETERS}
    for key,(low,high) in RANGES.items():
        value=values.get(key)
        if value is None or not math.isfinite(float(value)) or not low<=value<=high:
            errors.append(f'{names[key]}超出数据库范围：{low:g}–{high:g}。')
        elif key in ('np','Test_Type','Bearing_Flag') and float(value)!=int(value):
            errors.append(f'{names[key]}必须为整数。')
    if 0<values.get('dr',0)<12:
        errors.append('钢筋直径须为0或12–32 mm。')
    if 0<values.get('fyr',0)<335:
        errors.append('钢筋屈服强度须为0或335–493 MPa。')
    if (values.get('dr')==0)!=(values.get('fyr')==0):
        errors.append('无贯穿钢筋时，钢筋直径和钢筋屈服强度均应为0；有钢筋时两项均应大于0。')
    return errors

@st.cache_resource
def load_models():
    models={}
    for name,filename,objective in (
        ('mean','PBL_model.json','reg:squarederror'),
        ('q05','PBL_q05_model.json','reg:quantileerror'),
    ):
        path=ROOT/filename
        if not path.is_file():
            raise FileNotFoundError(f'缺少模型文件：{filename}')
        model=xgb.XGBRegressor()
        model.load_model(path)
        booster=model.get_booster()
        config=json.loads(booster.save_config())['learner']['objective']
        if booster.feature_names!=FEATURES or config['name']!=objective:
            raise ValueError(f'{filename}的特征或目标函数与平台不一致。')
        if name=='q05':
            alpha=json.loads(config['quantile_loss_param']['quantile_alpha'])
            if len(alpha)!=1 or not math.isclose(float(alpha[0]),.05):
                raise ValueError('分位数模型必须使用τ=0.05。')
        models[name]=model
    return models

def clear_results():
    st.session_state.pop('pbl_results',None)

def main():
    st.set_page_config(page_title='PBL连接件抗剪承载力预测平台',layout='wide')
    st.markdown('''<style>
    .stApp{background:#f3f4f5;color:#1c2227;}
    .block-container{max-width:1440px;padding:1.6rem 1.5rem 2rem;}
    html,body,[data-testid="stAppViewContainer"],.stMarkdown,p,label,input,button,[data-baseweb="select"]{font-family:"Times New Roman","SimSun","Songti SC",serif;}
    .pbl-header{background:#dce5ec;border:1px solid #adb8c1;text-align:center;padding:15px 12px;margin-bottom:20px;}
    .pbl-header h1{font-size:28px;line-height:1.4;margin:0;padding:0;font-family:"SimSun","Songti SC",serif;}
    .pbl-subtitle{font-size:18px;margin:4px 0 0;}
    [data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:0!important;border-color:#727a81!important;}
    .pbl-section{font-size:20px;font-weight:bold;border-bottom:1px solid #b7bfc5;padding-bottom:8px;margin-bottom:10px;}
    .pbl-column{font-size:16px;font-weight:bold;text-align:center;padding:4px 0;}
    .pbl-label,.pbl-range{font-size:15px;line-height:1.4;min-height:40px;display:flex;align-items:center;gap:4px;}
    .pbl-range{justify-content:center;white-space:nowrap;}
    .pbl-label sub{font-style:normal;font-size:75%;align-self:center;position:relative;top:4px;margin-left:-4px;}
    [data-testid="stNumberInput"] input{font-size:16px;color:#1c2227;}
    [data-baseweb="input"],[data-baseweb="select"]>div{border-radius:0!important;background:white;}
    [data-testid="stButton"] button{border-radius:0;border:1px solid #667c8d;min-height:42px;font-size:16px;}
    [data-testid="stButton"] button[kind="primary"]{background:#395d78;color:white;}
    .pbl-note{font-size:14px;color:#505a63;line-height:1.7;}
    .pbl-image{display:block;width:100%;height:390px;object-fit:contain;background:white;}
    .pbl-result{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #dce0e3;padding:18px 4px;gap:15px;font-size:17px;}
    .pbl-value{font-size:26px;font-variant-numeric:tabular-nums;white-space:nowrap;}
    @media(max-width:800px){.pbl-image{height:300px;}.block-container{padding:1rem;}.pbl-header h1{font-size:23px;}}
    </style>''',unsafe_allow_html=True)
    st.markdown('''<header class="pbl-header"><h1>PBL连接件抗剪承载力预测平台</h1>
    <p class="pbl-subtitle">Shear Capacity Prediction of PBL Connectors</p></header>''',unsafe_allow_html=True)
    try:
        models=load_models()
    except Exception as exc:
        st.error(f'模型加载失败：{exc}')
        st.stop()
    left,right=st.columns([1.18,1],gap='medium')
    with left:
        with st.container(border=True):
            st.markdown('<div class="pbl-section">输入参数</div>',unsafe_allow_html=True)
            headings=st.columns([1.65,1,1.05])
            for col,text in zip(headings,('参数','输入值','数据库范围')):
                col.markdown(f'<div class="pbl-column">{text}</div>',unsafe_allow_html=True)
            values={}
            for name,symbol,unit,key,default,limits in PARAMETERS:
                label,field,hint=st.columns([1.65,1,1.05],vertical_alignment='center')
                units=f' ({unit})' if unit else ''
                label.markdown(f'<div class="pbl-label">{name} {symbol}{units}</div>',unsafe_allow_html=True)
                with field:
                    if key in ('Test_Type','Bearing_Flag'):
                        options={0:'0 · 推出试验',1:'1 · 插入试验'} if key=='Test_Type' else {0:'0 · 不承压',1:'1 · 承压'}
                        values[key]=st.selectbox(name,(0,1),index=default,format_func=options.get,key='pbl_'+key,label_visibility='collapsed',on_change=clear_results)
                    else:
                        lo,hi=RANGES[key]
                        values[key]=st.number_input(name,min_value=lo,max_value=hi,value=default,step=1 if key=='np' else .1,format='%d' if key=='np' else '%.2f',key='pbl_'+key,label_visibility='collapsed',on_change=clear_results)
                hint.markdown(f'<div class="pbl-range">{limits}</div>',unsafe_allow_html=True)
            st.markdown('''<div class="pbl-note">范围依据：当前数据库481条记录的统计值。<br>
            无贯穿钢筋时，<i>d</i><sub>r</sub> = 0，<i>f</i><sub>yr</sub> = 0。</div>''',unsafe_allow_html=True)
            st.divider()
            mode=st.radio('模型选择',('均值模式','5%分位数模型'),horizontal=True,key='pbl_mode')
            selected='mean' if mode=='均值模式' else 'q05'
            if st.button('计算抗剪承载力',type='primary',use_container_width=True):
                errors=validate_values(values)
                if errors:
                    for error in errors:
                        st.error(error)
                else:
                    frame=pd.DataFrame([[values[k] for k in FEATURES]],columns=FEATURES)
                    prediction=float(models[selected].predict(frame)[0])
                    if math.isfinite(prediction):
                        results=dict(st.session_state.get('pbl_results',{}))
                        results[selected]=prediction
                        st.session_state['pbl_results']=results
                    else:
                        st.error('模型未返回有效数值，请检查模型文件。')
    with right:
        with st.container(border=True):
            st.markdown('<div class="pbl-section">连接件构造示意</div>',unsafe_allow_html=True)
            image=ROOT/'3.png'
            if image.is_file():
                encoded=base64.b64encode(image.read_bytes()).decode('ascii')
                st.markdown(f'<img class="pbl-image" src="data:image/png;base64,{encoded}" alt="PBL连接件构造与几何参数示意图">',unsafe_allow_html=True)
            else:
                st.warning('缺少构造示意图3.png。')
        with st.container(border=True):
            st.markdown('<div class="pbl-section">预测结果</div>',unsafe_allow_html=True)
            results=st.session_state.get('pbl_results',{})
            for key,label in (('mean','均值预测承载力 (kN)'),('q05','5%分位数预测承载力 (kN)')):
                output=f'{results[key]:.2f}' if key in results else '—'
                color='#345e7b' if key==selected else '#28323a'
                st.markdown(f'<div class="pbl-result"><span>{label}</span><span class="pbl-value" style="color:{color}">{output}</span></div>',unsafe_allow_html=True)
            st.markdown('<p class="pbl-note">选择模型后点击计算。更改输入参数会清空已有结果。</p>',unsafe_allow_html=True)
        with st.expander('参数与模型说明'):
            st.write('TT：0为推出试验，1为插入试验；BF：0为端部不承压，1为端部承压。')
            st.write('参数范围为数据库各列的覆盖范围，不表示范围内所有参数组合均有试验记录。')
            st.write('均值模式使用仓库原有PBL_model.json。5%分位数模型使用独立训练的分位数回归模型（τ=0.05），不是均值乘固定系数，也不是95%置信下限。')
            st.write('分位数模型基于现有481条数据，以随机80/20、seed=42划分中的384条训练记录重新训练；120棵树、最大深度6、学习率0.08。两个模型独立训练，未强制调整其输出顺序。')

if __name__=='__main__':
    main()

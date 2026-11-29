"""
NatWest FinPulse — Dynamic Exposure Monitor
============================================
Run:  streamlit run src/app.py
"""
import html, os, warnings
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
load_dotenv(os.path.join(ROOT, ".env"))

try:
    import google.generativeai as genai
    _key = os.getenv("GEMINI_API_KEY","")
    if _key:
        genai.configure(api_key=_key)
        # gemini-1.5-flash has been retired; the model can be overridden from .env
        _MODEL = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
        GEMINI = True
    else:
        GEMINI = False
except Exception:
    GEMINI = False

st.set_page_config(page_title="NatWest FinPulse · Dynamic Exposure Monitor",
                   page_icon="🏦", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container{padding-top:1rem;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stMetricLabel"]{font-size:.75rem!important;}
[data-testid="stMetricValue"]{font-size:1.4rem!important;}
.pill{display:inline-block;padding:2px 11px;border-radius:999px;
      font-size:.7rem;font-weight:700;letter-spacing:.03em;}
.pill-red{background:#FCEBEB;color:#A32D2D;}
.pill-amber{background:#FAEEDA;color:#854F0B;}
.pill-green{background:#EAF3DE;color:#3B6D11;}
.ews-critical{background:#FCEBEB;border-left:4px solid #E24B4A;
              border-radius:0 8px 8px 0;padding:10px 14px;margin:4px 0;}
.ews-high{background:#FAEEDA;border-left:4px solid #EF9F27;
          border-radius:0 8px 8px 0;padding:10px 14px;margin:4px 0;}
.ews-label{font-size:.68rem;font-weight:700;letter-spacing:.06em;
           text-transform:uppercase;margin-bottom:3px;}
.ews-crit-label{color:#A32D2D;}.ews-high-label{color:#854F0B;}
.ews-text{font-size:.82rem;line-height:1.5;}
.ai-box{background:#E6F1FB;border:1px solid #B5D4F4;border-radius:10px;
        padding:14px 16px;margin-top:8px;}
.ai-label{font-size:.68rem;font-weight:700;color:#185FA5;
          letter-spacing:.05em;text-transform:uppercase;margin-bottom:5px;}
.ai-text{font-size:.84rem;color:#042C53;line-height:1.6;}
.sec-head{font-size:.7rem;font-weight:700;letter-spacing:.08em;
          text-transform:uppercase;color:#888;margin:0 0 6px 0;}
</style>
""", unsafe_allow_html=True)

DATA = os.path.join(ROOT, "data")
FILES = ["population.csv","population_meta.csv","segment_summary.csv","forecasts.csv",
         "segment_forecasts.csv","anomalies.csv","forecast_meta.csv"]

def _read(f,**kw):
    p=os.path.join(DATA,f)
    if not os.path.exists(p): return pd.DataFrame()
    df=pd.read_csv(p,**kw)
    # Scaffold files written by the generator only have headers; parse_dates
    # leaves an empty "date" column as object dtype, so coerce it explicitly.
    if "date" in df.columns: df["date"]=pd.to_datetime(df["date"])
    return df

# Cached, but keyed on each file's modification time so a fresh run of the
# generator or forecaster is picked up without restarting Streamlit.
@st.cache_data(show_spinner="Loading FinPulse data...")
def _load(_mtimes):
    r=_read
    return (r("population.csv",parse_dates=["date"]),
            r("population_meta.csv"),
            r("segment_summary.csv",parse_dates=["date"]),
            r("forecasts.csv",parse_dates=["date"]),
            r("segment_forecasts.csv",parse_dates=["date"]),
            r("anomalies.csv",parse_dates=["date"]),
            r("forecast_meta.csv"))

def load():
    mtimes=tuple(os.path.getmtime(os.path.join(DATA,f)) if os.path.exists(os.path.join(DATA,f)) else 0
                 for f in FILES)
    return _load(mtimes)

pop,meta,seg_hist,fore,seg_fore,anoms,fmeta = load()
HIST_DAYS = max(int(pop["date"].nunique()),1) if not pop.empty else 365

SEGMENTS=["stable_salaried","stretched_salaried","gig_worker","freelancer",
          "young_professional","near_retiree","sme_seasonal","sme_distressed"]
SEG_LABEL={"stable_salaried":"Stable Salaried","stretched_salaried":"Stretched Salaried",
           "gig_worker":"Gig Worker","freelancer":"Freelancer",
           "young_professional":"Young Professional","near_retiree":"Near Retiree",
           "sme_seasonal":"SME Seasonal","sme_distressed":"SME Distressed"}
SEG_OPP={"stable_salaried":"Savings & investment products",
          "stretched_salaried":"Micro-buffer / overdraft intervention",
          "gig_worker":"Flexible credit, income smoothing",
          "freelancer":"Invoice financing, cash flow loan",
          "young_professional":"Wealth onboarding, ISA products",
          "near_retiree":"Wealth management, pension advice",
          "sme_seasonal":"Working capital loan (trough months)",
          "sme_distressed":"Early intervention, loan restructuring"}
EWS_ACTIONS={"stretched_salaried":"Offer £200 interest-free micro-buffer before payday gap",
             "gig_worker":"Trigger income-smoothing product outreach",
             "freelancer":"Flag for invoice financing conversation",
             "sme_distressed":"Escalate to relationship manager — Priority 1",
             "young_professional":"Send ISA / savings prompt — churn prevention",
             "near_retiree":"Monitor only — low risk",
             "stable_salaried":"Monitor only — low risk",
             "sme_seasonal":"Pre-approve working capital facility for trough period"}

PC="#378ADD"; NC="#B4B2A9"; BAND="rgba(55,138,221,0.10)"
RED="#E24B4A"; AMB="#EF9F27"; GRN="#639922"

def pill(band):
    c={"RED":"pill-red","AMBER":"pill-amber","GREEN":"pill-green"}.get(band,"pill-green")
    return f'<span class="pill {c}">{band}</span>'

def gemini_call(prompt,fallback):
    if not GEMINI: return fallback
    try: return _MODEL.generate_content(prompt).text.strip()
    except Exception: return fallback

def seg_ai(seg,pct_r,mfhs,od,stress,n):
    return f"""You are a senior NatWest risk analyst. Write exactly 2 sentences for the Head of Retail Risk.
Be specific with numbers. No bullet points. No jargon.
Segment: {SEG_LABEL.get(seg,seg)} ({n} customers)
Liquidity exposure: {pct_r:.0f}%  Stress exposure (10% shock): {stress:.0f}%
Median DES: {mfhs:.1f}/100  Avg overdraft days: {od:.1f}
Recommended product: {SEG_OPP.get(seg,'')}
Sentence 1: describe the risk with numbers.
Sentence 2: recommend a specific NatWest action."""

def cust_ai(seg,fhs,runway,vel,od,bal14):
    return f"""You are a friendly NatWest advisor. Write 2 plain-English sentences for a customer.
Segment: {SEG_LABEL.get(seg,seg)}  DES: {fhs:.0f}/100  Runway: {runway:.0f}d
Spend velocity: {vel:.2f}x  Overdraft days: {od}  Balance in 14d: £{bal14:,.0f}
Sentence 1: what their money situation looks like.
Sentence 2: one practical action this week."""

# ── CHART: HEATMAP ──────────────────────────────────────────────────────────
def chart_heatmap(sf, segs, max_week=None):
    if sf.empty: return go.Figure()
    df = sf[sf.segment.isin(segs)].copy()
    val_col = "liquidity_exposure_pct" if "liquidity_exposure_pct" in df.columns else "pct_fhs_danger"
    df["week"] = df["forecast_week"].astype(int)
    if max_week: df = df[df["week"] <= max_week]
    wk = df.groupby(["segment","week"]).agg(danger=(val_col,"mean"),fhs=("median_fhs","mean")).reset_index()
    weeks = sorted(wk["week"].unique())
    sl = [s for s in SEGMENTS[::-1] if s in segs]
    Z,T=[],[]
    for s in sl:
        rz,rt=[],[]
        for w in weeks:
            row=wk[(wk.segment==s)&(wk.week==w)]
            v=row["danger"].values[0] if len(row) else 0
            f=row["fhs"].values[0] if len(row) else 50
            rz.append(round(v,1))
            rt.append(f"{SEG_LABEL.get(s,s)}<br>Week {w}<br>Liquidity exposure: {v:.0f}%<br>Median DES: {f:.1f}")
        Z.append(rz); T.append(rt)
        
    # DARK MODE COLORSCALE: 0% is nearly invisible, fading to Amber, then Red.
    dark_colorscale = [
        [0.0, "rgba(255, 255, 255, 0.03)"], # Almost transparent dark for 0%
        [0.3, "rgba(239, 159, 39, 0.6)"],   # Glowing Amber for medium risk
        [1.0, "rgba(226, 75, 74, 1.0)"]     # Solid Red for high risk
    ]
    
    fig=go.Figure(go.Heatmap(z=Z,x=[f"Wk {w}" for w in weeks],
        y=[SEG_LABEL.get(s,s) for s in sl],text=T,hoverinfo="text",
        texttemplate="%{z:.0f}%",textfont=dict(size=11,color="#EEEEEE"),
        colorscale=dark_colorscale,
        zmin=0,zmax=10,showscale=True,xgap=3,ygap=3,
        colorbar=dict(title="% exposure",tickfont=dict(size=10),thickness=12,len=0.8)))
    fig.update_layout(height=290,margin=dict(l=0,r=0,t=8,b=0),
        xaxis=dict(side="top",tickfont=dict(size=11)),yaxis=dict(tickfont=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    return fig

# ── CHART: SEGMENT FORECAST ──────────────────────────────────────────────────
def chart_seg(seg,sf,sh):
    fig=go.Figure()
    if not sh.empty:
        h=sh[sh.segment==seg].sort_values("date")
        fig.add_trace(go.Scatter(x=h.date,y=h.median_balance.round(0),name="Historical median",
            line=dict(color=PC,width=2),hovertemplate="£%{y:,.0f}<extra>Historical</extra>"))
    if not sf.empty:
        f=sf[sf.segment==seg].sort_values("date")
        fig.add_trace(go.Scatter(x=pd.concat([f.date,f.date[::-1]]),
            y=pd.concat([f.p75_balance,f.p25_balance[::-1]]),
            fill="toself",fillcolor=BAND,line=dict(color="rgba(0,0,0,0)"),
            name="Risk tolerance threshold (p25–p75)",hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f.date,y=f.median_balance.round(0),
            name="Liquidity risk forecast",line=dict(color=PC,width=2,dash="dash"),
            hovertemplate="£%{y:,.0f}<extra>Forecast</extra>"))
        fig.add_trace(go.Scatter(x=f.date,y=f.median_naive.round(0),
            name="Market volatility baseline (7d rolling)",
            line=dict(color=NC,width=1.5,dash="dot"),
            hovertemplate="£%{y:,.0f}<extra>Baseline</extra>"))
        if "stress_exposure_pct" in f.columns:
            fig.add_trace(go.Scatter(x=f.date,y=(f.median_balance*0.90).round(0),
                name="10% market stress scenario",
                line=dict(color=RED,width=1.2,dash="longdash"),
                hovertemplate="£%{y:,.0f}<extra>Stressed</extra>"))
        _vx = str(f.date.min().date())
        fig.add_vline(x=_vx, line_dash="dot", line_color="gray", line_width=1)
        fig.add_annotation(x=_vx, y=1.02, yref="paper", text="forecast start →", 
                           showarrow=False, xanchor="left", font=dict(size=10, color="gray"))
            
        if "market_divergence" in f.columns:
            div=f.market_divergence.mean()
            if abs(div)>100 and len(f)>14:
                fig.add_annotation(x=f.date.iloc[14].isoformat(),y=f.median_balance.iloc[14],
                    text=f"{'⬆' if div>0 else '⬇'} Model vs baseline divergence: £{abs(div):,.0f}",
                    showarrow=True,arrowhead=2,font=dict(size=10,color="#185FA5"),
                    bgcolor="#E6F1FB",bordercolor="#B5D4F4")
    fig.update_layout(height=270,margin=dict(l=0,r=0,t=8,b=0),
        legend=dict(orientation="h",yanchor="bottom",y=1.01,font=dict(size=10)),
        hovermode="x unified",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False,tickfont=dict(size=10)),
        yaxis=dict(gridcolor="rgba(0,0,0,0.05)",tickformat="£,.0f",tickfont=dict(size=10)))
    return fig

# ── CHART: CUSTOMER FORECAST ─────────────────────────────────────────────────
def chart_customer(cid,scenario=0.0):
    fig=go.Figure()
    h=pop[pop.customer_id==cid].sort_values("date")
    if h.empty: return fig
    fig.add_trace(go.Scatter(x=h.date,y=h.balance.round(0),name="Actual balance",
        line=dict(color=PC,width=2),hovertemplate="£%{y:,.0f}<extra>Actual</extra>"))
    f=fore[fore.customer_id==cid].sort_values("date")
    if not f.empty:
        adj=scenario
        fig.add_trace(go.Scatter(x=pd.concat([f.date,f.date[::-1]]),
            y=pd.concat([(f.balance_upper-adj).round(0),(f.balance_lower-adj).round(0)[::-1]]),
            fill="toself",fillcolor=BAND,line=dict(color="rgba(0,0,0,0)"),
            name="Risk tolerance threshold (80% CI)",hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=f.date,y=(f.balance_pred-adj).round(0),
            name="Liquidity risk forecast",line=dict(color=PC,width=2,dash="dash"),
            hovertemplate="£%{y:,.0f}<extra>Forecast</extra>"))
        fig.add_trace(go.Scatter(x=f.date,y=(f.naive_balance-adj).round(0),
            name="Market volatility baseline",line=dict(color=NC,width=1.5,dash="dot"),
            hovertemplate="£%{y:,.0f}<extra>Baseline</extra>"))
        if "balance_stressed" in f.columns:
            fig.add_trace(go.Scatter(x=f.date,y=(f.balance_stressed-adj).round(0),
                name="10% income stress scenario",line=dict(color=RED,width=1.2,dash="longdash"),
                hovertemplate="£%{y:,.0f}<extra>Stressed</extra>"))
        fig.add_hline(y=0,line_dash="dash",line_color="rgba(226,75,74,0.45)",line_width=1.5,
            annotation_text="Capital adequacy threshold (£0)",
            annotation_font_size=9,annotation_font_color=RED)
        below=f[(f.balance_lower-adj)<0]
        if not below.empty:
            fig.add_trace(go.Scatter(
                x=pd.concat([below.date,below.date[::-1]]),
                y=pd.concat([pd.Series(np.zeros(len(below))),(below.balance_lower-adj).clip(upper=0).round(0)[::-1]]),
                fill="toself",fillcolor="rgba(226,75,74,0.08)",
                line=dict(color="rgba(0,0,0,0)"),name="Overdraft risk zone",hoverinfo="skip"))
                
        _vx2 = str(f.date.min().date())
        fig.add_vline(x=_vx2, line_dash="dot", line_color="gray", line_width=1)
        fig.add_annotation(x=_vx2, y=1.02, yref="paper", text="forecast →", 
                           showarrow=False, xanchor="left", font=dict(size=10, color="gray"))
            
    if not anoms.empty:
        a=anoms[anoms.customer_id==cid]
        sev_col="anomaly_severity" if "anomaly_severity" in a.columns else None
        crit=a[a[sev_col]=="CRITICAL_EWS"] if sev_col else pd.DataFrame()
        high=a[a[sev_col]=="HIGH_VARIANCE"] if sev_col else a
        if not crit.empty:
            fig.add_trace(go.Scatter(x=crit.date,y=crit.actual_balance.round(0),
                mode="markers",name="EWS — CRITICAL",
                marker=dict(color=RED,size=9,symbol="circle",line=dict(width=2,color=RED)),
                hovertemplate="CRITICAL EWS: £%{y:,.0f}<extra></extra>"))
        if not high.empty:
            fig.add_trace(go.Scatter(x=high.date,y=high.actual_balance.round(0),
                mode="markers",name="EWS — HIGH VARIANCE",
                marker=dict(color=AMB,size=9,symbol="circle-open",line=dict(width=2,color=AMB)),
                hovertemplate="HIGH VARIANCE: £%{y:,.0f}<extra></extra>"))
    fig.update_layout(height=300,margin=dict(l=0,r=0,t=8,b=0),
        legend=dict(orientation="h",yanchor="bottom",y=1.01,font=dict(size=10)),
        hovermode="x unified",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False,tickfont=dict(size=10)),
        yaxis=dict(gridcolor="rgba(0,0,0,0.05)",tickformat="£,.0f",tickfont=dict(size=10)))
    return fig

def chart_des(cid):
    h=pop[pop.customer_id==cid].sort_values("date")
    if h.empty: return go.Figure()
    fig=go.Figure(go.Scatter(x=h.date,y=h.fhs.round(1),fill="tozeroy",
        line=dict(color=PC,width=1.5),fillcolor=BAND,
        hovertemplate="DES: %{y:.1f}<extra></extra>",name="DES"))
    fig.add_hline(y=60,line_dash="dot",line_color=GRN,line_width=1,
        annotation_text="GREEN",annotation_font_size=9)
    fig.add_hline(y=35,line_dash="dot",line_color=RED,line_width=1,
        annotation_text="RED",annotation_font_size=9)
    fig.update_layout(height=155,margin=dict(l=0,r=0,t=4,b=0),showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False,tickfont=dict(size=9)),
        yaxis=dict(range=[0,100],tickfont=dict(size=9),gridcolor="rgba(0,0,0,0.05)"))
    return fig

def build_ews_console(anoms_df,seg_filter):
    if anoms_df.empty: return pd.DataFrame()
    df=anoms_df[anoms_df.segment.isin(seg_filter)].copy() if seg_filter else anoms_df.copy()
    if df.empty: return pd.DataFrame()
    sev_col="anomaly_severity" if "anomaly_severity" in df.columns else None
    df["Priority"]=df[sev_col].map({"CRITICAL_EWS":"P1 — CRITICAL","HIGH_VARIANCE":"P2 — HIGH"}) \
                   if sev_col else "P2 — HIGH"
    df["Breach £"]=(df["yhat_lower"]-df["actual_balance"]).round(0).clip(lower=0)
    df["Recommended action"]=df["segment"].map(EWS_ACTIONS).fillna("Monitor")
    df["Segment"]=df["segment"].map(SEG_LABEL)
    df["Date"]=pd.to_datetime(df["date"]).dt.strftime("%d %b %Y")
    out=(df[df["Priority"]=="P1 — CRITICAL"]
           .sort_values("Breach £",ascending=False).head(10)
           [["Priority","customer_id","Segment","Date","Breach £","Recommended action"]]
           .rename(columns={"customer_id":"Customer"}))
    return out

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🏦 NatWest FinPulse")
    st.caption("Dynamic Exposure Monitor · 1,000 customers · 8 segments")
    st.divider()
    view=st.radio("Dashboard view",["Population risk intelligence","Customer exposure detail"])
    st.divider()
    if "Population" in view:
        st.markdown("**Filters**")
        seg_filter=st.multiselect("Segments",options=SEGMENTS,default=SEGMENTS,
                                   format_func=lambda s:SEG_LABEL.get(s,s))
        n_weeks=int(seg_fore["forecast_week"].max()) if not seg_fore.empty else 5
        heat_weeks=st.slider("Forecast weeks",1,max(n_weeks,2),min(4,n_weeks))
    else:
        seg_choice=st.selectbox("Segment",SEGMENTS,format_func=lambda s:SEG_LABEL.get(s,s))
        cids=meta[meta.segment==seg_choice]["customer_id"].tolist() if not meta.empty else []
        cid_choice=st.selectbox("Customer ID",cids) if cids else None
        st.divider()
        st.markdown("**Scenario — liquidity stress test**")
        scenario=st.number_input("Immediate spend (£)",min_value=0,max_value=20000,value=0,step=100)
        if scenario>0:
            st.caption(f"Forecast shifted down £{scenario:,} — capital outflow simulation.")
    st.divider()
    if GEMINI: st.success("Gemini AI insights active")
    else: st.warning("Add GEMINI_API_KEY to .env for AI insights.")
    st.caption("NatWest Hackathon · Apache 2.0 · DCO signed")

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 1 — POPULATION RISK INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════
if "Population" in view:
    st.markdown("## Dynamic Exposure Monitor")
    st.caption("30-day liquidity risk forecast · 80% risk tolerance threshold · "
               "Trend-based time-series forecast + 7-day naive baseline comparison")

    if not fmeta.empty:
        at_risk=int((fmeta["overdraft_days"]>0).sum())
        p1_count=int((anoms["anomaly_severity"]=="CRITICAL_EWS").sum()) \
                 if not anoms.empty and "anomaly_severity" in anoms.columns else len(anoms)
        worst_seg=fmeta.groupby("segment")["overdraft_days"].mean().idxmax() \
                  if "segment" in fmeta.columns else "—"
        opp_count=int((meta["risk_tier"]=="Low").sum()) if "risk_tier" in meta.columns else 0
    else:
        at_risk=p1_count=opp_count=0; worst_seg="—"

    k1,k2,k3,k4=st.columns(4)
    k1.metric("Customers at liquidity risk",f"{at_risk:,}","overdraft predicted ≥1 day")
    k2.metric("Priority 1 EWS signals",f"{p1_count:,}","CRITICAL threshold breaches")
    k3.metric("Highest exposure segment",SEG_LABEL.get(worst_seg,worst_seg),"most overdraft days")
    k4.metric("Upsell opportunities",f"{opp_count:,}","customers in GREEN tier")
    st.divider()

    col_heat,col_ews=st.columns([1.5,1],gap="large")
    with col_heat:
        st.markdown(f'<p class="sec-head">Segment liquidity exposure heatmap — {heat_weeks}-week forecast</p>',unsafe_allow_html=True)
        st.caption("Cell = % of customers breaching risk tolerance threshold that week.")
        sf_filt=seg_fore[seg_fore.segment.isin(seg_filter)] if seg_filter else seg_fore
        st.plotly_chart(chart_heatmap(sf_filt,seg_filter or SEGMENTS,heat_weeks),width="stretch")

    with col_ews:
        st.markdown('<p class="sec-head">Early Warning Signal (EWS) console — Priority 1</p>',unsafe_allow_html=True)
        st.caption("CRITICAL = balance breached risk tolerance threshold. Immediate action required.")
        ews_df=build_ews_console(anoms,seg_filter or SEGMENTS)
        if not ews_df.empty:
            st.dataframe(ews_df,hide_index=True,width="stretch",height=245)
        else:
            st.info("No CRITICAL EWS signals in current segment filter.")
        st.markdown('<p class="sec-head" style="margin-top:10px">Revenue opportunity signals</p>',unsafe_allow_html=True)
        opp_rows=[]
        for s in (seg_filter or SEGMENTS):
            sm=meta[meta.segment==s]
            if sm.empty: continue
            gp=round((sm["green_days"]/HIST_DAYS*100).mean(),0) if "green_days" in sm.columns else 0
            opp_rows.append({"Segment":SEG_LABEL.get(s,s),"Green %":f"{gp:.0f}%","Opportunity":SEG_OPP.get(s,"")})
        st.dataframe(pd.DataFrame(opp_rows),hide_index=True,width="stretch",height=150)

    st.divider()
    st.markdown("#### Segment liquidity risk deep-dive")
    seg_sel=st.selectbox("Select segment",options=seg_filter or SEGMENTS,
                          format_func=lambda s:SEG_LABEL.get(s,s),key="deep")
    col_ch,col_st=st.columns([1.6,1],gap="large")
    with col_ch:
        st.plotly_chart(chart_seg(seg_sel,seg_fore,seg_hist),width="stretch")
        st.caption("Solid = historical · Dashed = liquidity risk forecast · "
                   "Dotted = market volatility baseline · Red long-dash = 10% stress scenario · "
                   "Band = risk tolerance threshold")
    with col_st:
        if not fmeta.empty and "segment" in fmeta.columns:
            sm=fmeta[fmeta.segment==seg_sel]
            sf2=seg_fore[seg_fore.segment==seg_sel]
            if not sm.empty:
                st.metric("DES at day 14",f"{sm['forecast_fhs_day14'].mean():.1f}",
                          delta=f"{sm['fhs_trend'].mean():+.1f} vs today")
                st.metric("DES at day 30",f"{sm['forecast_fhs_day30'].mean():.1f}")
                st.metric("Avg overdraft days (30d)",f"{sm['overdraft_days'].mean():.1f}")
            if not sf2.empty and "stress_exposure_pct" in sf2.columns:
                st.metric("Stress-test exposure (10% shock)",
                          f"{sf2['stress_exposure_pct'].mean():.1f}%",delta_color="inverse")
            if not sf2.empty and "market_divergence" in sf2.columns:
                div=sf2["market_divergence"].mean()
                if abs(div)>50:
                    st.markdown(f"""<div class="ews-high">
                      <div class="ews-label ews-high-label">Market divergence signal</div>
                      <div class="ews-text">Forecast diverges from the naive baseline by
                      £{abs(div):,.0f} — possible structural shift (interest rate
                      impact or regional economic stress).</div></div>""",unsafe_allow_html=True)
        st.markdown('<p class="sec-head" style="margin-top:10px">AI intervention recommendation</p>',unsafe_allow_html=True)
        if st.button("Generate ↗",key="seg_ai"):
            sf3=seg_fore[seg_fore.segment==seg_sel]
            sm3=fmeta[fmeta.segment==seg_sel] if not fmeta.empty else pd.DataFrame()
            pct_r=sf3["liquidity_exposure_pct"].mean() if not sf3.empty and "liquidity_exposure_pct" in sf3.columns else 0
            stress=sf3["stress_exposure_pct"].mean() if not sf3.empty and "stress_exposure_pct" in sf3.columns else 0
            mfhs=sf3["median_fhs"].mean() if not sf3.empty else 50
            od=sm3["overdraft_days"].mean() if not sm3.empty else 0
            nc=len(meta[meta.segment==seg_sel])
            fb=(f"{SEG_LABEL.get(seg_sel,seg_sel)}: {pct_r:.0f}% of {nc} customers in liquidity "
                f"exposure zone. Recommend: {SEG_OPP.get(seg_sel,'targeted intervention')}.")
            st.session_state[f"sai_{seg_sel}"]=gemini_call(seg_ai(seg_sel,pct_r,mfhs,od,stress,nc),fb)
        if st.session_state.get(f"sai_{seg_sel}"):
            st.markdown(f"""<div class="ai-box"><div class="ai-label">Gemini · risk intervention</div>
              <div class="ai-text">{html.escape(st.session_state[f"sai_{seg_sel}"])}</div></div>""",unsafe_allow_html=True)

    st.divider()
    st.markdown("#### Early Warning Signal flags — population view")
    st.caption("Active OVERDRAFT RISK and SEASONAL SPIKE flags from the forecast engine.")
    col_od,col_sp=st.columns(2,gap="large")
    with col_od:
        st.markdown('<p class="sec-head">Overdraft risk flags</p>',unsafe_allow_html=True)
        if not fore.empty and "ews_overdraft_flag" in fore.columns:
            f_od = fore[fore.segment.isin(seg_filter)] if seg_filter else fore
            od_flags=(f_od[f_od["ews_overdraft_flag"]=="🚨 CRITICAL"]
                        .groupby(["customer_id","segment"]).size()
                        .reset_index(name="critical_days")
                        .sort_values("critical_days",ascending=False).head(8))
            if not od_flags.empty:
                od_flags["Segment"]=od_flags["segment"].map(SEG_LABEL)
                od_flags["Action"]=od_flags["segment"].map(EWS_ACTIONS)
                st.dataframe(od_flags[["customer_id","Segment","critical_days","Action"]]
                             .rename(columns={"customer_id":"Customer","critical_days":"Critical days"}),
                             hide_index=True,width="stretch",height=230)
            else:
                st.info("No overdraft risk flags in current segment filter.")
        else:
            st.info("Run python src/forecaster.py to populate EWS flags.")
    with col_sp:
        st.markdown('<p class="sec-head">Seasonal spike detected</p>',unsafe_allow_html=True)
        if not fore.empty and "ews_seasonal_spike" in fore.columns:
            f_filtered = fore[fore.segment.isin(seg_filter)] if seg_filter else fore
            sp_flags=(f_filtered[f_filtered["ews_seasonal_spike"]=="⚠️ SPIKE DETECTED"]
                        .groupby(["customer_id","segment"]).size()
                        .reset_index(name="spike_days")
                        .sort_values("spike_days",ascending=False).head(8))
            
            if not sp_flags.empty:
                sp_flags["Segment"]=sp_flags["segment"].map(SEG_LABEL)
                sp_flags["Note"]="Balance >120% of historical median"
                st.dataframe(sp_flags[["customer_id","Segment","spike_days","Note"]]
                             .rename(columns={"customer_id":"Customer","spike_days":"Spike days"}),
                             hide_index=True,width="stretch",height=230)
            else:
                st.info("No spikes detected in current segment filter.")
        else:
            st.info("Run python src/forecaster.py to populate seasonal spike flags.")

# ══════════════════════════════════════════════════════════════════════════════
# VIEW 2 — CUSTOMER EXPOSURE DETAIL
# ══════════════════════════════════════════════════════════════════════════════
else:
    cid=cid_choice
    if cid is None:
        st.info("No customers found for this segment. Run python src/customer_generator.py "
                "and python src/forecaster.py to build the dataset.")
        st.stop()
    cmeta=meta[meta.customer_id==cid].iloc[0] if not meta.empty and cid in meta.customer_id.values else {}
    cfm=fmeta[fmeta.customer_id==cid].iloc[0] if not fmeta.empty and cid in fmeta.customer_id.values else {}
    st.markdown(f"## Customer exposure detail — {cid}")
    st.caption(f"Segment: {SEG_LABEL.get(seg_choice,seg_choice)} · "
               f"Risk tier: {cmeta.get('risk_tier','—')} · "
               f"Product opportunity: {SEG_OPP.get(seg_choice,'—')}")

    ch=pop[pop.customer_id==cid].sort_values("date")
    last_bal=float(ch["balance"].iloc[-1]) if not ch.empty else 0
    last_fhs=float(ch["fhs"].iloc[-1]) if not ch.empty else 0
    last_run=float(ch["liquidity_runway"].iloc[-1]) if not ch.empty else 0
    last_vel=float(ch["spend_velocity_ratio"].iloc[-1]) if not ch.empty else 1
    od_days=int(cfm.get("overdraft_days",0)) if cfm is not None and len(cfm) else 0
    fhs_trend=float(cfm.get("fhs_trend",0)) if cfm is not None and len(cfm) else 0
    band="RED" if last_fhs<35 else ("AMBER" if last_fhs<60 else "GREEN")

    k1,k2,k3,k4=st.columns(4)
    k1.metric("Current balance",f"£{last_bal:,.0f}")
    k2.metric("Dynamic Exposure Score (DES)",f"{last_fhs:.1f} / 100",
              delta=f"{fhs_trend:+.1f} 30d trend")
    k3.metric("Liquidity runway",f"{last_run:.0f} days")
    k4.metric("Spend velocity",f"{last_vel:.2f}×",
              delta="above norm — watch" if last_vel>1.3 else "within norm",
              delta_color="inverse" if last_vel>1.3 else "normal")

    # Active EWS banners
    cust_fore=fore[fore.customer_id==cid].sort_values("date") if not fore.empty else pd.DataFrame()
    has_od=not cust_fore.empty and "ews_overdraft_flag" in cust_fore.columns and \
           (cust_fore["ews_overdraft_flag"]=="🚨 CRITICAL").any()
    has_sp=not cust_fore.empty and "ews_seasonal_spike" in cust_fore.columns and \
           (cust_fore["ews_seasonal_spike"]=="⚠️ SPIKE DETECTED").any()

    if has_od or has_sp:
        st.divider()
        st.markdown('<p class="sec-head">Active Early Warning Signals</p>',unsafe_allow_html=True)
        fc1,fc2=st.columns(2)
        with fc1:
            if has_od:
                od_c=(cust_fore["ews_overdraft_flag"]=="🚨 CRITICAL").sum()
                action=EWS_ACTIONS.get(seg_choice,"Contact customer")
                st.markdown(f"""<div class="ews-critical">
                  <div class="ews-label ews-crit-label">Priority 1 — Overdraft Risk / Capital Adequacy Breach</div>
                  <div class="ews-text">Capital adequacy threshold breached on
                  <strong>{od_c} of the next 30 forecast days</strong>.
                  Lower bound of risk tolerance threshold crosses £0.<br>
                  <strong>Recommended action:</strong> {action}</div>
                </div>""",unsafe_allow_html=True)
        with fc2:
            if has_sp:
                sp_c=(cust_fore["ews_seasonal_spike"]=="⚠️ SPIKE DETECTED").sum()
                st.markdown(f"""<div class="ews-high">
                  <div class="ews-label ews-high-label">Seasonal Spike Expected</div>
                  <div class="ews-text">Forecast balance exceeds
                  <strong>120% of historical median on {sp_c} days</strong>.
                  Likely seasonal income surge — monitor for lifestyle inflation
                  or investment product opportunity.</div>
                </div>""",unsafe_allow_html=True)

    st.divider()
    col_main,col_side=st.columns([1.6,1],gap="large")
    with col_main:
        st.markdown("#### 30-day liquidity risk forecast")
        if scenario>0:
            st.info(f"Stress scenario active: forecast shifted -£{scenario:,} (immediate capital outflow)")
        st.plotly_chart(chart_customer(cid,scenario),width="stretch")
        st.caption("Solid = actual balance · Dashed = liquidity risk forecast · "
                   "Dotted = market volatility baseline · Red long-dash = 10% stress scenario · "
                   "Red filled dots = CRITICAL EWS · Amber open circles = HIGH VARIANCE EWS · "
                   "Red shaded zone = predicted capital adequacy breach")
        st.markdown("#### Dynamic Exposure Score (DES) history")
        st.plotly_chart(chart_des(cid),width="stretch")
        st.caption("DES = 40% balance buffer + 25% liquidity runway + "
                   "20% spend velocity + 15% income gap · Green ≥60 · Amber 35–60 · Red <35")

    with col_side:
        st.markdown(f"**Exposure band:** {pill(band)}",unsafe_allow_html=True)
        st.divider()
        if cfm is not None and len(cfm):
            st.markdown('<p class="sec-head">30-day forecast summary</p>',unsafe_allow_html=True)
            st.markdown(f"DES in 14 days: **{cfm.get('forecast_fhs_day14','—'):.1f}**")
            st.markdown(f"DES in 30 days: **{cfm.get('forecast_fhs_day30','—'):.1f}**")
            st.markdown(f"Min forecast balance: **£{cfm.get('min_forecast_balance',0):,.0f}**")
            st.markdown(f"Overdraft days predicted: **{od_days}**")
            st.markdown(f"Historical EWS events: **{int(cfm.get('n_anomalies',0))}**")
        if not cust_fore.empty and "balance_stressed" in cust_fore.columns:
            min_s=(cust_fore["balance_stressed"]-scenario).min()
            col=RED if min_s<0 else GRN
            lbl="BREACH under stress" if min_s<0 else "Within stress tolerance"
            st.markdown(f"Min stressed balance: <strong style='color:{col}'>£{min_s:,.0f}</strong> — {lbl}",
                        unsafe_allow_html=True)
        st.divider()
        if not anoms.empty:
            ca=anoms[anoms.customer_id==cid].sort_values("date",ascending=False).head(5)
            if not ca.empty:
                st.markdown('<p class="sec-head">Recent EWS events</p>',unsafe_allow_html=True)
                ca2=ca.copy()
                ca2["Date"]=ca2["date"].dt.strftime("%d %b")
                ca2["Actual £"]=ca2["actual_balance"].round(0)
                ca2["Exp £"]=ca2["yhat"].round(0)
                disp=["Date","Actual £","Exp £"]
                if "anomaly_severity" in ca2.columns:
                    ca2["Severity"]=ca2["anomaly_severity"]; disp.append("Severity")
                st.dataframe(ca2[disp],hide_index=True,width="stretch",height=170)
        st.divider()
        st.markdown('<p class="sec-head">AI personal insight</p>',unsafe_allow_html=True)
        if st.button("Generate ↗",key="cust_ai"):
            bal14=float(cust_fore["balance_pred"].iloc[13]) if not cust_fore.empty and len(cust_fore)>=14 else 0
            fb=(f"Your DES is {last_fhs:.0f}/100 with {last_run:.0f} days of liquidity runway. "
                f"{'Consider reducing spend this week.' if last_fhs<50 else 'Keep up the good habits.'}")
            st.session_state[f"cai_{cid}"]=gemini_call(
                cust_ai(seg_choice,last_fhs,last_run,last_vel,od_days,bal14),fb)
        if st.session_state.get(f"cai_{cid}"):
            st.markdown(f"""<div class="ai-box"><div class="ai-label">Gemini · personal insight</div>
              <div class="ai-text">{html.escape(st.session_state[f"cai_{cid}"])}</div></div>""",unsafe_allow_html=True)
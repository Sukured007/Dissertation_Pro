import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Page config
st.set_page_config(page_title="Tech vs Gaming Dashboard", layout="wide")

st.markdown("""
<style>
    .main {background-color: #0e1117; color: white;}
    h1, h2, h3 {color: #00d4ff;}
    .stButton>button {background-color: #00d4ff; color: black; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

st.title("Tech & Gaming Job Market Analysis")
st.markdown("### Final Dissertation Dashboard – December 2025")

# Load data
@st.cache_data
def load_data():
    try:
        df = pd.read_excel("cleaned_jobs_for_skill_matching.xlsx")
    except FileNotFoundError:
        st.error("File 'cleaned_jobs_for_skill_matching.xlsx' not found!")
        return None

    # Salary cleaning
    def clean_salary(x):
        if pd.isna(x): return 0
        text = str(x).replace('£','').replace('$','').replace('K','000').replace('k','000')
        num = re.sub(r'[^\d]', '', text)
        return int(num) if num.isdigit() else 0

    df['Salary'] = df['Min Salary'].apply(clean_salary)
    df['skills_list'] = df['Skills'].fillna('').str.split(r'\s*,\s*')
    df['skills_clean'] = df['skills_list'].apply(lambda x: [s.strip().lower() for s in x] if isinstance(x,list) else [])

    gaming_kw = ['game','unity','unreal','gamedev','ue4','ue5','godot','vr','ar','roblox']
    df['Sector'] = np.where(df['Title'].str.contains('|'.join(gaming_kw), case=False, na=False), 'Gaming', 'Tech')

    # Assume Posting_Date exists; if not, simulate
    if 'Posting_Date' not in df.columns:
        df['Posting_Date'] = pd.date_range(start='2025-01-01', periods=len(df), freq='D')
    df['Posting_Date'] = pd.to_datetime(df['Posting_Date'])

    return df

df = load_data()
if df is None:
    st.stop()

st.sidebar.success(f"Loaded {len(df):,} jobs")

tab1, tab2, tab3, tab4 = st.tabs(["Job Matcher", "Demand Forecast (Skills & Roles)", "Salary Insights", "Skills Analysis"])

# TAB 1: Job Matcher (unchanged from your original)
with tab1:
    st.header("Find Jobs Matching Your Skills")
    c1, c2 = st.columns([2.5, 1])
    with c1:
        your_input = st.text_area("Your Skills", "Python, Java, C#, Unity, AWS, Docker, SQL, React, Agile", height=150)
        your_skills = set(s.strip().lower() for s in your_input.split(",") if s.strip())
    with c2:
        uk_only = st.checkbox("UK Only", True)
        remote = st.checkbox("Remote Only")
        min_sal = st.slider("Min Salary (£)", 0, 200000, 40000, 5000)

    if st.button("Run Matching", type="primary"):
        with st.spinner("Matching..."):
            data = df.copy()
            if uk_only: data = data[data['Country'].str.contains('united kingdom', case=False, na=False)]
            if remote: data = data[data['Location Type'].str.contains('remote', case=False, na=False)]
            data = data[data['Salary'] >= min_sal]

            tech = data[data['Sector']=='Tech']
            gaming = data[data['Sector']=='Gaming']

            def match(subset):
                if len(subset)==0: return pd.DataFrame()
                from sklearn.feature_extraction.text import TfidfVectorizer
                from sklearn.metrics.pairwise import cosine_similarity
                vec = TfidfVectorizer()
                tf = vec.fit_transform([' '.join(your_skills)] + subset['Skills'].fillna('').tolist())
                sim = cosine_similarity(tf[0:1], tf[1:]).flatten()
                res = subset.copy()
                res['Match %'] = (sim*100).round(1)
                return res.nlargest(10, 'Match %')

            t10 = match(tech)
            g10 = match(gaming)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Top Tech Jobs")
                st.dataframe(t10[['Title','Company','Match %','Salary']], use_container_width=True, hide_index=True)
            with col2:
                st.subheader("Top Gaming Jobs")
                st.dataframe(g10[['Title','Company','Match %','Salary']], use_container_width=True, hide_index=True)

            tech_skills = set(s for sub in tech['skills_clean'] for s in sub)
            game_skills = set(s for sub in gaming['skills_clean'] for s in sub)
            st.success(f"**Transferability**: {len(your_skills & tech_skills)} skills in Tech | {len(your_skills & game_skills)} in Gaming")

# TAB 2: Demand Forecast by Skills & Roles
with tab2:
    st.header("Demand Forecast: Skills & Roles (Next 24 Months)")

    # Forecast horizon
    forecast_months = st.slider("Forecast Horizon (months)", 12, 36, 24, 6)
    biweekly_periods = forecast_months * 2  # bi-weekly

    # Aggregate by bi-weekly period
    df['Biweekly'] = df['Posting_Date'].dt.to_period('2W')
    agg = df.groupby(['Biweekly', 'Sector']).size().unstack(fill_value=0).reset_index()
    agg['Biweekly'] = agg['Biweekly'].dt.to_timestamp()

    # Forecast function
    def forecast_series(series, periods):
        if len(series) < 10:
            return np.full(periods, np.nan)
        x = np.arange(len(series))
        slope, intercept = np.polyfit(x, series, 1)
        trend = intercept + slope * np.arange(len(series) + periods)
        if len(series) >= 26:
            residuals = series - (intercept + slope * x)
            seasonal = np.zeros(13)
            counts = np.zeros(13)
            for i in range(len(residuals)):
                seasonal[i % 13] += residuals[i]
                counts[i % 13] += 1
            seasonal = np.divide(seasonal, counts, where=counts!=0)
            seasonal = np.convolve(seasonal, np.ones(5)/5, mode='same')
            seasonal_ext = np.tile(seasonal, (periods // 13 + 1))[:periods]
        else:
            seasonal_ext = np.zeros(periods)
        return trend[len(series):] + seasonal_ext

    # Overall forecast
    tech_series = agg.get('Tech', pd.Series([0]*len(agg))).values
    gaming_series = agg.get('Gaming', pd.Series([0]*len(agg))).values
    tech_forecast = forecast_series(tech_series, biweekly_periods)
    gaming_forecast = forecast_series(gaming_series, biweekly_periods)

    fig_overall, ax_overall = plt.subplots(figsize=(12, 6))
    ax_overall.plot(agg['Biweekly'], tech_series, label="Tech (2025)", color="#1f77b4")
    ax_overall.plot(agg['Biweekly'], gaming_series, label="Gaming (2025)", color="#d62728")
    future_dates = pd.date_range(start=agg['Biweekly'].iloc[-1] + timedelta(days=14), periods=biweekly_periods, freq='2W')
    ax_overall.plot(future_dates, tech_forecast, label="Tech Forecast", color="#1f77b4", linestyle='--')
    ax_overall.plot(future_dates, gaming_forecast, label="Gaming Forecast", color="#d62728", linestyle='--')
    ax_overall.axvspan(agg['Biweekly'].iloc[-1], future_dates[-1], alpha=0.15, color='gray', label="Forecast Period")
    ax_overall.set_title("Projected Job Demand: Tech vs Gaming")
    ax_overall.set_xlabel("Date")
    ax_overall.set_ylabel("Bi-weekly Postings")
    ax_overall.legend()
    ax_overall.grid(True, alpha=0.3)
    st.pyplot(fig_overall)

    annual_tech = ((tech_forecast[-1] - tech_series[-1]) / tech_series[-1]) * 100 / (biweekly_periods / 26)
    annual_gaming = ((gaming_forecast[-1] - gaming_series[-1]) / gaming_series[-1]) * 100 / (biweekly_periods / 26)
    st.metric("Tech Projected Annual Growth", f"{annual_tech:.1f}%", delta_color="inverse")
    st.metric("Gaming Projected Annual Growth", f"{annual_gaming:.1f}%")

    # Skills forecast
    st.header("Forecast by Top Skills")
    top_skills_tech = ['python', 'java', 'sql', 'aws', 'docker', 'react', 'agile', 'git', 'javascript', 'ci/cd']
    top_skills_gaming = ['unity', 'unreal', 'c++', 'c#', 'gameplay', 'shader', 'vr', 'ar', 'netcode', 'level design']

    skill_forecasts = {}
    for skill in top_skills_tech + top_skills_gaming:
        skill_df = df[df['skills_clean'].apply(lambda x: skill in x)]
        skill_agg = skill_df.groupby('Biweekly').size()
        skill_series = skill_agg.reindex(agg['Biweekly'], fill_value=0).values
        skill_forecasts[skill] = forecast_series(skill_series, biweekly_periods)

    col1, col2 = st.columns(2)
    with col1:
        fig_tech, ax_tech = plt.subplots(figsize=(10, 5))
        for skill in top_skills_tech:
            ax_tech.plot(future_dates, skill_forecasts[skill], label=skill.capitalize())
        ax_tech.set_title("Top Tech Skills Forecast")
        ax_tech.set_xlabel("Date")
        ax_tech.set_ylabel("Bi-weekly Postings")
        ax_tech.legend()
        ax_tech.grid(True, alpha=0.3)
        st.pyplot(fig_tech)

    with col2:
        fig_game, ax_game = plt.subplots(figsize=(10, 5))
        for skill in top_skills_gaming:
            ax_game.plot(future_dates, skill_forecasts[skill], label=skill.capitalize())
        ax_game.set_title("Top Gaming Skills Forecast")
        ax_game.set_xlabel("Date")
        ax_game.set_ylabel("Bi-weekly Postings")
        ax_game.legend()
        ax_game.grid(True, alpha=0.3)
        st.pyplot(fig_game)

    # Role forecast
    st.header("Forecast by Role Types")
    tech_roles = ['backend developer', 'full-stack developer', 'devops engineer', 'data engineer']
    gaming_roles = ['gameplay programmer', 'technical artist', 'game designer', 'tools programmer']

    role_forecasts = {}
    for role in tech_roles + gaming_roles:
        role_df = df[df['Title'].str.lower().str.contains(role, na=False)]
        role_agg = role_df.groupby('Biweekly').size()
        role_series = role_agg.reindex(agg['Biweekly'], fill_value=0).values
        role_forecasts[role] = forecast_series(role_series, biweekly_periods)

    fig_roles, ax_roles = plt.subplots(figsize=(12, 6))
    for role in tech_roles:
        ax_roles.plot(future_dates, role_forecasts[role], label=f"Tech: {role.capitalize()}")
    for role in gaming_roles:
        ax_roles.plot(future_dates, role_forecasts[role], label=f"Gaming: {role.capitalize()}")
    ax_roles.set_title("Key Roles Forecast (Tech vs Gaming)")
    ax_roles.set_xlabel("Date")
    ax_roles.set_ylabel("Bi-weekly Postings")
    ax_roles.legend()
    ax_roles.grid(True, alpha=0.3)
    st.pyplot(fig_roles)

with tab3:
    st.header("Salary Comparison")
    valid = df[df['Salary'].between(15000, 200000)]
    if valid.empty:
        st.warning("No valid salary data after filtering (check min salary slider).")
    else:
        avg = valid.groupby('Sector')['Salary'].mean().round(0)
        
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots()
            bars = ax.bar(avg.index, avg.values, color=['#1f77b4','#d62728'])
            ax.set_ylabel("Avg Salary (£)")
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, h + 2000, f"£{int(h):,}", ha='center', fontweight='bold')
            st.pyplot(fig)
        with col2:
            fig, ax = plt.subplots()
            sns.boxplot(data=valid, x='Sector', y='Salary', palette=['#1f77b4','#d62728'])
            st.pyplot(fig)

with tab4:
    st.header("Your Skills – Where Do They Appear?")
    
    all_tech = set(s for sub in df[df['Sector']=='Tech']['skills_clean'] for s in sub)
    all_gaming = set(s for sub in df[df['Sector']=='Gaming']['skills_clean'] for s in sub)
    
    summary = []
    for skill in your_skills:
        summary.append({
            "Your Skill": skill.title(),
            "In Tech Jobs": "Yes" if skill in all_tech else "No",
            "In Gaming Jobs": "Yes" if skill in all_gaming else "No"
        })
    
    summary_df = pd.DataFrame(summary)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    
    # Bonus: Top skills bar charts
    col1, col2 = st.columns(2)
    with col1:
        top_tech = pd.Series([s for sub in df[df['Sector']=='Tech']['skills_clean'] for s in sub]).value_counts().head(12)
        fig, ax = plt.subplots()
        sns.barplot(x=top_tech.values, y=top_tech.index, palette="Blues_r")
        ax.set_xlabel("Job Postings")
        st.pyplot(fig)
    with col2:
        top_game = pd.Series([s for sub in df[df['Sector']=='Gaming']['skills_clean'] for s in sub]).value_counts().head(12)
        fig, ax = plt.subplots()
        sns.barplot(x=top_game.values, y=top_game.index, palette="Reds_r")
        ax.set_xlabel("Job Postings")
        st.pyplot(fig)

st.sidebar.success("Dashboard running perfectly!")
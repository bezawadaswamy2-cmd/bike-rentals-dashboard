import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 4)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(page_title="Bike Rentals Dashboard", layout="wide")

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("🚲 Washington D.C. Bike Rentals – Interactive Dashboard")
st.markdown(
    "This dashboard analyzes the impact of **time, season, weather, and working days** "
    "on bike rental demand in Washington D.C."
)

# --------------------------------------------------
# Load data
# --------------------------------------------------
df = pd.read_csv("train.csv")

# ✅ FIXED: datetime conversion (day-first format)
df['datetime'] = pd.to_datetime(df['datetime'], dayfirst=True)

# --------------------------------------------------
# Feature engineering
# --------------------------------------------------
df['year'] = df['datetime'].dt.year
df['month'] = df['datetime'].dt.month
df['hour'] = df['datetime'].dt.hour
df['dayofweek'] = df['datetime'].dt.dayofweek

# Season mapping
season_map = {
    1: 'Spring',
    2: 'Summer',
    3: 'Fall',
    4: 'Winter'
}
df['season_name'] = df['season'].map(season_map)

# Day period
bins = [0, 6, 12, 18, 24]
labels = ['Night', 'Morning', 'Afternoon', 'Evening']
df['day_period'] = pd.cut(df['hour'], bins=bins, labels=labels, right=False)

# --------------------------------------------------
# Sidebar filters (INTERACTIVE WIDGETS)
# --------------------------------------------------
st.sidebar.header("🔍 Filters")

year_selected = st.sidebar.selectbox(
    "Select Year",
    sorted(df['year'].unique())
)

workingday_selected = st.sidebar.selectbox(
    "Working Day",
    ["All", 0, 1],
    format_func=lambda x: "All" if x == "All" else ("Non-Working Day" if x == 0 else "Working Day")
)

season_selected = st.sidebar.multiselect(
    "Season",
    options=df['season_name'].unique(),
    default=df['season_name'].unique()
)

# --------------------------------------------------
# Apply filters
# --------------------------------------------------
filtered_df = df[df['year'] == year_selected]

if workingday_selected != "All":
    filtered_df = filtered_df[filtered_df['workingday'] == workingday_selected]

filtered_df = filtered_df[filtered_df['season_name'].isin(season_selected)]

# --------------------------------------------------
# Layout
# --------------------------------------------------
col1, col2 = st.columns(2)

# --------------------------------------------------
# Plot 1: Mean rentals by hour
# --------------------------------------------------
with col1:
    st.subheader("⏰ Mean Rentals by Hour of Day")

    hourly_mean = (
        filtered_df.groupby('hour')['count']
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots()
    sns.lineplot(
        data=hourly_mean,
        x='hour',
        y='count',
        marker='o',
        ax=ax
    )

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Rentals")
    ax.set_title("Hourly Rental Pattern")

    st.pyplot(fig)


# --------------------------------------------------
# Plot 2: Mean rentals by season
# --------------------------------------------------
with col2:
    st.subheader("🍂 Mean Rentals by Season")

    season_mean = (
        filtered_df.groupby('season_name')['count']
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots()
    sns.barplot(
        x=season_mean.index,
        y=season_mean.values,
        ax=ax
    )

    ax.set_xlabel("Season")
    ax.set_ylabel("Average Rentals")
    ax.set_title("Seasonal Bike Demand")

    st.pyplot(fig)

# --------------------------------------------------
# Plot 3: Working vs Non-Working Day
# --------------------------------------------------
st.subheader("🏢 Working Day vs Non-Working Day")

workday_mean = (
    filtered_df.groupby('workingday')['count']
    .mean()
    .reset_index()
)

workday_mean['workingday'] = workday_mean['workingday'].map({
    0: 'Non-Working Day',
    1: 'Working Day'
})

fig, ax = plt.subplots()
sns.barplot(
    data=workday_mean,
    x='workingday',
    y='count',
    ax=ax
)

ax.set_xlabel("")
ax.set_ylabel("Average Rentals")
ax.set_title("Impact of Working Day on Rentals")

st.pyplot(fig)


# --------------------------------------------------
# Plot 4: Weather impact
# --------------------------------------------------
st.subheader("🌦️ Weather vs Rentals")

weather_mean = (
    filtered_df.groupby('weather')['count']
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()
sns.barplot(
    data=weather_mean,
    x='weather',
    y='count',
    ax=ax
)

ax.set_xlabel("Weather Category (1 = Best → 4 = Worst)")
ax.set_ylabel("Average Rentals")
ax.set_title("Effect of Weather on Bike Rentals")

st.pyplot(fig)

# --------------------------------------------------
# Plot 5: Day period analysis
# --------------------------------------------------
st.subheader("🕒 Rentals by Period of Day")

day_period_mean = (
    filtered_df.groupby('day_period', observed=True)['count']
    .mean()
    .reset_index()
)

fig, ax = plt.subplots()
sns.barplot(
    data=day_period_mean,
    x='day_period',
    y='count',
    ax=ax
)

ax.set_xlabel("Day Period")
ax.set_ylabel("Average Rentals")
ax.set_title("Bike Rentals Across Day Periods")

st.pyplot(fig)


# --------------------------------------------------
# Plot 6: Correlation heatmap
# --------------------------------------------------
st.subheader("📊 Correlation Heatmap")

numeric_df = filtered_df.select_dtypes(include=np.number)

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(
    numeric_df.corr(),
    cmap='coolwarm',
    linewidths=0.5,
    ax=ax
)

ax.set_title("Correlation Between Numerical Variables")

st.pyplot(fig)


# --------------------------------------------------
# Key observations
# --------------------------------------------------
st.markdown("## 📌 Key Observations")
st.markdown(
    """
- Bike rentals peak during **morning and evening hours**, indicating commuting behavior.
- **Summer and Fall** show the highest average bike demand.
- **Working days** have higher rentals compared to non-working days.
- Poor **weather conditions** significantly reduce bike rentals.
- Temperature and hour of the day are strongly correlated with rental count.
"""
)

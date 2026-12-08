import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import requests
from io import BytesIO

# 🎨 Sidebar Styling
st.markdown("""
    <style>
    [data-testid="stSidebar"] { min-width: 360px !important; max-width: 360px !important; }
    [data-testid="stSidebar"] label { font-size: 11px !important; font-weight: 500 !important; margin-bottom: -10px !important; white-space: nowrap !important; }
    [data-testid="stSidebar"] .st-bb { margin-bottom: -15px !important; }
    [data-testid="stSidebar"] .st-br { margin-bottom: 10px !important; }
    [data-testid="stSidebarContent"] { padding-right: 15px !important; }
    </style>
    """, unsafe_allow_html=True)

# 🎯 Load Dataset
# 🚀 Temporarily disable caching to force a fresh dataset reload
def load_data():
    url = "https://raw.githubusercontent.com/Gadamer007/Retirement_location_v2/main/Ret_data.xlsx"
    response = requests.get(url)
    response.raise_for_status()
    df = pd.read_excel(BytesIO(response.content), sheet_name="Country")
    return df

# 📌 Load and Preprocess Data
data = load_data()
# st.write(data[data["Country"] == "Hong Kong (China)"])
data["Country"] = data["Country"].str.strip().str.title()

# 🌎 Define Country-to-Continent Mapping
continent_mapping = {
    'United States': 'America', 'Canada': 'America', 'Mexico': 'America', 'Brazil': 'America',
    'Argentina': 'America', 'Chile': 'America', 'Colombia': 'America', 'Peru': 'America', 'Uruguay': 'America',
    'Costa Rica': 'America', 'Panama': 'America', 'Trinidad And Tobago': 'America', 'Puerto Rico': 'America',
    'Dominican Republic': 'America', 'Paraguay': 'America', 'Ecuador': 'America', 'Venezuela': 'America',
    'South Africa': 'Africa', 'Egypt': 'Africa', 'Nigeria': 'Africa', 'Kenya': 'Africa', 'Morocco': 'Africa',
    'Mauritius': 'Africa', 'Tunisia': 'Africa', 'Ghana': 'Africa', 'Uganda': 'Africa', 'Algeria': 'Africa',
    'Libya': 'Africa', 'Zimbabwe': 'Africa', 'Iceland': 'Europe', 'Hong Kong (China)': 'Asia',
    'China': 'Asia', 'Japan': 'Asia', 'India': 'Asia', 'South Korea': 'Asia', 'Thailand': 'Asia',
    'Singapore': 'Asia', 'Malaysia': 'Asia', 'Israel': 'Asia', 'Taiwan': 'Asia', 'Jordan': 'Asia',
    'Kazakhstan': 'Asia', 'Lebanon': 'Asia', 'Armenia': 'Asia', 'Iraq': 'Asia', 'Uzbekistan': 'Asia',
    'Vietnam': 'Asia', 'Philippines': 'Asia', 'Kyrgyzstan': 'Asia', 'Bangladesh': 'Asia', 'Iran': 'Asia',
    'Nepal': 'Asia', 'Sri Lanka': 'Asia', 'Pakistan': 'Asia', 'Kuwait': 'Asia', 'Turkey': 'Asia',
    'Indonesia': 'Asia', 'United Arab Emirates': 'Asia', 'Saudi Arabia': 'Asia', 'Bahrain': 'Asia',
    'Qatar': 'Asia', 'Oman': 'Asia', 'Azerbaijan': 'Asia',
    'Germany': 'Europe', 'France': 'Europe', 'United Kingdom': 'Europe', 'Italy': 'Europe', 'Spain': 'Europe',
    'Netherlands': 'Europe', 'Sweden': 'Europe', 'Denmark': 'Europe', 'Norway': 'Europe', 'Ireland': 'Europe',
    'Finland': 'Europe', 'Belgium': 'Europe', 'Austria': 'Europe', 'Switzerland': 'Europe', 'Luxembourg': 'Europe',
    'Czech Republic': 'Europe', 'Slovenia': 'Europe', 'Estonia': 'Europe', 'Poland': 'Europe', 'Malta': 'Europe',
    'Croatia': 'Europe', 'Lithuania': 'Europe', 'Slovakia': 'Europe', 'Latvia': 'Europe', 'Portugal': 'Europe',
    'Bulgaria': 'Europe', 'Hungary': 'Europe', 'Romania': 'Europe', 'Greece': 'Europe', 'Montenegro': 'Europe',
    'Serbia': 'Europe', 'Bosnia And Herzegovina': 'Europe', 'North Macedonia': 'Europe', 'Albania': 'Europe',
    'Moldova': 'Europe', 'Belarus': 'Europe', 'Georgia': 'Europe', 'Ukraine': 'Europe', 'Russia': 'Europe',
    'Cyprus': 'Europe', 'Kosovo (Disputed Territory)': 'Europe', 'Australia': 'Oceania', 'New Zealand': 'Oceania',
    # ➕ Added Oct 2026: countries new in the cost-of-living list
    'Bolivia': 'America', 'Cuba': 'America', 'Bermuda': 'America', 'Cayman Islands': 'America', 'Bahamas': 'America',
    'Jamaica': 'America', 'Guyana': 'America', 'Suriname': 'America', 'Guatemala': 'America', 'Belize': 'America',
    'El Salvador': 'America', 'Honduras': 'America', 'Nicaragua': 'America',
    'Jersey': 'Europe', 'Guernsey': 'Europe', 'Gibraltar': 'Europe', 'Isle Of Man': 'Europe',
    'Tajikistan': 'Asia', 'Turkmenistan': 'Asia', 'Macao (China)': 'Asia', 'Maldives': 'Asia', 'Yemen': 'Asia',
    'Brunei': 'Asia', 'Mongolia': 'Asia', 'Myanmar': 'Asia', 'Cambodia': 'Asia', 'Syria': 'Asia', 'Afghanistan': 'Asia',
    'Seychelles': 'Africa', 'Democratic Republic Of The Congo': 'Africa', 'Senegal': 'Africa', 'Ivory Coast': 'Africa',
    'Ethiopia': 'Africa', 'Cape Verde': 'Africa', 'Cameroon': 'Africa', 'Zambia': 'Africa', 'Angola': 'Africa',
    'Namibia': 'Africa', 'Mozambique': 'Africa', 'Rwanda': 'Africa', 'Botswana': 'Africa', 'Tanzania': 'Africa',
    'Madagascar': 'Africa',
    'Solomon Islands': 'Oceania', 'Papua New Guinea': 'Oceania', 'Fiji': 'Oceania'
}

# 🔥 Assign Continent
data["Continent"] = data["Country"].map(continent_mapping)

# 📊 Variables
variables = [
    "Safety", "Healthcare", "Political Stability", "Pollution", "Climate", 
    "English Proficiency", "Openness", "Natural Scenery", "Natural Disaster",
    "Life Expectancy at 60"  # ➕ NEW (Oct 2026): UN life expectancy at age 60
]
# ✅ Only use variables that exist in the data file (lets the script run before a new column is added)
variables = [v for v in variables if v in data.columns]

map_variables = variables + ["Cost of Living"]  # ✅ NEW: Separate list for the map



# 🚀 Normalize & Rank Data
def normalize_and_rank(df):
    for var in variables:
        if var in df.columns:
            df[var] = pd.to_numeric(df[var], errors="coerce")
            # ✅ CHANGED (Oct 2026): rank-based score scaled so that best = 100 and worst = 0 for EVERY variable.
            #    (Before, the best country could get < 100 when tied, e.g. native-English countries,
            #     and "lower is better" variables could never reach 100.)
            #    Tied countries share the better rank.
            lower_is_better = var in ["Pollution", "Openness", "Natural Scenery", "Natural Disaster"]
            r = df[var].rank(method="max", ascending=not lower_is_better)
            df[var] = (r - r.min()) / (r.max() - r.min()) * 100

            df[f"{var}_Category"] = pd.qcut(df[var], q=5, labels=[5, 4, 3, 2, 1])  

    return df

data = normalize_and_rank(data)

# 🏆 Title at the Very Top
# st.title("Best Countries for Early Retirement: Where to Retire Abroad?")

# Instructions Section
#with st.expander("📖  Instructions (Click to Expand/Collapse)"):
#    st.write("""
#    - This tool helps users identify the **best countries for retirement** abroad.  
#    - Use the **left panel** to **select variables** that matter to you (e.g., uncheck Pollution if it’s not a factor).  
 #   - **Adjust sliders** to filter out low-performing countries for a given variable.  
#    - The tool calculates a **Retirement Suitability Score** as the average of the selected factors.  
#    - The **figure plots this score** against **cost of living (COL)** to highlight potential destinations.  
#    - Use the **zoom tool** (top-right of the figure) to explore specific countries.  
#    - Select/unselect **Continents** of interest.  
#    - If desired, remove countries with **missing data** directly above the plot.
#    - The **map below** shows how the Retirement Suitability factors are distributed geographically.   
#    - The tool does not account for **Capital Gains Tax (CGT)**, but users should consider it **[see here](https://taxsummaries.pwc.com/quick-charts/capital-gains-tax-cgt-rates)**.  
#    """)

# 🌎 Continent Selection Directly Below Title
st.subheader("🌍 Select Continents to Display")
selected_continents = st.multiselect(
    "Select Continents",
    options=data["Continent"].unique().tolist(),
    default=data["Continent"].unique().tolist()
)
df_filtered = data[data["Continent"].isin(selected_continents)]

# 🚫 Checkbox to Show Incomplete Data
# ✅ CHANGED (Oct 2026): incomplete countries hidden by default; users tick to show them
include_incomplete = st.checkbox("Show countries with incomplete data (more than 2 N/A)", value=False)
if not include_incomplete:
    # ✅ FIX (Oct 2026): count missing values only across the suitability variables
    df_filtered = df_filtered[df_filtered[variables].isna().sum(axis=1) <= 2]

# 🛠️ Sidebar Filters (Restored Sliders)
st.sidebar.subheader("Select Variables for Retirement Suitability")
st.sidebar.markdown("<small>Move slider to the left to drop worst performing countries. For example, moving slider from 5 to 4 drops the bottom 20% performing countries.</small>", unsafe_allow_html=True)
sliders = {}
selected_vars = []

cols = st.sidebar.columns(2)  
for i, var in enumerate(variables):
    with cols[i % 2]:  
        checked = st.checkbox(f"**{var}**", value=True, key=f"check_{var}")
        if checked:
            sliders[var] = st.slider("", 1, 5, 5, key=f"slider_{var}")
            selected_vars.append(var)

# 🎯 Apply Filters
for var in selected_vars:
    df_filtered = df_filtered[
        (df_filtered[f"{var}_Category"].fillna(1).astype(int) <= sliders[var])  # ✅ Keep NAs
        | (df_filtered[f"{var}_Category"].isna())  # ✅ Allow missing values to pass through
    ]


# 🏆 Compute Suitability Score
df_filtered["Retirement Suitability"] = df_filtered[selected_vars].drop(columns=["Cost of Living"], errors="ignore").mean(axis=1, skipna=True)

# 📈 Plot
if df_filtered.empty:
    st.error("No data available to plot. Adjust filter settings.")
else:
    # 📌 Define hover information (Ensures all 9 variables appear with NA for missing)
    # Round numeric columns only, leave string columns untouched
    for col in df_filtered.columns:
        if col in ["Country", "Continent"]:
            continue
        elif df_filtered[col].dtype == "object":
            df_filtered[col] = df_filtered[col].fillna("NA")
        else:
            try:
                df_filtered[col] = pd.to_numeric(df_filtered[col], errors="coerce").round(2)
            except Exception:
                pass

    
   
    # 📌 Define hover_data explicitly to avoid conflicts with data_frame
    # 📌 Ensure hover data explicitly avoids duplicate column conflicts
    hover_data = {
        "Continent": True,
        "Country": True,
        "Retirement Suitability": ":.2f",
        "Cost of Living": ":.2f",
    }
    
    # ➕ Manually add selected variables without conflicting with the DataFrame
    # Fix: Ensure all variables exist in df_filtered before adding to hover_data
    for var in variables:
        if var in df_filtered.columns:
            df_filtered[var] = pd.to_numeric(df_filtered[var], errors="coerce").round(2)
            hover_data[var] = ":.2f"

    
    # 🏷️ Hover text in a fixed order: Continent, Country, Suitability, Cost of Living, then each factor
    def _fmt(v):
        return "NA" if pd.isna(v) else f"{v:.1f}"
    def _hover_text(row):
        lines = [
            f"Continent: {row['Continent']}",
            f"<b>Country: {row['Country']}</b>",
            f"Retirement Suitability: {_fmt(row['Retirement Suitability'])}",
            f"Cost of Living: {_fmt(row['Cost of Living'])}",
        ]
        lines += [f"{var}: {_fmt(row[var])}" for var in variables if var in row.index]
        return "<br>".join(lines)
    df_filtered["_hover"] = df_filtered.apply(_hover_text, axis=1)

    # 📈 Updated Scatter Plot
    # 🌍 Define Fixed Colors for Continents
    continent_colors = {
        "America": "#ff7f0e",   # Blue
        "Europe": "#1f77b4",    # Orange 
        "Asia": "#2ca02c",      # Green
        "Africa": "#d62728",    # Red
        "Oceania": "#9467bd"    # Purple
    }
    
    # 📌 Updated Scatter Plot with Fixed Colors
    fig = px.scatter(
        df_filtered, 
        x="Retirement Suitability", 
        y="Cost of Living", 
        text="Country",
        color="Continent", 
        title="Retirement Suitability vs Cost of Living",
        labels={
            "Cost of Living": "Cost of Living (0 - 100)", 
            "Retirement Suitability": "Retirement Suitability (0 - 100)"
        },
        template="plotly_dark",
        custom_data=["_hover"],  # ✅ CHANGED (Oct 2026): custom hover text, Continent then Country first
        category_orders={"Continent": list(continent_colors.keys())},  # ✅ Keeps order consistent
        color_discrete_map=continent_colors  # ✅ Fixes colors
    )




    
    # ✅ Bubble size reduction and text over bubbles
    fig.update_traces(marker=dict(size=8), textposition="top center",
                      textfont=dict(color="rgba(255, 255, 255, 0.55)"),
                      hovertemplate="%{customdata[0]}<extra></extra>")
    
    # ✅ Dark background and gridline styling
    fig.update_layout(
        plot_bgcolor="black",
        paper_bgcolor="black",
        title=dict(
            text="Retirement Suitability vs Cost of Living",  # ✅ Explicitly set title
            font=dict(color="white", size=26),  # ✅ Increase font size (default ~24, so +2 units)
            x=0.5,  # ✅ Center title horizontally
            xanchor="center"  # ✅ Ensure title stays centered
        ),

        xaxis=dict(
            showgrid=True,  # ✅ Enables vertical grid lines
            gridcolor="rgba(255, 255, 255, 0.3)",  # ✅ Matches horizontal grid color
            linecolor="white",
            tickfont=dict(color="white")
        ),
        yaxis=dict(
            showgrid=True,  # ✅ Ensures horizontal grid stays
            gridcolor="rgba(255, 255, 255, 0.3)",  # ✅ Same color as x-axis
            linecolor="white",
            tickfont=dict(color="white")
        ),
        legend=dict(font=dict(color="white"))
    )


    #st.plotly_chart(fig, use_container_width=True)
    st.plotly_chart(fig, use_container_width=True, theme=None)

    # ℹ️ NEW (Oct 2026): how to read the numbers
    st.caption(
        "**How to read the scores:** each factor is a score from 0 to 100 that compares the countries in this tool "
        "(100 = best, 0 = worst). It is not the original value. For example, a Life Expectancy at 60 score of 64 means "
        "the country does better than about 64% of the countries here, not that people live to 64. "
        "Retirement Suitability is the average of the factors you select. Cost of Living is Numbeo's index "
        "including rent (New York = 100)."
    )

# 🌍 Global View Title - Reduce spacing even further
st.markdown("<h3 style='margin-bottom: -10px;'>🌍 Global View: Select Variable to Display on the Map</h3>", unsafe_allow_html=True)

# ✅ Move dropdown back to the left & ensure it works
selected_map_var = st.selectbox("Choose a variable to visualize", map_variables, key="map_variable")

# ✅ Wrap dropdown & map inside a container to fix spacing & layout
map_container = st.container()

with map_container:
    # ✅ Further reduce space between dropdown and map
    st.markdown("<div style='margin-top: -30px;'></div>", unsafe_allow_html=True)

    # ✅ Filtered Data for the Map (Only Countries Being Displayed)
    map_df = df_filtered[["Country", "Continent", selected_map_var]].copy()

    # 🛠 Ensure numerical data; keep missing values separate (FIX Oct 2026: no longer painted as worst score)
    map_df[selected_map_var] = pd.to_numeric(map_df[selected_map_var], errors="coerce")
    # ✅ FIX (Oct 2026): names the map doesn't recognise ("(China)" suffix)
    map_df["Country"] = map_df["Country"].replace({"Hong Kong (China)": "Hong Kong", "Macao (China)": "Macao"})
    map_missing = map_df[map_df[selected_map_var].isna()]
    map_df = map_df[map_df[selected_map_var].notna()]

    # 📌 Create the Choropleth Map
    fig_map = px.choropleth(
        map_df,
        locations="Country",
        locationmode="country names",
        color=selected_map_var,
        title=f"{selected_map_var} by Country",
        color_continuous_scale="RdYlGn",  # ✅ Red (low) → Yellow (medium) → Green (high)
        labels={selected_map_var: "Score"},  # ✅ Simplify legend
        template="plotly_dark"
    )

    # ⬜ Countries with missing data shown in grey
    if not map_missing.empty:
        fig_map.add_trace(go.Choropleth(
            locations=map_missing["Country"],
            locationmode="country names",
            z=[0] * len(map_missing),
            colorscale=[[0, "#7f7f7f"], [1, "#7f7f7f"]],
            showscale=False,
            hovertemplate="%{location}<br>No data<extra></extra>",
        ))

    # 📌 Ensure toolbar is inside the map
    fig_map.update_layout(
    geo=dict(
        resolution=50,  # ✅ Oct 2026: higher-detail outlines so small countries (Singapore, Malta, Bahrain...) appear
        showcoastlines=True,
        showland=True,
        landcolor="black"
    ),
    title=dict(
        font=dict(color="white"),
        x=0.5,
        xanchor="center"
    ),
    coloraxis_colorbar=dict(
        title=None,
        orientation="h",
        x=0.5,
        y=-0.25,  # ✅ Move the label up slightly (was -0.3)
        xanchor="center",
        yanchor="bottom"
    ),
    margin=dict(t=10, b=0, l=0, r=0),  # ✅ Reduce margins
)

# ✅ Ensure zoom/pan functions are inside the dark area of the map
#st.plotly_chart(fig_map, use_container_width=True, config={
st.plotly_chart(fig_map, use_container_width=True, theme=None, config={
    "displayModeBar": True, 
    "modeBarButtonsToAdd": ["zoom2d", "pan2d", "resetScale2d"],  
    "displaylogo": False
})












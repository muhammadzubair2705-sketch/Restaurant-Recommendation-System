import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# ==============================================================================
# 1. LUXURY THEMING & PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Epicurean | Group Intelligence Engine",
    page_icon="👑",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom injection of Premium Dark/Gold Theme (Luxury Aesthetic)
st.markdown("""
    <style>
    /* Global Background and Typography */
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0B0B0C !important;
        color: #E6E6E7 !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Header styling */
    .luxury-title {
        font-family: 'Cinzel', serif;
        font-size: 3.2rem;
        font-weight: 700;
        letter-spacing: 4px;
        text-align: center;
        background: linear-gradient(135deg, #BF953F 0%, #FCF6BA 25%, #B38728 50%, #FBF5B7 75%, #AA771C 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    
    .luxury-subtitle {
        font-family: 'Inter', sans-serif;
        font-weight: 300;
        font-size: 1rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        text-align: center;
        color: #8A8A8F;
        margin-bottom: 40px;
    }
    
    /* Card Layouts */
    .luxury-card {
        background: linear-gradient(145deg, #141416, #1D1D22);
        border: 1px solid rgba(191, 149, 63, 0.15);
        border-radius: 12px;
        padding: 30px;
        margin-bottom: 25px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    }
    
    .restaurant-card {
        background: linear-gradient(145deg, #18181C, #121214);
        border-left: 4px solid #BF953F;
        border-top: 1px solid rgba(191, 149, 63, 0.1);
        border-right: 1px solid rgba(191, 149, 63, 0.1);
        border-bottom: 1px solid rgba(191, 149, 63, 0.1);
        border-radius: 4px 12px 12px 4px;
        padding: 25px;
        margin-bottom: 20px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .restaurant-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(191, 149, 63, 0.15);
        border-left: 4px solid #FCF6BA;
    }
    
    /* Form components label coloring */
    label, p, .stMarkdown {
        color: #E6E6E7 !important;
    }
    
    /* Styling Streamlit Buttons to fit the theme */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #BF953F 0%, #AA771C 100%);
        color: #0B0B0C !important;
        font-family: 'Cinzel', serif;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 2px;
        border: none;
        padding: 12px 40px;
        border-radius: 4px;
        transition: all 0.3s ease;
        width: 100%;
        box-shadow: 0 4px 15px rgba(170, 119, 28, 0.4);
    }
    
    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #FCF6BA 0%, #BF953F 100%);
        box-shadow: 0 6px 25px rgba(252, 246, 186, 0.5);
        transform: scale(1.01);
    }
    
    /* Input field customizations */
    input, select, textarea, div[data-baseweb="input"], div[data-baseweb="select"] {
        background-color: #141416 !important;
        color: #FFFFFF !important;
        border-color: rgba(191, 149, 63, 0.3) !important;
    }
    
    /* Horizontal Dividers */
    hr {
        border-top: 1px solid rgba(191, 149, 63, 0.2) !important;
    }
    </style>
""", unsafe_allow_html=True)  # Fix applied here

# ==============================================================================
# 2. MODEL ARTIFACT LOADING
# ==============================================================================
@st.cache_resource
def load_ml_artifacts():
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('tfidf_matrix.pkl', 'rb') as f:
            tfidf_matrix = pickle.load(f)
        with open('df_sample.pkl', 'rb') as f:
            df_sample = pickle.load(f)
        return tfidf, tfidf_matrix, df_sample
    except FileNotFoundError:
        st.error("🔑 ML Artifacts missing. Please run your model preparation script first to generate pickle files.")
        return None, None, None

tfidf, tfidf_matrix, df_sample = load_ml_artifacts()

# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================
def get_item_modifier(item_str):
    light_items = ['coffee', 'tea', 'ice cream', 'shake', 'beverage', 'juice', 'mocktail', 'dessert', 'donut', 'cupcake', 'fries', 'soup']
    heavy_items = ['biryani', 'steak', 'platter', 'buffet', 'mutton', 'fish', 'seafood', 'burger', 'pizza', 'pasta']
    
    item_str = item_str.lower()
    if any(light in item_str for light in light_items):
        return 0.55
    elif any(heavy in item_str for heavy in heavy_items):
        return 1.25
    return 1.0

# ==============================================================================
# 4. USER INTERACTION & INTERFACE
# ==============================================================================
st.markdown("<h1 class='luxury-title'>E P I C U R E A N</h1>", unsafe_with_html=True)
st.markdown("<p class='luxury-subtitle'>Dynamic Group-Order Intelligence Engine</p>", unsafe_with_html=True)

if tfidf is not None:
    # Sidebar or Header Setup parameters
    st.markdown("<div class='luxury-card'>", unsafe_with_html=True)
    st.markdown("<h3 style='font-family:Cinzel; color:#BF953F; margin-top:0;'>I. Global Experience Setup</h3>", unsafe_with_html=True)
    
    col_a, col_b = st.columns(2)
    with col_a:
        global_cuisine = st.text_input("Global Cuisine Theme", placeholder="e.g., Italian, Continental, Asian, Any").strip().lower()
    with col_b:
        num_members = st.number_input("Total Dining Members", min_value=1, max_value=20, value=3, step=1)
        
    st.markdown("</div>", unsafe_with_html=True)

    # Member-by-Member dynamic inputs
    st.markdown("<div class='luxury-card'>", unsafe_with_html=True)
    st.markdown("<h3 style='font-family:Cinzel; color:#BF953F; margin-top:0;'>II. Individual Curations</h3>", unsafe_with_html=True)
    
    member_orders = []
    
    # Dynamically handle matrix row grids for up to 4 per line smoothly
    for idx in range(num_members):
        st.markdown(f"<p style='color:#BF953F; font-weight:600; margin-bottom:5px;'>👤 Member {idx+1}</p>", unsafe_with_html=True)
        c1, c2 = st.columns(2)
        with c1:
            item = st.text_input(f"Desired Selection", key=f"item_{idx}", placeholder="e.g., Pizza, Cappuccino, Steak")
        with c2:
            style = st.text_input(f"Ambience Pref.", key=f"style_{idx}", placeholder="e.g., Fine Dining, Cafe, Casual")
        member_orders.append({'item': item, 'style': style, 'modifier': get_item_modifier(item)})
        if idx < num_members - 1:
            st.markdown("<hr style='border-top: 1px solid rgba(255,255,255,0.05) !important;'>", unsafe_with_html=True)
            
    st.markdown("</div>", unsafe_with_html=True)

    # Dynamic Budget Tier
    st.markdown("<div class='luxury-card'>", unsafe_with_html=True)
    st.markdown("<h3 style='font-family:Cinzel; color:#BF953F; margin-top:0;'>III. Financial Limits</h3>", unsafe_with_html=True)
    col1, col2 = st.columns(2)
    with col1:
        min_budget = st.number_input("Minimum Aggregate Bill (Rs.)", min_value=0.0, value=0.0, step=100.0)
    with col2:
        max_budget = st.number_input("Maximum Aggregate Bill (Rs.)", min_value=0.0, value=15000.0, step=500.0)
    st.markdown("</div>", unsafe_with_html=True)

    # Logic execution
    st.markdown("<br>", unsafe_with_html=True)
    if st.button("ORCHESTRATE RECOMMENDATIONS"):
        with st.spinner("Analyzing gastronomic vectors..."):
            
            # Construct text matching strings
            all_items = " ".join([o['item'] for o in member_orders if o['item']])
            all_styles = " ".join([o['style'] for o in member_orders if o['style']])
            combined_group_profile = f"{global_cuisine} {all_items} {all_styles}"
            
            # Vector ML Match Engine
            user_vector = tfidf.transform([combined_group_profile])
            similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
            
            working_df = df_sample.copy()
            working_df['similarity'] = similarity_scores
            
            # Form calculations
            group_totals = []
            for _, row in working_df.iterrows():
                total_bill = 0
                for order in member_orders:
                    total_bill += row['cost_per_person'] * order['modifier']
                group_totals.append(total_bill)
                
            working_df['calculated_group_bill'] = group_totals
            
            # Segment filters
            filtered_df = working_df[
                (working_df['calculated_group_bill'] >= min_budget) & 
                (working_df['calculated_group_bill'] <= max_budget)
            ]
            filtered_df = filtered_df[filtered_df['similarity'] > 0]
            
            # Output Render Setup
            st.markdown("<h2 style='font-family:Cinzel; text-align:center; color:#BF953F; letter-spacing: 2px;'>THE CURATED SELECTIONS</h2>", unsafe_with_html=True)
            st.markdown("<hr style='width: 30%; margin: 0 auto 30px auto;'>", unsafe_with_html=True)
            
            if filtered_df.empty:
                st.warning("✨ No bespoke matches align cleanly with this specific group breakdown. Try expanding your luxury parameters.")
            else:
                recommendations = filtered_df.sort_values(by=['similarity', 'rate'], ascending=[False, False])
                final_results = recommendations[['name', 'cuisines', 'type', 'rate', 'cost_per_person', 'calculated_group_bill']].drop_duplicates(subset=['name']).head(4)
                
                for idx, row in final_results.iterrows():
                    # HTML Custom Card generation for smooth layout display
                    html_card = f"""
                    <div class='restaurant-card'>
                        <div style='display: flex; justify-content: space-between; align-items: center;'>
                            <h3 style='margin:0; font-family:"Cinzel", serif; color:#FCF6BA; font-size:1.4rem; letter-spacing:1px;'>{row['name'].upper()}</h3>
                            <span style='background: rgba(191,149,63,0.15); color: #FCF6BA; padding: 4px 12px; border-radius: 20px; font-size: 0.9rem; font-weight: 600; border: 1px solid rgba(191,149,63,0.3);'>
                                ⭐ {row['rate']}/5
                            </span>
                        </div>
                        <p style='margin: 8px 0 4px 0; font-size: 0.95rem; color: #8A8A8F;'><strong>Style:</strong> {row['type'].title()} &nbsp;|&nbsp; <strong>Cuisine:</strong> {row['cuisines'].title()}</p>
                        <div style='margin-top: 15px; padding-top: 15px; border-top: 1px dashed rgba(255,255,255,0.08);'>
                            <p style='margin-bottom:8px; font-weight:600; color:#BF953F; font-size:0.9rem; letter-spacing: 1px;'>RECEIPT ESTIMATION BREAKDOWN:</p>
                    """
                    st.markdown(html_card, unsafe_allow_html=True)  # Fix applied here
                    
                    # Columns inside standard markdown layout blocks to avoid component conflicts
                    col_metrics = st.columns(len(member_orders))
                    for i, order in enumerate(member_orders):
                        indiv_cost = int(row['cost_per_person'] * order['modifier'])
                        item_name = order['item'].title() if order['item'] else "Standard Fare"
                        with col_metrics[i]:
                            st.metric(label=f"Member {i+1} ({item_name})", value=f"Rs. {indiv_cost:,}")
                    
                    footer_html = f"""
                            <div style='margin-top: 15px; text-align: right;'>
                                <span style='font-size: 1.1rem; font-weight: 300; color: #E6E6E7;'>ESTIMATED TOTAL EXPENSE: </span>
                                <span style='font-size: 1.4rem; font-weight: 700; color: #FCF6BA; font-family: "Cinzel", serif; margin-left: 10px;'>Rs. {int(row['calculated_group_bill']):,}</span>
                            </div>
                        </div>
                    </div>
                    """
                    st.markdown(footer_html, unsafe_allow_html=True)  # Fix applied here

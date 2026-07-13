import numpy as np
import pandas as pd
import string
import os
import pickle  # Imported for dumping/saving models
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

clear_screen()



# Step 1 & 2: Load and Clean Data
df_raw = pd.read_csv("zomato.csv", engine='python', on_bad_lines='skip') 

df = df_raw.drop(['url', 'phone', 'menu_item'], axis=1, errors='ignore')
df.drop_duplicates(inplace=True)
df.dropna(subset=['rate', 'cuisines', 'listed_in(type)'], inplace=True)

df = df.rename(columns={'approx_cost(for two people)': 'cost', 
                        'listed_in(type)': 'type', 
                        'listed_in(city)': 'city'})

df = df.loc[df.rate !='NEW']
df = df.loc[df.rate !='-'].reset_index(drop=True)
remove_slash = lambda x: x.replace('/5', '') if isinstance(x, str) else x
df.rate = df.rate.apply(remove_slash).str.strip().astype('float')
df['cost'] = df['cost'].astype(str).str.replace(',', '').str.strip().astype(float)

# Base cost per single person for a standard meal
df['cost_per_person'] = df['cost'] / 2.0

df['reviews_list'] = df['reviews_list'].str.lower()
df['cuisines'] = df['cuisines'].str.lower()
df['type'] = df['type'].str.lower()
df['dish_liked'] = df['dish_liked'].str.lower().fillna('')

# Step 3 & 4: Model Training Matrix Processing
df_sample = df.sample(frac=0.4, random_state=42).reset_index(drop=True)
df_sample['metadata'] = (df_sample['cuisines'].fillna('') + ' ' + 
                         df_sample['dish_liked'] + ' ' + 
                         df_sample['type'].fillna('') + ' ' + 
                         df_sample['reviews_list'].fillna(''))

tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2)
tfidf_matrix = tfidf.fit_transform(df_sample['metadata'])

# ==================== DUMPING PART ====================
print("Dumping data frames and trained ML artifacts...")
with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

with open('tfidf_matrix.pkl', 'wb') as f:
    pickle.dump(tfidf_matrix, f)

with open('df_sample.pkl', 'wb') as f:
    pickle.dump(df_sample, f)
print("Dumping completed successfully!\n")
# ======================================================

# Helper logic to classify item weights dynamically
def get_item_modifier(item_str):
    light_items = ['coffee', 'tea', 'ice cream', 'shake', 'beverage', 'juice', 'mocktail', 'dessert', 'donut', 'cupcake', 'fries', 'soup']
    heavy_items = ['biryani', 'steak', 'platter', 'buffet', 'mutton', 'fish', 'seafood', 'burger', 'pizza', 'pasta']
    
    item_str = item_str.lower()
    if any(light in item_str for light in light_items):
        return 0.55  # Light/Side items cost less than a full meal
    elif any(heavy in item_str for heavy in heavy_items):
        return 1.25  # Main heavy items cost slightly more than the base average
    return 1.0  # Standard generic item baseline

# Interactive Loop Engine
while True:
    clear_screen()
    print("="*60)
    print(f"{'DYNAMIC GROUP-ORDER INTELLIGENCE ENGINE':^60}")
    print("="*60)
    
    # 1. Broad Group Setup
    q1_cuzzen = input("\n[🔹] Global Cuisine theme for the group? (e.g., Italian, Chinese, Any):\n ➔ ").strip().lower()
    
    try:
        num_members = int(input("\n[🔹] How many total members are in your dining group?:\n ➔ "))
        if num_members <= 0: num_members = 1
    except ValueError:
        num_members = 1
        
    # 2. Dynamic Member-by-Member Order Collection
    member_orders = []
    print("\n--- Gather Individual Orders ---")
    for i in range(num_members):
        print(f"\n👤 Member {i+1}:")
        item = input(f"   ➔ What specific item do they want to order? (e.g., Pizza, Coffee): ").strip()
        style = input(f"   ➔ Prefered style for this item? (e.g., Cafe, Fast Food, Casual): ").strip()
        member_orders.append({'item': item, 'style': style, 'modifier': get_item_modifier(item)})

    # 3. Dynamic Budget Setting
    print(f"\n[🔹] Target Group Bill Limit (Total for all {num_members} members):")
    min_input = input(" ➔ Minimum total group bill (or press Enter for 0): ").strip()
    max_input = input(" ➔ Maximum total group bill (or press Enter for no max): ").strip()
    
    try:
        min_budget = float(min_input) if min_input else 0.0
    except ValueError:
        min_budget = 0.0
    try:
        max_budget = float(max_input) if max_input else float('inf')
    except ValueError:
        max_budget = float('inf')

    # 4. Machine Learning Matching Profile Compilation
    # Combine the overarching group preference text components
    all_items = " ".join([o['item'] for o in member_orders])
    all_styles = " ".join([o['style'] for o in member_orders])
    combined_group_profile = f"{q1_cuzzen} {all_items} {all_styles}"
    
    user_vector = tfidf.transform([combined_group_profile])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
    
    working_df = df_sample.copy()
    working_df['similarity'] = similarity_scores
    
    # Calculate unique itemized billing structures for EVERY restaurant option dynamically
    group_totals = []
    for idx, row in working_df.iterrows():
        total_bill = 0
        for order in member_orders:
            # Individual item cost = restaurant's single-person base rate * item modifier weight
            total_bill += row['cost_per_person'] * order['modifier']
        group_totals.append(total_bill)
        
    working_df['calculated_group_bill'] = group_totals
    
    # Filter matches based on the dynamic combined total bills and text matches
    filtered_df = working_df[(working_df['calculated_group_bill'] >= min_budget) & (working_df['calculated_group_bill'] <= max_budget)]
    filtered_df = filtered_df[filtered_df['similarity'] > 0]
    
    print("\n" + "-"*60)
    print(f"{'TOP CURATED MATCHES FOR YOUR GROUP ORDER':^60}")
    print("-"*60)

    if filtered_df.empty:
        print(f"\n{'[!] No matches discovered fitting this specific group profile.':^60}\n")
    else:
        recommendations = filtered_df.sort_values(by=['similarity', 'rate'], ascending=[False, False])
        final_results = recommendations[['name', 'cuisines', 'type', 'rate', 'cost_per_person', 'calculated_group_bill']].drop_duplicates(subset=['name']).head(3)
        
        for idx, row in final_results.iterrows():
            print(f"🏅 \033[1m{row['name'].upper()}\033[0m  (Rating: ⭐ {row['rate']}/5)")
            print(f"   ├─ Style:   {row['type'].title()}")
            print(f"   ├─ Cuisine: {row['cuisines'][:50]}")
            print(f"   ├─ 🧾 ITEMIZED RECEIPT BREAKDOWN:")
            
            # Print how the math breaks down for each person at THIS specific restaurant
            for i, order in enumerate(member_orders):
                indiv_cost = int(row['cost_per_person'] * order['modifier'])
                print(f"   │  ├─ Member {i+1}: {order['item'].title()} ➔ Rs. {indiv_cost}")
                
            print(f"   └─ 💵 ESTIMATED TOTAL BILL: \033[1mRs. {int(row['calculated_group_bill'])}\033[0m\n")

    print("-"*60)
    continue_search = input("Run another dynamic group search? (y/n): ").strip().lower()
    if continue_search != 'y':
        print("\nClosing intelligence engine. Enjoy your meals!")
        break
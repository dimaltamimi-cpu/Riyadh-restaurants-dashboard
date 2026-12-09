import pandas as pd
import streamlit as st
import plotly.express as px
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title='Riyadh Restaurants Dashboard', layout='wide')

# Load data
@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

df = load_csv('riyadh_restaurants_final.csv')

st.title('Riyadh Restaurants Dashboard')
st.write('Explore restaurants in Riyadh by zone, category, and price.')

# Sidebar controls
with st.sidebar:
    st.header('Filters')

    zones = st.multiselect(
        'Zone',
        sorted(df['zone_name'].unique()),
        default=sorted(df['zone_name'].unique())
    )

    categories = st.multiselect(
        'Category',
        sorted(df['category_group'].unique()),
        default=sorted(df['category_group'].unique())
    )

    prices = st.multiselect(
        'Price',
        ['Cheap', 'Moderate', 'Expensive', 'Very Expensive', 'Unknown'],
        default=['Cheap', 'Moderate', 'Expensive', 'Very Expensive', 'Unknown']
    )

# Filter data
data = df[
    df['zone_name'].isin(zones) &
    df['category_group'].isin(categories) &
    df['price'].isin(prices)
]

if data.empty:
    st.warning('No restaurants match the selected filters. Please select at least one option in each filter.')
    st.stop()

# Same color for each zone in all charts
zone_colors = {'Central': '#EF553B', 'East': '#636EFA', 'North': '#00CC96',
               'South': '#FFA15A', 'West': '#AB63FA'}

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric('Restaurants', f"{len(data):,}")
col2.metric('Average Rating', f"{data['rating'].mean():.2f}")
col3.metric('Chains', f"{data['is_chain'].mean() * 100:.0f}%")

st.divider()

# Map
st.subheader('Restaurants Map')

fig_map = px.scatter_map(
    data,
    lat='lat',
    lon='lng',
    color='zone_name',
    color_discrete_map=zone_colors,
    hover_name='name',
    hover_data=['category_group', 'price', 'rating'],
    labels={'zone_name': 'Zone', 'category_group': 'Category',
            'price': 'Price', 'rating': 'Rating'},
    opacity=0.5,
    center={'lat': 24.71, 'lon': 46.67},
    zoom=9.5,
    height=550,
    map_style='open-street-map'
)
st.plotly_chart(fig_map, width='stretch')

# Charts in two columns
left, right = st.columns(2)

with left:
    st.subheader('Restaurants by Category')
    category_counts = data['category_group'].value_counts().reset_index()
    fig_cat = px.bar(
        category_counts,
        x='count',
        y='category_group',
        orientation='h',
        labels={'count': 'Number of Restaurants', 'category_group': 'Category'}
    )
    st.plotly_chart(fig_cat, width='stretch')

with right:
    st.subheader('Rating Distribution by Price')
    fig_price = px.box(
        data,
        x='price',
        y='rating',
        category_orders={'price': ['Cheap', 'Moderate', 'Expensive', 'Very Expensive', 'Unknown']},
        labels={'price': 'Price Category', 'rating': 'Rating (out of 10)'}
    )
    st.plotly_chart(fig_price, width='stretch')

st.divider()
st.header('Machine Learning: Predicting Restaurant Rating')

# Load model
model = joblib.load('decision_tree_model.pkl')
model_columns = joblib.load('model_columns.pkl')

# Prepare data (same steps as the notebook)
df_ml = df[df['has_rating'] == 1].copy()
threshold = df_ml['rating'].mean()

df_ml['Situation'] = df_ml['rating'].apply(
    lambda x: "High Rating" if x > threshold else "Low Rating"
)

ml_columns = ['price_level', 'likes_log', 'photos_log', 'tips_log',
              'branch_count', 'is_chain', 'lat', 'lng', 'category_group']

X = pd.get_dummies(df_ml[ml_columns], columns=['category_group'])
X['price_level'] = X['price_level'].fillna(0)
X = X[model_columns]
y = df_ml['Situation']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
y_pred = model.predict(X_test)

# Model KPIs
m1, m2, m3 = st.columns(3)
m1.metric('Model', 'Decision Tree')
m2.metric('Test Accuracy', f"{accuracy_score(y_test, y_pred) * 100:.0f}%")
m3.metric('High Rating Threshold', f"{threshold:.2f}")

left, right = st.columns(2)

# Confusion matrix
with left:
    st.subheader('Confusion Matrix')
    labels = ['High Rating', 'Low Rating']
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig_cm = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale='Blues',
        labels={'x': 'Predicted', 'y': 'Actual', 'color': 'Restaurants'}
    )
    st.plotly_chart(fig_cm, width='stretch')

# Feature importance
with right:
    st.subheader('Most Important Factors')
    importance = pd.DataFrame({
        'Feature': model_columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance').tail(10)

    feature_names = {
        'likes_log': 'Likes',
        'photos_log': 'Photos',
        'tips_log': 'Tips',
        'branch_count': 'Number of Branches',
        'is_chain': 'Is Chain',
        'price_level': 'Price Level',
        'lat': 'Latitude',
        'lng': 'Longitude'
    }
    importance['Feature'] = importance['Feature'].replace(feature_names)
    importance['Feature'] = importance['Feature'].str.replace('category_group_', 'Category: ')

    fig_imp = px.bar(
        importance,
        x='Importance',
        y='Feature',
        orientation='h'
    )
    st.plotly_chart(fig_imp, width='stretch')

# K-Means zones
st.subheader('Restaurant Zones (K-Means Clustering)')

zone_summary = data.groupby('zone_name').agg(
    restaurants=('name', 'count'),
    avg_rating=('rating', 'mean'),
    chains_percent=('is_chain', 'mean'),
    top_3_categories=('category_group', lambda x: ', '.join(x.value_counts().index[:3]))
).round(2)

zone_summary['chains_percent'] = (zone_summary['chains_percent'] * 100).round(1)
zone_summary = zone_summary.sort_values('avg_rating', ascending=False).reset_index()

fig_zone = px.box(
    data,
    x='zone_name',
    y='rating',
    color='zone_name',
    color_discrete_map=zone_colors,
    category_orders={'zone_name': list(zone_summary['zone_name'])},
    labels={'zone_name': 'Zone', 'rating': 'Rating (out of 10)'}
)
fig_zone.update_layout(showlegend=False)
st.plotly_chart(fig_zone, width='stretch')

st.dataframe(
    zone_summary.rename(columns={
        'zone_name': 'Zone',
        'restaurants': 'Restaurants',
        'avg_rating': 'Average Rating',
        'chains_percent': 'Chains %',
        'top_3_categories': 'Top 3 Categories'
    }),
    hide_index=True
)

st.divider()
st.header('Prediction Tool')

# Predict unrated restaurants
unrated = df[df['has_rating'] == 0].copy()

X_unrated = pd.get_dummies(unrated[ml_columns], columns=['category_group'])
X_unrated['price_level'] = X_unrated['price_level'].fillna(0)
X_unrated = X_unrated.reindex(columns=model_columns, fill_value=0)

unrated['Prediction'] = model.predict(X_unrated)
high_index = list(model.classes_).index('High Rating')
unrated['High_Prob'] = model.predict_proba(X_unrated)[:, high_index]

# 1. Predict one restaurant
st.subheader('Predict the Rating of an Unrated Restaurant')

selected = st.selectbox(
    'Choose a restaurant',
    unrated.sort_values('likes', ascending=False).index,
    format_func=lambda i: f"{unrated.loc[i, 'name']} ({unrated.loc[i, 'zone_name']})"
)

r = unrated.loc[selected]
confidence = r['High_Prob'] if r['Prediction'] == 'High Rating' else 1 - r['High_Prob']

p1, p2, p3, p4 = st.columns(4)
p1.metric('Predicted Rating', r['Prediction'])
p2.metric('Confidence', f"{confidence * 100:.0f}%")
p3.metric('Category', r['category_group'])
p4.metric('Likes', int(r['likes']))

fig_one = px.scatter_map(
    unrated.loc[[selected]],
    lat='lat',
    lon='lng',
    hover_name='name',
    center={'lat': r['lat'], 'lon': r['lng']},
    zoom=13,
    height=350,
    map_style='open-street-map'
)
fig_one.update_traces(marker={'size': 18})
st.plotly_chart(fig_one, width='stretch')

# 2. Hidden gems
st.subheader('Hidden Gems: Independent Unrated Restaurants Predicted as High Rating')

gems = unrated[
    unrated['zone_name'].isin(zones) &
    unrated['category_group'].isin(categories) &
    unrated['price'].isin(prices) &
    (unrated['Prediction'] == 'High Rating') &
    (unrated['is_chain'] == 0)
].sort_values(['likes', 'High_Prob'], ascending=False).head(10)

gems['Confidence'] = (gems['High_Prob'] * 100).round(0).astype(int).astype(str) + '%'

st.dataframe(
    gems[['name', 'category_group', 'zone_name', 'price', 'likes', 'Confidence']].rename(columns={
        'name': 'Restaurant',
        'category_group': 'Category',
        'zone_name': 'Zone',
        'price': 'Price',
        'likes': 'Likes'
    }),
    hide_index=True
)

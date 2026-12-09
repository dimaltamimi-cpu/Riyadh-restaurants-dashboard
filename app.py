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
m1.metric('Model', 'Decision Tree (depth 7)')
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

    fig_imp = px.bar(
        importance,
        x='Importance',
        y='Feature',
        orientation='h'
    )
    st.plotly_chart(fig_imp, width='stretch')
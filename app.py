import pandas as pd
import streamlit as st
import plotly.express as px
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title='What Makes a Riyadh Restaurant Highly Rated?', layout='wide')

# Load data
@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

df = load_csv('riyadh_restaurants_final.csv')

st.title('What Makes a Riyadh Restaurant Highly Rated?')
st.write('An interactive dashboard exploring 19,355 restaurants in Riyadh: what drives their ratings, and which restaurant types are likely to be highly rated in each zone.')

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

# Colors
main_color = '#E4572E'
zone_colors = {'Central': '#EF553B', 'East': '#636EFA', 'North': '#00CC96',
               'South': '#FFA15A', 'West': '#AB63FA'}
price_order = ['Cheap', 'Moderate', 'Expensive', 'Very Expensive', 'Unknown']

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric('Restaurants', f"{len(data):,}")
col2.metric('Average Rating', f"{data['rating'].mean():.2f}")
col3.metric('Chains', f"{data['is_chain'].mean() * 100:.0f}%")

tab1, tab2, tab3, tab4 = st.tabs(['Overview', 'Machine Learning', 'Prediction', 'Insights'])

# ---------------- Overview ----------------
with tab1:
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

    left, right = st.columns(2)

    with left:
        st.subheader('Restaurants by Category')
        category_counts = data['category_group'].value_counts().reset_index()
        fig_cat = px.bar(
            category_counts,
            x='count',
            y='category_group',
            orientation='h',
            color_discrete_sequence=[main_color],
            labels={'count': 'Number of Restaurants', 'category_group': 'Category'}
        )
        fig_cat.update_yaxes(categoryorder='total ascending')
        st.plotly_chart(fig_cat, width='stretch')

    with right:
        st.subheader('Rating Distribution by Price')
        fig_price = px.box(
            data,
            x='price',
            y='rating',
            color_discrete_sequence=[main_color],
            category_orders={'price': price_order},
            labels={'price': 'Price Category', 'rating': 'Rating (out of 10)'}
        )
        price_counts = data[data['has_rating'] == 1]['price'].value_counts()
        fig_price.update_xaxes(
            tickvals=price_order,
            ticktext=[f"{p} (n={price_counts.get(p, 0)})" for p in price_order]
        )
        st.plotly_chart(fig_price, width='stretch')

# ---------------- Machine Learning ----------------
# Load model
model = joblib.load('decision_tree_model.pkl')
model_columns = joblib.load('model_columns.pkl')

ml_columns = ['price_level', 'likes_log', 'photos_log', 'tips_log',
              'branch_count', 'is_chain', 'lat', 'lng', 'category_group']

with tab2:
    st.header('Predicting Restaurant Rating')

    # Prepare data (same steps as the notebook)
    df_ml = df[df['has_rating'] == 1].copy()
    threshold = df_ml['rating'].mean()

    df_ml['Situation'] = df_ml['rating'].apply(
        lambda x: "High Rating" if x > threshold else "Low Rating"
    )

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
            color_continuous_scale='Oranges',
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
            orientation='h',
            color_discrete_sequence=[main_color]
        )
        st.plotly_chart(fig_imp, width='stretch')

    # How likes affect rating
    st.subheader('How Likes Affect Rating')

    likes_data = data[data['has_rating'] == 1].copy()
    likes_data['likes_level'] = pd.cut(
        likes_data['likes'],
        bins=[-1, 10, 50, 200, float('inf')],
        labels=['0-10', '11-50', '51-200', '200+']
    )

    fig_likes = px.box(
        likes_data,
        x='likes_level',
        y='rating',
        color_discrete_sequence=[main_color],
        category_orders={'likes_level': ['0-10', '11-50', '51-200', '200+']},
        labels={'likes_level': 'Number of Likes', 'rating': 'Rating (out of 10)'}
    )
    st.plotly_chart(fig_likes, width='stretch')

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

# ---------------- Prediction ----------------
with tab3:
    st.header('Prediction Tool')
    st.write('Choose a zone and a restaurant type. The model predicts the rating of every restaurant of this type in the zone. If most are predicted high, this type is likely to be highly rated there.')

    df_ml['Predicted'] = model.predict(X)

    c1, c2 = st.columns(2)
    p_zone = c1.selectbox('Zone', sorted(df['zone_name'].unique()))
    p_category = c2.selectbox('Restaurant Type', sorted(df['category_group'].unique()))

    group = df_ml[(df_ml['zone_name'] == p_zone) & (df_ml['category_group'] == p_category)]
    predicted_high = (group['Predicted'] == 'High Rating').mean()
    actual_high = (group['Situation'] == 'High Rating').mean()
    result = 'High Rating' if predicted_high >= 0.5 else 'Low Rating'

    r1, r2, r3, r4 = st.columns(4)
    r1.metric('Prediction', result)
    r2.metric('Predicted High', f"{predicted_high * 100:.0f}%")
    r3.metric('Actually High', f"{actual_high * 100:.0f}%")
    r4.metric('Rated Restaurants', len(group))

    if len(group) < 20:
        st.warning('There are few rated restaurants of this type in this zone, so this prediction is less reliable.')

# ---------------- Insights ----------------
with tab4:
    st.header('Key Insights')
    st.caption('Based on all data, not affected by the filters.')

    st.subheader('Overview')
    st.markdown("""
1. Riyadh has 19,355 restaurants in the dataset. Among the 7,946 rated ones, the average rating is 7.54 out of 10, and 41% of all restaurants belong to chains.
2. Most restaurants are in the East, North, and Central zones, while the West and South have fewer restaurants.
3. Coffee & Café is the largest category (about 25% of restaurants), followed by Desserts & Bakery and Fast Food.
4. Price has little effect on rating: median ratings range only from 7.3 to 7.8, and cheap restaurants are rated almost as high as expensive ones.
""")

    st.subheader('Machine Learning')
    st.markdown("""
5. The model correctly classifies 71% of restaurants, compared to 53% if we simply guessed "High Rating" for every restaurant. It identifies low-rated restaurants (78%) better than high-rated ones (65%).
6. Number of likes is by far the most important factor in predicting rating, followed by number of branches and the Desserts & Bakery category.
7. The median rating rises from 7.1 to 8.4 as likes increase, and ratings become more consistent. Popularity does not guarantee quality, but it reduces the risk of a low rating.
8. The North has the highest average rating (7.64) and the South the lowest (7.32). The South also has the lowest share of chains, and it is the only zone where Fast Food is the second most common category. However, differences between zones are small, so location matters less than popularity.
""")

    st.subheader('Prediction')
    st.markdown("""
9. Desserts & Bakery and Food Trucks are predicted to be highly rated in every zone, while Fast Food, Middle Eastern, and Pizza & Italian are predicted to be low-rated in every zone. The type of restaurant matters more than its zone.
""")

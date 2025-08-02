import streamlit as st
import pandas as pd
import joblib

# Load model and feature order
model = joblib.load('bigmart_sales_model1.pkl')
feature_order = joblib.load('feature_order1.pkl')  # Make sure you saved this during training

# Title
st.title("🛒 Big Mart Sales Prediction")
st.markdown("Enter product and outlet details to predict sales.")

# User inputs
item_weight = st.number_input("Item Weight (kg)", min_value=0.0, max_value=25.0, step=0.1)
item_fat_content = st.selectbox("Item Fat Content", ['Low Fat', 'Regular'])
item_visibility = st.slider("Item Visibility", min_value=0.0, max_value=0.3, step=0.01)
item_type_combined = st.selectbox("Item Type", ['Food', 'Drinks', 'Non-Consumable'])
item_mrp = st.number_input("Item MRP", min_value=0.0, max_value=300.0, step=1.0)
outlet_identifier = st.selectbox("Outlet Identifier", ['OUT010', 'OUT013', 'OUT017', 'OUT018', 'OUT019', 'OUT027', 'OUT035', 'OUT045', 'OUT046', 'OUT049'])
outlet_establishment_year = st.selectbox("Outlet Establishment Year", [1985, 1987, 1997, 1998, 1999, 2002, 2004, 2007, 2009])
outlet_size = st.selectbox("Outlet Size", ['Small', 'Medium', 'High'])
outlet_location_type = st.selectbox("Outlet Location Type", ['Tier 1', 'Tier 2', 'Tier 3'])
outlet_type = st.selectbox("Outlet Type", ['Grocery Store', 'Supermarket Type1', 'Supermarket Type2', 'Supermarket Type3'])

# Create input DataFrame
input_dict = {
    'Item_Weight': item_weight,
    'Item_Fat_Content': item_fat_content,
    'Item_Visibility': item_visibility,
    'Item_Type_Combined': item_type_combined,
    'Item_MRP': item_mrp,
    'Outlet_Identifier': outlet_identifier,
    'Outlet_Establishment_Year': outlet_establishment_year,
    'Outlet_Size': outlet_size,
    'Outlet_Location_Type': outlet_location_type,
    'Outlet_Type': outlet_type
}

input_df = pd.DataFrame([input_dict])

# Preprocess (label encoding same as training)
# Use same maps you used in training
input_df['Item_Fat_Content'] = input_df['Item_Fat_Content'].replace({'Low Fat': 0, 'Regular': 1})
input_df['Item_Type_Combined'] = input_df['Item_Type_Combined'].replace({'Food': 0, 'Drinks': 1, 'Non-Consumable': 2})
input_df['Outlet_Identifier'] = input_df['Outlet_Identifier'].replace({
    'OUT010': 0, 'OUT013': 1, 'OUT017': 2, 'OUT018': 3, 'OUT019': 4,
    'OUT027': 5, 'OUT035': 6, 'OUT045': 7, 'OUT046': 8, 'OUT049': 9
})
input_df['Outlet_Size'] = input_df['Outlet_Size'].replace({'Small': 0, 'Medium': 1, 'High': 2})
input_df['Outlet_Location_Type'] = input_df['Outlet_Location_Type'].replace({'Tier 1': 0, 'Tier 2': 1, 'Tier 3': 2})
input_df['Outlet_Type'] = input_df['Outlet_Type'].replace({
    'Grocery Store': 0,
    'Supermarket Type1': 1,
    'Supermarket Type2': 2,
    'Supermarket Type3': 3
})

# Reorder columns as per model training
input_df = input_df[feature_order]

# Predict button
if st.button("Predict Sales"):
    prediction = model.predict(input_df)[0]
    st.success(f"💰 Predicted Sales: ₹{prediction:.2f}")
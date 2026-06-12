import streamlit as st
import joblib
import numpy as np

# Load the best model
model = joblib.load('XGBClassifier_model.pkl')
scaler = joblib.load('scaler.pkl')
PowerTransformers = joblib.load('PowerTransformers.pkl')

Class_map = {0 : 'BARBUNYA', 1: 'BOMBAY', 2: 'CALI', 3: 'DERMASON', 4: 'HOROZ', 5: 'SEKER', 6: 'SIRA'}

image_url = "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQJf2w62ySxXyloK34VtS8PrHxnKUUN9qfhww&s"

def prepare_input(p_area, p_perimeter, p_majoraxislength, p_minoraxislength, 
                  p_aspectration, p_eccentricity, p_convexarea, p_equivdiameter, 
                  p_extent, p_solidity, p_roundness, p_compactness, 
                  p_shapefactor1, p_shapefactor2, p_shapefactor3, p_shapefactor4):
    
    area = PowerTransformers['Area'].transform([[p_area]])[0][0]
    perimeter = PowerTransformers['Perimeter'].transform([[p_perimeter]])[0][0]
    majoraxislength = PowerTransformers['Majoraxislength'].transform([[p_majoraxislength]])[0][0]
    minoraxislength = PowerTransformers['Minoraxislength'].transform([[p_minoraxislength]])[0][0]
    aspectration = PowerTransformers['Aspectration'].transform([[p_aspectration]])[0][0]
    eccentricity = PowerTransformers['Eccentricity'].transform([[p_eccentricity]])[0][0]
    convexarea = PowerTransformers['Convexarea'].transform([[p_convexarea]])[0][0]
    equivdiameter = PowerTransformers['Equivdiameter'].transform([[p_equivdiameter]])[0][0]
    extent = PowerTransformers['Extent'].transform([[p_extent]])[0][0]
    solidity = PowerTransformers['Solidity'].transform([[p_solidity]])[0][0]
    roundness = PowerTransformers['Roundness'].transform([[p_roundness]])[0][0]
    shapefactor1 = PowerTransformers['Shapefactor1'].transform([[p_shapefactor1]])[0][0]
    shapefactor4 = PowerTransformers['Shapefactor4'].transform([[p_shapefactor4]])[0][0]

    input_data = np.array([[area, perimeter, majoraxislength, minoraxislength, 
                            aspectration, eccentricity, convexarea, equivdiameter, 
                            extent, solidity, roundness, p_compactness, 
                            shapefactor1, p_shapefactor2, p_shapefactor3, shapefactor4]])
    input_data_scaled = scaler.transform(input_data)
    return input_data_scaled

def main():
    st.title("Dry Beans Classification", text_alignment="center")
    st.markdown(
        f'<img src="{image_url}" style="width:800px; height:350px; object-fit:cover;">',
        unsafe_allow_html=True
    )

    with st.form("input_form"):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            area = st.number_input('Area (A):', min_value=20000, max_value=250000, value=30000, step=1)
            perimeter = st.number_input('Perimeter (P):', min_value=500.0, max_value=1950.0, value=600.0, step=0.01)
            majoraxislength = st.number_input('Major Axis Length (L):', min_value=183.0, max_value=738.0, value=300.0, step=0.01)
            minoraxislength = st.number_input('Minor Axis Length (l):', min_value=136.0, max_value=450.0, value=200.0, step=0.01)
        with col2:
            aspectration = st.number_input('Aspect Ratio (K):', min_value=1.0, max_value=2.4, value=1.5, step=0.01)
            eccentricity = st.number_input('Eccentricity (Ec):', min_value=0.2, max_value=0.9, value=0.5, step=0.001)
            convexarea = st.number_input('Convex Area (C):', min_value=20000, max_value=260000, value=30000, step=1)
            equivdiameter = st.number_input('Equiv. Diameter (Ed):', min_value=160.0, max_value=570.0, value=300.0, step=0.01)
        with col3:
            extent = st.number_input('Extent (Ex):', min_value=0.5, max_value=0.85, value=0.6, step=0.001)
            solidity = st.number_input('Solidity (S):', min_value=0.900, max_value=0.999, value=0.95, step=0.001)
            roundness = st.number_input('Roundness (R):', min_value=0.55, max_value=0.99, value=0.8, step=0.001)
            compactness = st.number_input('Compactness (CO):', min_value=0.64, max_value=0.98, value=0.8, step=0.001)
        with col4:
            shapefactor1 = st.number_input('ShapeFactor1 (SF1):', min_value=0.0027, max_value=0.0097, value=0.004, step=0.0001)
            shapefactor2 = st.number_input('ShapeFactor2 (SF2):', min_value=0.0005, max_value=0.0038, value=0.002, step=0.0001)
            shapefactor3 = st.number_input('ShapeFactor3 (SF3):', min_value=0.4, max_value=0.97, value=0.5, step=0.0001)
            shapefactor4 = st.number_input('ShapeFactor4 (SF4):', min_value=0.94, max_value=0.9999, value=0.95, step=0.0001)
        lcol1, lcol2, lcol3 = st.columns([2, 1, 2])
        with lcol2:
            submitted = st.form_submit_button("Predict")
    if submitted:
        input_data_scaled = prepare_input(area, perimeter, majoraxislength, minoraxislength,
                                            aspectration, eccentricity, convexarea, equivdiameter, 
                                            extent, solidity, roundness, compactness,
                                            shapefactor1, shapefactor2, shapefactor3, shapefactor4)
        predicted_class = model.predict(input_data_scaled)[0]
        st.success(f"Predicted Bean Type: {Class_map[predicted_class]}")

if __name__ == "__main__":
    main()

import streamlit as st
import requests

API_URL = 'http://127.0.0.1:8000/predict-failure'

st.set_page_config(
    page_title = "Predictive Maintainence Dashboard",
    page_icon="⚙️",
    layout = "centered"
)

st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
        color: #f1f5f9;
    }
    div[data-testid="stBlock"] {
        padding: 1rem;
        background-color: #1e293b;
        border-radius: 15px;
        border: 1px solid #334155;
    }
    h1, h2, h3 {
        color: #818cf8 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Predictive Maintenance Dashboard")
st.write("AI-powered machine failure forecasting tool. Provide telemetry metrics below to diagnose system health.")
st.write("---")

st.subheader("Telemetry Input Data")
col1, col2 = st.columns(2)

with col1:
    type_val = st.selectbox(
        "Product Quality Type",
        options= ["L", "M", "H"],
        help = "L -> Low, M -> Medium, H -> High Variant"
    )

    air_temp = st.number_input(
        "Air Temperature (Kelvin)",
        min_value = 273.0,
        max_value = 373.0,
        value = 300.0,
        step = 0.1,
        help = "Allowed range is 273K - 373K"
    )

    process_temp = st.number_input(
        "Process Temperature (Kelvin)", 
        min_value=273.0, 
        max_value=373.0, 
        value=310.0, 
        step=0.1,
        help="Allowed range is 273K - 373K"
    )

    with col2:
        rotational_speed = st.number_input(
        "Rotational Speed (RPM)", 
        min_value=0, 
        value=1500, 
        step=10,
        help="Enter rotation rate of the spindle"
    )
        
        torque = st.number_input(
        "Torque (Nm)", 
        min_value=0.0, 
        value=40.0, 
        step=0.1,
        help="Force value in Newton-meters[cite: 5]"
    )

        tool_wear = st.number_input(
        "Tool Wear (Minutes)", 
        min_value=0, 
        value=120, 
        step=1,
        help="Accumulated processing minutes[cite: 5]"
    )
        
st.write("")
if st.button("Analyze System Status", use_container_width=True):
    # Construct exact payload that the FastAPI Pydantic model expects
    payload = {
        "Type": type_val,
        "Air_temperature": air_temp,
        "Process_temperature": process_temp,
        "Rotational_speed": rotational_speed,
        "Torque": torque,
        "Tool_wear": tool_wear
    }

    with st.spinner("Analyzing machine metrics... Please wait."):
        try:
            response = requests.post(API_URL, json = payload)

            if response.status_code==200:
                result = response.json()
                prediction = result["failure_prediction"]

                st.write("---")
                st.subheader("Diagnostic Results")

                if prediction == 1:
                    st.error("**CRITICAL WARNING: Machine Failure Imminent!**")
                    st.write("The telemetry signals suggest a high chance of breakdown. Please halt operations and perform safety maintenance immediately.")
                else:
                    st.success("**SYSTEM HEALTHY: Components Operating Nominally**")
                    st.write("No issues detected! The machine parameters are currently within safe limits.")
            else:
                st.error(f"Error from API Server: {response.status_code} - {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("**Backend Server Offline!** Make sure your FastAPI app is running on http://127.0.0.1:8000")          
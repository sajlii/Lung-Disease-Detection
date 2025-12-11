import pickle
import streamlit as st
import numpy as np
import pyparsing
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image 
import tensorflow
from tensorflow.keras.models import load_model
import tensorflow as tf
from tempfile import NamedTemporaryFile
from tensorflow.keras.preprocessing import image 
from streamlit_option_menu import option_menu
import cv2

# Page configuration with custom styling
st.set_page_config(
    page_title='Lung Cancer Detection System',
    page_icon='🫁',
    layout='wide',
    initial_sidebar_state='expanded'
)

# Custom CSS for beautiful UI
st.markdown("""
<style>
/* Import Google Fonts */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global Styling */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main container styling */
.main {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 2rem 0;
}

/* Custom header styling */
.custom-header {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 15px;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
    border: 1px solid rgba(255, 255, 255, 0.18);
}

.custom-header h1 {
    color: white;
    font-size: 3rem;
    font-weight: 700;
    margin: 0;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
}

.custom-header p {
    color: rgba(255, 255, 255, 0.9);
    font-size: 1.2rem;
    margin-top: 1rem;
    font-weight: 300;
}

/* Card styling */
.info-card {
    background: rgba(255, 255, 255, 0.95);
    padding: 2rem;
    border-radius: 20px;
    margin: 1rem 0;
    box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
    border: 1px solid rgba(255, 255, 255, 0.18);
    backdrop-filter: blur(4px);
}

.stat-card {
    background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
    padding: 1.5rem;
    border-radius: 15px;
    text-align: center;
    margin: 1rem 0;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
}

.stat-number {
    font-size: 2.5rem;
    font-weight: 700;
    color: #d73527;
    margin: 0;
}

.stat-label {
    font-size: 1rem;
    color: #666;
    margin-top: 0.5rem;
}

/* Cause cards */
.cause-card {
    background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
    padding: 1.5rem;
    border-radius: 15px;
    margin: 1rem 0;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
}

.cause-icon {
    font-size: 3rem;
    text-align: center;
    margin-bottom: 1rem;
}

/* Prediction card */
.prediction-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 20px;
    margin: 2rem 0;
    box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
}

/* Success/Warning/Error styling */
.success-box {
    background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
    padding: 1rem;
    border-radius: 10px;
    border-left: 5px solid #28a745;
}

.warning-box {
    background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
    padding: 1rem;
    border-radius: 10px;
    border-left: 5px solid #ffc107;
}

.error-box {
    background: linear-gradient(135deg, #ffeef8 0%, #ffe0e6 100%);
    padding: 1rem;
    border-radius: 10px;
    border-left: 5px solid #dc3545;
}

/* Button styling */
.stButton > button {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 25px;
    padding: 0.75rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
}

/* Sidebar styling */
.css-1d391kg {
    background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
}

/* Input field styling */
.stTextInput > div > div > input {
    border-radius: 10px;
    border: 2px solid #e0e4e7;
    padding: 0.75rem;
    font-size: 1rem;
}

.stTextInput > div > div > input:focus {
    border-color: #667eea;
    box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
}

/* Upload area styling */
.uploadedFile {
    background: rgba(255, 255, 255, 0.9);
    border-radius: 15px;
    padding: 1rem;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
}

/* Metric styling */
.metric-container {
    background: linear-gradient(135deg, #ffeef8 0%, #e6f3ff 100%);
    padding: 1rem;
    border-radius: 10px;
    text-align: center;
    margin: 0.5rem 0;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.stDeployButton {visibility: hidden;}

/* Progress bar styling */
.stProgress .st-bo {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
}
</style>
""", unsafe_allow_html=True)

# Loading models
@st.cache_resource
def load_cancer_model():
    return pickle.load(open('models/final_model.sav', 'rb'))

cancer_model = load_cancer_model()

# Load CNN model
@st.cache_resource
def load_cnn_model():
    return load_model('models/keras_model.h5')

cnn_model = load_cnn_model()

# Define class labels for CNN model
class_labels = {
    0: 'Covid-19',
    1: 'Normal', 
    2: 'Viral Pneumonia',
    3: 'Bacterial Pneumonia'
}

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem; margin-bottom: 2rem;">
        <h1 style="color: white; font-size: 1.5rem; font-weight: 700;">🫁 Lung Health AI</h1>
        <p style="color: rgba(255,255,255,0.8); font-size: 0.9rem;">Advanced Medical Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    selection = option_menu(
        'Navigation Menu',
        ['🏠 Home', '🔬 Risk Assessment', '🖼️ Image Analysis'],
        icons=['house', 'activity', 'camera'],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "0!important", "background-color": "transparent"},
            "icon": {"color": "white", "font-size": "18px"}, 
            "nav-link": {
                "font-size": "16px", 
                "text-align": "left", 
                "margin": "0px", 
                "padding": "10px",
                "color": "white",
                "background-color": "transparent"
            },
            "nav-link-selected": {
                "background-color": "rgba(255,255,255,0.2)",
                "border-radius": "10px"
            },
        }
    )

# Home/Introduction page
if selection == '🏠 Home':
    # Main header with hero section
    st.markdown("""
    <div class="custom-header">
        <h1>🫁 Lung Cancer Detection System</h1>
        <p>Revolutionizing early detection through artificial intelligence and medical expertise</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Hero content section
    st.markdown("""
    <div style="text-align: center; padding: 3rem 1rem; background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%); border-radius: 20px; margin: 2rem 0;">
        <h2 style="color: #333; font-weight: 600; margin-bottom: 1rem;">Understanding Lung Cancer Beyond Smoking</h2>
        <p style="color: #666; font-size: 1.2rem; line-height: 1.8; max-width: 800px; margin: 0 auto;">
            While smoking remains a significant risk factor, emerging research reveals that <strong>over 52% of lung cancer patients in India have never smoked</strong>. 
            Environmental pollution, genetic predisposition, and occupational hazards play crucial roles in disease development.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Main content sections with elegant spacing
    st.markdown("## 🌬️ The Hidden Truth About Lung Cancer")
    
    st.markdown("""
    <div style="background: rgba(255, 255, 255, 0.9); padding: 2rem; border-radius: 15px; margin: 1.5rem 0; border-left: 5px solid #667eea;">
        <p style="color: #444; font-size: 1.1rem; line-height: 1.7; margin: 0;">
            The traditional narrative linking lung cancer exclusively to smoking is being challenged by compelling evidence from medical institutions worldwide. 
            In India, the Tata Memorial Hospital's groundbreaking 2012 study revealed that <strong>52.1% of lung cancer patients had no history of smoking</strong>, 
            contrasting sharply with global averages of 10% in the US and 32.5% in Singapore.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background: rgba(255, 255, 255, 0.9); padding: 2rem; border-radius: 15px; margin: 1.5rem 0; border-left: 5px solid #28a745;">
        <p style="color: #444; font-size: 1.1rem; line-height: 1.7; margin: 0;">
            The gender disparity is particularly striking: <strong>88% of female lung cancer patients were non-smokers</strong> compared to 41.8% of males. 
            This pattern suggests that environmental and genetic factors play a more significant role than previously understood, 
            especially in developing countries with high pollution levels and occupational hazard exposure.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Major causes section
    st.markdown("## 🏭 Primary Risk Factors in Modern Times")
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(255, 236, 210, 0.8) 0%, rgba(252, 182, 159, 0.8) 100%); padding: 2rem; border-radius: 15px; margin: 1.5rem 0;">
        <h3 style="color: #d73527; margin-top: 0;">Air Pollution: The Silent Killer</h3>
        <p style="color: #666; line-height: 1.7;">
            The World Health Organization's International Agency for Research on Cancer officially classified outdoor air pollution as carcinogenic to humans in 2013. 
            Particulate matter (PM2.5 and PM10) from vehicle emissions, industrial activities, and construction dust creates a toxic environment that 
            significantly increases lung cancer risk, particularly in urban areas of developing nations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(168, 237, 234, 0.8) 0%, rgba(254, 214, 227, 0.8) 100%); padding: 2rem; border-radius: 15px; margin: 1.5rem 0;">
        <h3 style="color: #667eea; margin-top: 0;">Indoor Air Quality Crisis</h3>
        <p style="color: #666; line-height: 1.7;">
            Traditional cooking methods using solid fuels like wood, coal, and biomass create hazardous indoor air pollution. 
            Women, who spend more time in kitchens, face prolonged exposure to carcinogenic smoke and particulates. 
            This explains the high incidence of lung cancer among non-smoking women in rural and semi-urban areas.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(255, 239, 248, 0.8) 0%, rgba(230, 243, 255, 0.8) 100%); padding: 2rem; border-radius: 15px; margin: 1.5rem 0;">
        <h3 style="color: #764ba2; margin-top: 0;">Occupational and Genetic Factors</h3>
        <p style="color: #666; line-height: 1.7;">
            Industrial workers face exposure to asbestos, heavy metals, and chemical vapors that dramatically increase cancer risk. 
            Additionally, genetic predisposition plays a crucial role, with certain populations showing higher susceptibility to 
            environmental carcinogens due to variations in DNA repair mechanisms and metabolic pathways.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Regional insights
    st.markdown("## 🇮🇳 The Indian Context")
    
    st.markdown("""
    <div style="background: rgba(255, 255, 255, 0.95); padding: 2rem; border-radius: 15px; margin: 1.5rem 0; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);">
        <p style="color: #444; font-size: 1.1rem; line-height: 1.8; margin-bottom: 1.5rem;">
            Recent research from AIIMS Bhubaneswar (2017) studying eastern India found that <strong>48% of lung cancer patients had no exposure to active or passive smoking</strong>. 
            The study revealed that 89% of women patients had never smoked, while the figure for men was 28%.
        </p>
        <p style="color: #444; font-size: 1.1rem; line-height: 1.8; margin: 0;">
            This alarming trend extends beyond Delhi's notorious air quality issues. Rural areas face unique challenges from agricultural burning, 
            indoor cooking smoke, and occupational hazards in mining and manufacturing sectors. The need for comprehensive screening 
            and risk assessment has never been more critical.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # AI solution section
    st.markdown("## 🤖 How AI is Transforming Early Detection")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 15px; color: white; height: 100%;">
            <h3 style="color: white; margin-top: 0;">🔬 Risk Assessment Engine</h3>
            <p style="color: rgba(255,255,255,0.9); line-height: 1.6;">
                Our machine learning algorithm analyzes 17 key health and lifestyle parameters to assess lung cancer risk. 
                Trained on comprehensive datasets, it identifies patterns invisible to traditional screening methods, 
                providing personalized risk stratification for early intervention.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #28a745 0%, #20c997 100%); padding: 2rem; border-radius: 15px; color: white; height: 100%;">
            <h3 style="color: white; margin-top: 0;">🖼️ Medical Image Analysis</h3>
            <p style="color: rgba(255,255,255,0.9); line-height: 1.6;">
                Advanced convolutional neural networks analyze chest X-rays and CT scans to detect COVID-19, pneumonia, 
                and other lung conditions. Our ResNet50-based model achieves 77.5% accuracy, supporting radiologists 
                in faster, more accurate diagnosis.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Call to action
    st.markdown("""
    <div style="text-align: center; background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%); 
         padding: 3rem 2rem; border-radius: 20px; margin: 3rem 0 2rem 0;">
        <h2 style="color: #333; margin-bottom: 1rem;">Take Control of Your Lung Health Today</h2>
        <p style="color: #666; font-size: 1.1rem; line-height: 1.7; max-width: 600px; margin: 0 auto 2rem auto;">
            Early detection saves lives. Whether you're a smoker or non-smoker, urban dweller or rural resident, 
            our AI-powered tools provide valuable insights into your lung health status.
        </p>
        <div style="display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; margin-top: 2rem;">
            <div style="text-align: center;">
                <div style="font-size: 3rem; margin-bottom: 0.5rem;">📋</div>
                <h4 style="color: #667eea; margin: 0;">Risk Assessment</h4>
                <p style="color: #666; margin: 0.5rem 0 0 0; font-size: 0.9rem;">Comprehensive health analysis</p>
            </div>
            <div style="text-align: center;">
                <div style="font-size: 3rem; margin-bottom: 0.5rem;">🖼️</div>
                <h4 style="color: #667eea; margin: 0;">Image Analysis</h4>
                <p style="color: #666; margin: 0.5rem 0 0 0; font-size: 0.9rem;">AI-powered scan interpretation</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Risk Assessment page
elif selection == '🔬 Risk Assessment':
    st.markdown("""
    <div class="custom-header">
        <h1>🔬 Lung Cancer Risk Assessment</h1>
        <p>AI-powered analysis based on lifestyle and health factors</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load test data for quick testing
    testx = pd.read_csv("datasets/testx.csv", index_col=0)
    testy = pd.read_csv("datasets/testy.csv", index_col=0)
    testx.reset_index(drop=True, inplace=True)
    testy.reset_index(drop=True, inplace=True)
    concate_data = pd.concat([testx, testy], axis=1)

    st.markdown("### 🎯 Quick Test with Sample Data")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        idn = st.slider('Select sample from test dataset', 0, 200, 25, help="Choose a sample patient from our test dataset")
    with col2:
        if st.button('🔄 Load Sample Data', help="Load the selected sample data into the form"):
            st.success(f"Sample {idn} loaded!")

    # Get values from selected sample
    sample_data = concate_data.iloc[idn]
    
    st.markdown("### 📋 Patient Information")
    
    # Input form with better styling
    with st.form("risk_assessment_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            Age = st.number_input('Age', min_value=1, max_value=120, value=int(sample_data[0]), help="Patient's age in years")
            Gender = st.selectbox('Gender', [1, 2], index=int(sample_data[1])-1, format_func=lambda x: "Male" if x==1 else "Female")
            AirPollution = st.selectbox('Air Pollution Exposure', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[2])-1, 
                                      format_func=lambda x: f"Level {x}")
            Alcoholuse = st.selectbox('Alcohol Use', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[3])-1,
                                    format_func=lambda x: f"Level {x}")
            BalancedDiet = st.selectbox('Balanced Diet', [1, 2, 3, 4, 5, 6, 7], index=int(sample_data[4])-1,
                                      format_func=lambda x: f"Level {x}")
            Obesity = st.selectbox('Obesity Level', [1, 2, 3, 4, 5, 6, 7], index=int(sample_data[5])-1,
                                 format_func=lambda x: f"Level {x}")

        with col2:
            Smoking = st.selectbox('Smoking', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[6])-1,
                                 format_func=lambda x: f"Level {x}")
            PassiveSmoker = st.selectbox('Passive Smoker', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[7])-1,
                                       format_func=lambda x: f"Level {x}")
            Fatigue = st.selectbox('Fatigue', [1, 2, 3, 4, 5, 6, 7, 8, 9], index=int(sample_data[8])-1,
                                 format_func=lambda x: f"Level {x}")
            WeightLoss = st.selectbox('Weight Loss', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[9])-1,
                                    format_func=lambda x: f"Level {x}")
            ShortnessofBreath = st.selectbox('Shortness of Breath', [1, 2, 3, 4, 5, 6, 7, 8, 9], index=int(sample_data[10])-1,
                                           format_func=lambda x: f"Level {x}")
            Wheezing = st.selectbox('Wheezing', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[11])-1,
                                  format_func=lambda x: f"Level {x}")

        with col3:
            SwallowingDifficulty = st.selectbox('Swallowing Difficulty', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[12])-1,
                                              format_func=lambda x: f"Level {x}")
            ClubbingofFingerNails = st.selectbox('Clubbing of Finger Nails', [1, 2, 3, 4, 5, 6, 7, 8, 9], index=int(sample_data[13])-1,
                                               format_func=lambda x: f"Level {x}")
            FrequentCold = st.selectbox('Frequent Cold', [1, 2, 3, 4, 5, 6, 7], index=int(sample_data[14])-1,
                                      format_func=lambda x: f"Level {x}")
            DryCough = st.selectbox('Dry Cough', [1, 2, 3, 4, 5, 6, 7, 8], index=int(sample_data[15])-1,
                                  format_func=lambda x: f"Level {x}")
            Snoring = st.selectbox('Snoring', [1, 2, 3, 4, 5, 6, 7], index=int(sample_data[16])-1,
                                 format_func=lambda x: f"Level {x}")

        submitted = st.form_submit_button("🔍 Analyze Risk Level", use_container_width=True)
        
        if submitted:
            with st.spinner('Analyzing patient data...'):
                lung_prediction = cancer_model.predict([[Age, Gender, AirPollution, Alcoholuse, BalancedDiet, 
                                                       Obesity, Smoking, PassiveSmoker, Fatigue, WeightLoss,
                                                       ShortnessofBreath, Wheezing, SwallowingDifficulty,
                                                       ClubbingofFingerNails, FrequentCold, DryCough, Snoring]])                          
                
                st.markdown("### 📊 Risk Assessment Results")
                
                if lung_prediction[0] == 'High':
                    st.markdown("""
                    <div class="error-box">
                        <h3 style="color: #dc3545; margin: 0;">🚨 HIGH RISK</h3>
                        <p style="margin: 0.5rem 0 0 0; color: #666;">The analysis indicates a high risk of lung cancer. Immediate medical consultation is strongly recommended.</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif lung_prediction[0] == 'Medium':
                    st.markdown("""
                    <div class="warning-box">
                        <h3 style="color: #f57c00; margin: 0;">⚠️ MODERATE RISK</h3>
                        <p style="margin: 0.5rem 0 0 0; color: #666;">The analysis shows moderate risk factors. Regular monitoring and lifestyle changes are recommended.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="success-box">
                        <h3 style="color: #28a745; margin: 0;">✅ LOW RISK</h3>
                        <p style="margin: 0.5rem 0 0 0; color: #666;">The analysis indicates low risk based on current factors. Maintain healthy lifestyle habits.</p>
                    </div>
                    """, unsafe_allow_html=True)
                    st.balloons()

                # Recommendations
                st.markdown("### 💡 Recommendations")
                st.markdown("""
                <div class="info-card">
                    <ul style="color: #666;">
                        <li><strong>Consult Healthcare Provider:</strong> Discuss results with a qualified medical professional</li>
                        <li><strong>Regular Screening:</strong> Consider regular health checkups and lung screenings</li>
                        <li><strong>Lifestyle Changes:</strong> Maintain a healthy diet, exercise regularly, and avoid pollutants</li>
                        <li><strong>Environmental Awareness:</strong> Minimize exposure to air pollution and occupational hazards</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)

# Image Analysis page
elif selection == '🖼️ Image Analysis':
    st.markdown("""
    <div class="custom-header">
        <h1>🖼️ Medical Image Analysis</h1>
        <p>AI-powered lung disease detection from chest X-rays and CT scans</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Information about the model
    st.markdown("### 🤖 AI Model Information")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="info-card">
            <h4 style="color: #667eea;">Detection Capabilities</h4>
            <ul style="color: #666;">
                <li>🦠 <strong>COVID-19</strong> - Coronavirus lung infection</li>
                <li>✅ <strong>Normal</strong> - Healthy lung condition</li>
                <li>🫁 <strong>Viral Pneumonia</strong> - Viral lung infection</li>
                <li>🧫 <strong>Bacterial Pneumonia</strong> - Bacterial lung infection</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
            <h4 style="color: #667eea;">Model Performance</h4>
            <ul style="color: #666;">
                <li>📊 <strong>Overall Accuracy:</strong> 80%</li>
                <li>🏗️ <strong>Architecture:</strong> ResNet50-based CNN</li>
                <li>📋 <strong>Training Images:</strong> 10,000+ medical scans</li>
                <li>🎯 <strong>Input Size:</strong> 256x256 pixels</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # File upload section
    st.markdown("### 📤 Upload Medical Image")
    
    uploaded_file = st.file_uploader(
        "Choose a chest X-ray or CT scan image", 
        type=['png', 'jpeg', 'jpg', 'bmp', 'tiff'],
        help="Upload a clear chest X-ray or CT scan for analysis"
    )
    
    if uploaded_file is not None:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Display the uploaded image
            image_display = Image.open(uploaded_file)
            st.image(image_display, caption='Uploaded Medical Image', use_container_width=True)
        
        with col2:
            # File details
            st.markdown("### 📋 File Details")
            file_details = {
                "Filename": uploaded_file.name,
                "File Type": uploaded_file.type,
                "File Size": f"{uploaded_file.size / 1024:.1f} KB"
            }
            
            for key, value in file_details.items():
                st.markdown(f"**{key}:** {value}")
        
        # Analysis button
        # Image Analysis page section with confidence removed
# Replace the analysis button section (around line 450) with this:

if st.button('🔍 Analyze Image', type='primary', use_container_width=True):
    with st.spinner('🤖 AI is analyzing your medical image...'):
        try:
            # Progress bar for better UX
            progress_bar = st.progress(0)
            
            # Preprocess the image
            progress_bar.progress(25)
            img = np.array(image_display)
            img_resized = cv2.resize(img, (256, 256))
            
            # Handle different image formats
            if len(img_resized.shape) == 2:
                img_resized = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
            elif len(img_resized.shape) == 3 and img_resized.shape[2] == 4:
                img_resized = cv2.cvtColor(img_resized, cv2.COLOR_RGBA2RGB)
            
            progress_bar.progress(50)
            
            # Normalize and prepare for model
            img_normalized = img_resized.astype(np.float32) / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)
            
            progress_bar.progress(75)
            
            # Make prediction
            predictions = cnn_model.predict(img_batch)
            predicted_class = np.argmax(predictions[0])
            predicted_condition = class_labels[predicted_class]
            
            progress_bar.progress(100)
            progress_bar.empty()
            
            # Display results WITHOUT confidence
            st.markdown("### 📊 Analysis Results")
            
            # Main prediction card - NO CONFIDENCE SHOWN
            if predicted_condition == 'Normal':
                st.markdown(f"""
                <div class="success-box">
                    <h3 style="color: #28a745; margin: 0;">✅ {predicted_condition}</h3>
                    <p style="margin: 0.5rem 0 0 0; color: #666;">The lungs appear to be healthy based on the AI analysis.</p>
                </div>
                """, unsafe_allow_html=True)
            elif predicted_condition == 'Covid-19':
                st.markdown(f"""
                <div class="error-box">
                    <h3 style="color: #dc3545; margin: 0;">🦠 {predicted_condition}</h3>
                    <p style="margin: 0.5rem 0 0 0; color: #666;">The image shows signs consistent with COVID-19. Please consult a healthcare professional immediately.</p>
                </div>
                """, unsafe_allow_html=True)
            elif 'Pneumonia' in predicted_condition:
                st.markdown(f"""
                <div class="warning-box">
                    <h3 style="color: #f57c00; margin: 0;">🫁 {predicted_condition}</h3>
                    <p style="margin: 0.5rem 0 0 0; color: #666;">The image shows signs of pneumonia. Please consult a healthcare professional for proper diagnosis and treatment.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Recommendations based on result
            st.markdown("### 💡 Next Steps")
            
            if predicted_condition == 'Normal':
                st.markdown("""
                <div class="info-card">
                    <h4 style="color: #28a745;">Healthy Lungs Detected</h4>
                    <ul style="color: #666;">
                        <li><strong>Maintain Health:</strong> Continue with regular health checkups</li>
                        <li><strong>Healthy Lifestyle:</strong> Keep exercising and eating nutritious food</li>
                        <li><strong>Avoid Pollutants:</strong> Minimize exposure to air pollution and smoke</li>
                        <li><strong>Monitor Symptoms:</strong> Consult a doctor if any respiratory symptoms appear</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="info-card">
                    <h4 style="color: #dc3545;">Recommended Actions</h4>
                    <ul style="color: #666;">
                        <li><strong>Immediate Consultation:</strong> Schedule an appointment with a pulmonologist or physician</li>
                        <li><strong>Further Testing:</strong> Additional tests like CT scan or blood work may be needed</li>
                        <li><strong>Share Results:</strong> Bring this analysis to discuss with your healthcare provider</li>
                        <li><strong>Monitor Symptoms:</strong> Keep track of any breathing difficulties, fever, or chest pain</li>
                        <li><strong>Isolation (if COVID-19):</strong> Follow local health guidelines for isolation and testing</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            # Medical disclaimer
            st.markdown("### ⚠️ Important Medical Disclaimer")
            st.markdown("""
            <div class="info-card" style="border-left: 4px solid #dc3545;">
                <h4 style="color: #dc3545;">This tool is for educational and research purposes only</h4>
                <ul style="color: #666;">
                    <li><strong>Not a substitute:</strong> Results should NOT replace professional medical diagnosis</li>
                    <li><strong>Consult professionals:</strong> Always seek advice from qualified healthcare providers</li>
                    <li><strong>AI limitations:</strong> The model may not be 100% accurate and should be used as a supplementary tool only</li>
                    <li><strong>Emergency cases:</strong> If you have severe symptoms, seek immediate medical attention</li>
                    <li><strong>Second opinion:</strong> Consider getting multiple medical opinions for any concerning findings</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.markdown(f"""
            <div class="error-box">
                <h3 style="color: #dc3545; margin: 0;">❌ Processing Error</h3>
                <p style="margin: 0.5rem 0 0 0; color: #666;">Error: {str(e)}</p>
                <p style="margin: 0.5rem 0 0 0; color: #666;">Please try uploading a different image format or ensure the image is a valid medical scan.</p>
            </div>
            """, unsafe_allow_html=True)
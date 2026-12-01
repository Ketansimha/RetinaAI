import streamlit as st


def apply_custom_styles():

    st.markdown(
        """
        <style>

        /* Main application layout */

        .block-container {
            max-width: 1550px;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
        }

        /* Typography */

        h1 {
            font-weight: 750 !important;
            letter-spacing: -0.7px;
            color: #102B40;
        }

        h2, h3 {
            font-weight: 650 !important;
            color: #123E51;
        }

        /* Sidebar */

        [data-testid="stSidebar"] {
            background: #102B40;
            border-right: 1px solid #29465B;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label {
            color: #E2E8F0 !important;
        }

        [data-testid="stSidebar"] hr {
            border-color: #385367;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 5px;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            padding: 9px 10px;
            border-radius: 8px;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: #24475B;
        }

        [data-testid="stSidebar"] button {
            background: #1D3B4E;
            color: #FFFFFF;
            border: 1px solid #456578;
        }
            /* Sidebar alert visibility */

        [data-testid="stSidebar"] [data-testid="stAlert"] p {
            color: #065F46 !important;
            font-weight: 600;
        }

        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #CBD5E1 !important;
        }
        /* Metric cards */

        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #DCE5ED;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(16, 43, 64, 0.04);
        }

        [data-testid="stMetricLabel"] {
            font-weight: 600;
        }

        [data-testid="stMetricValue"] {
            font-weight: 650;
        }

        [data-testid="stMetricValue"] > div {
            white-space: normal !important;
            overflow-wrap: anywhere;
            font-size: clamp(1.2rem, 2vw, 1.9rem);
        }

        /* Hero section */

        .hero-section {
            background: linear-gradient(
                120deg, #102B40, #18566A
            );
            color: white;
            padding: 40px;
            border-radius: 18px;
            margin-bottom: 25px;
        }

        .hero-section h1 {
            color: white !important;
            font-size: 36px;
            margin-bottom: 12px;
        }

        .hero-section p {
            color: #D0E7ED;
            font-size: 16px;
            line-height: 1.7;
        }

        .section-label {
            color: #99F6E4;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 2px;
            text-transform: uppercase;
        }

        /* Research disclaimer */

        .research-notice {
            background: #FFF7ED;
            border: 1px solid #FED7AA;
            border-left: 4px solid #EA580C;
            border-radius: 10px;
            padding: 16px 18px;
            color: #9A3412;
            margin: 15px 0;
            line-height: 1.6;
        }

        /* Prediction card */

        .prediction-card {
            background: #FFFFFF;
            border: 1px solid #DCE5ED;
            border-left: 5px solid #0D9488;
            border-radius: 12px;
            padding: 22px;
            margin-bottom: 12px;
        }

        .prediction-label {
            color: #64748B;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 8px;
        }

        .prediction-class {
            color: #102B40;
            font-size: 25px;
            font-weight: 700;
            line-height: 1.35;
            overflow-wrap: anywhere;
        }

        /* Buttons */

        .stButton > button,
        .stDownloadButton > button {
            border-radius: 9px;
            font-weight: 600;
            min-height: 44px;
        }

        /* Image display */

        [data-testid="stImage"] img {
            border-radius: 9px;
        }

        /* Data tables */

        [data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }

        /* Responsive layout */

        @media (max-width: 768px) {

            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }

            .hero-section {
                padding: 22px;
            }

            .hero-section h1 {
                font-size: 26px;
            }

            .prediction-class {
                font-size: 20px;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )


def research_notice():

    st.markdown(
        """
        <div class="research-notice">
            <strong>Research Use Only</strong><br>
            This application is an experimental research
            demonstration. It is not clinically validated
            and must not be used for medical diagnosis,
            screening or treatment decisions.
        </div>
        """,
        unsafe_allow_html=True
    )


def prediction_card(label, value):

    from html import escape

    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="prediction-label">
                {escape(str(label))}
            </div>
            <div class="prediction-class">
                {escape(str(value))}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
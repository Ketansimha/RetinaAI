import sys
import hashlib

from pathlib import Path

# --------------------------------------------------
# 1. Project path configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


import io

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from PIL import Image

from app.styles import (
    apply_custom_styles,
    research_notice,
    prediction_card
)

from src.model_registry import (
    ModelManager,
    DEFAULT_MODEL,
    CLASS_MAPPING
)

from src.inference import (
    RetinalInferenceEngine,
    validate_image
)

from src.explainability import (
    RetinalExplainabilityEngine
)

from src.gradcam import create_heatmap_overlay
from app.reports import generate_research_report
from app.dashboard import (
    show_model_comparison,
    show_research_dashboard
)

# --------------------------------------------------
# 2. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="RetinaAI | Retinal Disease Classification",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_styles()


# --------------------------------------------------
# 3. Initialize shared backend
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def initialize_backend():

    manager = ModelManager()

    inference_engine = RetinalInferenceEngine(
        manager=manager
    )

    explanation_engine = RetinalExplainabilityEngine(
        manager=manager
    )

    return (
        manager,
        inference_engine,
        explanation_engine
    )


try:

    manager, inference_engine, explanation_engine = (
        initialize_backend()
    )

except Exception as error:

    st.error(
        "Application backend initialization failed."
    )

    st.code(str(error))

    st.stop()


AVAILABLE_MODELS = manager.available_models()

if not AVAILABLE_MODELS:

    st.error(
        "No verified inference checkpoints were found."
    )

    st.stop()


# --------------------------------------------------
# 4. Research artifact paths
# --------------------------------------------------

EXTERNAL_ROOT = (
    PROJECT_ROOT
    / "backups"
    / "phase10_restored"
    / "external_validation"
)

REFERENCE_ROOT = (
    EXTERNAL_ROOT / "internal_reference"
)


# --------------------------------------------------
# 5. Utility functions
# --------------------------------------------------

def image_to_png(image_array):

    buffer = io.BytesIO()

    Image.fromarray(
        image_array
    ).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def calculate_input_hash(data):

    return hashlib.sha256(
        data
    ).hexdigest()


def clear_analysis():

    for key in [
        "prediction_result",
        "prediction_key",
        "explanation_result",
        "explanation_key"
    ]:

        st.session_state.pop(
            key,
            None
        )


def load_research_metrics(experiment):

    external_path = (
        EXTERNAL_ROOT
        / "results"
        / "performance_metrics"
        / "external_primary_model_comparison.csv"
    )

    reference_path = (
        REFERENCE_ROOT
        / experiment
        / "test_predictions.csv"
    )

    external_df = pd.read_csv(
        external_path
    )

    external = external_df.loc[
        external_df["experiment"] == experiment
    ].iloc[0]

    reference = pd.read_csv(
        reference_path
    )

    from sklearn.metrics import (
        accuracy_score,
        f1_score
    )

    internal_accuracy = accuracy_score(
        reference["label"],
        reference["predicted_label"]
    )

    internal_f1 = f1_score(
        reference["label"],
        reference["predicted_label"],
        labels=list(range(9)),
        average="macro",
        zero_division=0
    )

    return {
        "internal_accuracy": internal_accuracy,
        "internal_macro_f1": internal_f1,
        "external_accuracy": float(
            external["accuracy"]
        ),
        "external_macro_f1": float(
            external["macro_f1"]
        )
    }


# --------------------------------------------------
# 6. Sidebar navigation
# --------------------------------------------------

with st.sidebar:

    st.title("RetinaAI")

    st.caption(
        "Explainable Retinal Disease Classification"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Image Analysis",
            "Model Comparison",
            "Research Dashboard",
            "Explainability",
            "Methodology",
            "Limitations"
        ],
        label_visibility="collapsed",
        key="navigation"
    )

    st.divider()

    st.subheader("System status")

    st.success(
        f"{len(AVAILABLE_MODELS)} trained models available"
    )

    st.caption("Device: CPU")
    st.caption("Weight format: Safetensors")
    st.caption("Parameter precision: FP32")
    st.caption("Research application · Version 1.0")

    if st.button(
        "Clear loaded model",
        width="stretch"
    ):

        manager.unload_model()

        clear_analysis()

        st.success("Model memory released.")


# --------------------------------------------------
# 7. Overview page
# --------------------------------------------------

def show_overview():

    st.markdown(
        """
        <div class="hero-section">
            <div class="section-label">
                Artificial Intelligence Research
            </div>
            <h1>Explainable Retinal Disease Classification</h1>
            <p>
                A multi-model research platform integrating
                deep learning, Swin Transformer, Grad-CAM
                explainability and cross-dataset evaluation.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Trained models",
        len(AVAILABLE_MODELS)
    )

    col2.metric(
        "Classification categories",
        9
    )

    col3.metric(
        "Internal test images",
        655
    )

    col4.metric(
        "External  images",
        "4,632"
    )

    research_notice()

    st.subheader("Project overview")

    st.write(
        "This research investigates multi-class retinal "
        "disease classification using convolutional neural "
        "networks and transformer architectures. It compares "
        "standard and regularized Swin Transformer training "
        "and evaluates internal performance, external "
        "generalization and Grad-CAM explanations."
    )

    st.subheader("Research highlights")

    try:

        metrics = load_research_metrics(
            DEFAULT_MODEL
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Internal accuracy",
            f"{metrics['internal_accuracy']:.2%}"
        )

        col2.metric(
            "Internal macro F1",
            f"{metrics['internal_macro_f1']:.2%}"
        )

        col3.metric(
            "External accuracy",
            f"{metrics['external_accuracy']:.2%}"
        )

        col4.metric(
            "External macro F1",
            f"{metrics['external_macro_f1']:.2%}"
        )

        st.caption(
            "Improved Swin results. Internal evaluation "
            "uses all nine reference classes and 655 images. "
            "External primary evaluation uses four reference "
            "classes and 4,615 images, retaining all nine "
            "model output classes."
        )

    except Exception as error:

        st.warning(
            "Research metrics could not be loaded."
        )

        st.caption(str(error))

    st.warning(
        "All evaluated models showed substantial "
        "performance degradation on the external dataset. "
        "Strong cross-dataset generalization has not "
        "been established."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Supported models")

        for name in AVAILABLE_MODELS.values():

            st.write(f"✓ {name}")

    with right:

        st.subheader("Classification categories")

        for name in CLASS_MAPPING:

            st.write(name)

    st.subheader("Application workflow")

    st.code(
        "Image upload\n"
        "    ↓\n"
        "Image validation and preprocessing\n"
        "    ↓\n"
        "Selected trained model\n"
        "    ↓\n"
        "Nine-class probability distribution\n"
        "    ↓\n"
        "Grad-CAM explanation (Swin models)",
        language="text"
    )


# --------------------------------------------------
# 8. Prediction probability chart
# --------------------------------------------------

def show_probability_chart(result):

    probability_df = pd.DataFrame(
        result["probabilities"]
    )

    probability_df["percentage"] = (
        probability_df["probability"] * 100
    )

    probability_df = (
        probability_df.sort_values(
            "percentage",
            ascending=True
        )
    )

    figure = px.bar(
        probability_df,
        x="percentage",
        y="class_name",
        orientation="h",
        text="percentage",
        color="percentage",
        color_continuous_scale=[
            "#B9DCD8",
            "#0D9488",
            "#123E51"
        ]
    )

    figure.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    figure.update_layout(
        height=420,
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title="Model probability (%)",
        yaxis_title=None,
        margin=dict(
            l=10,
            r=50,
            t=15,
            b=20
        ),
        xaxis=dict(range=[0, 110])
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

def show_report_download(
    prediction,
    image_bytes,
    image_name,
    explanation=None,
    overlay_alpha=0.40
):

    st.divider()

    st.subheader("Download Research Report")

    st.write(
        "Generate a PDF containing the current model "
        "prediction, probability distribution, retinal "
        "images and available Grad-CAM explanation."
    )

    if explanation is None:

        st.caption(
            "This report will contain prediction results "
            "without Grad-CAM visualizations."
        )

    else:

        st.caption(
            "This report will include the selected "
            "Grad-CAM target and current overlay opacity."
        )

    if st.button(
        "Prepare PDF Report",
        key="prepare_pdf_report",
        width="stretch"
    ):

        try:

            try:

                metrics = load_research_metrics(
                    prediction["experiment"]
                )

            except Exception:

                metrics = None

            with st.spinner(
                "Generating research report..."
            ):

                pdf_bytes, report_id = (
                    generate_research_report(
                        prediction=prediction,
                        image_bytes=image_bytes,
                        image_name=image_name,
                        explanation=explanation,
                        overlay_alpha=overlay_alpha,
                        research_metrics=metrics
                    )
                )

            st.success("Research report generated.")

            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name=f"RetinaAI_{report_id}.pdf",
                mime="application/pdf",
                key="download_pdf_report",
                on_click="ignore",
                width="stretch"
            )

        except Exception as error:

            st.error(
                f"Report generation failed: {error}"
            )
# --------------------------------------------------
# 9. Image analysis page
# --------------------------------------------------

def show_image_analysis():

    st.title("Retinal Image Analysis")

    st.write(
        "Upload a retinal fundus image and select a "
        "trained model to explore its classification output."
    )

    research_notice()

    selected_model = st.selectbox(
        "Select trained model",
        options=list(
            AVAILABLE_MODELS.keys()
        ),
        format_func=lambda value:
            AVAILABLE_MODELS[value],
        index=(
            list(AVAILABLE_MODELS).index(DEFAULT_MODEL)
            if DEFAULT_MODEL in AVAILABLE_MODELS
            else 0
        )
    )

    metadata = manager.get_metadata(
        selected_model
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Input resolution",
        f"{metadata['image_size']} px"
    )

    col2.metric(
        "Checkpoint size",
        f"{metadata['size_mib']:.2f} MiB"
    )

    col3.metric(
        "Selected training epoch",
        metadata["best_epoch"]
    )

    uploaded_file = st.file_uploader(
        "Upload retinal fundus image",
        type=["jpg", "jpeg", "png"],
        help="JPEG or PNG. Maximum size 20 MiB."
    )

    if uploaded_file is None:

        clear_analysis()

        st.info(
            "Upload an image to begin model analysis."
        )

        return

    image_bytes = uploaded_file.getvalue()

    try:

        validated = validate_image(
            image_bytes
        )

    except Exception as error:

        clear_analysis()

        st.error(str(error))

        return

    input_hash = calculate_input_hash(
        image_bytes
    )

    prediction_key = (
        input_hash,
        selected_model
    )

    if (
        st.session_state.get("prediction_key")
        != prediction_key
    ):

        clear_analysis()

    preview_col, info_col = st.columns(
        [1, 1]
    )

    with preview_col:

        st.image(
            image_bytes,
            caption="Uploaded image",
            width=350
        )

    with info_col:

        st.subheader("Image information")

        st.write(
            f"**Filename:** {uploaded_file.name}"
        )

        st.write(
            f"**Dimensions:** "
            f"{validated['width']} × "
            f"{validated['height']}"
        )

        st.write(
            f"**Format:** {validated['format']}"
        )

        st.write(
            f"**File size:** "
            f"{validated['file_size_bytes'] / 1024:.2f} KiB"
        )

        st.success(
            "Technical image validation passed."
        )

        st.caption(
            "Technical validation does not confirm "
            "that the image is a retinal photograph."
        )

    if st.button(
        "Analyze Image",
        type="primary",
        width="stretch"
    ):

        clear_analysis()

        try:

            with st.spinner(
                "Running retinal image inference..."
            ):

                result = inference_engine.predict(
                    image_bytes,
                    experiment=selected_model
                )

            st.session_state[
                "prediction_result"
            ] = result

            st.session_state[
                "prediction_key"
            ] = prediction_key

        except Exception as error:

            st.error(
                f"Inference failed: {error}"
            )

    result = st.session_state.get(
        "prediction_result"
    )

    if result is None:

        return

    st.divider()

    st.subheader("Model prediction")

    col1, col2, col3 = st.columns(3)

    with col1:

        prediction_card(
            "Predicted class",
            result["predicted_class"]
        )

    col2.metric(
        "Top model probability",
        f"{result['top_probability']:.2%}"
    )

    col3.metric(
        "Inference latency",
        f"{result['inference_ms']:.2f} ms"
    )

    st.caption(
        "Model probabilities are not calibrated clinical "
        "confidence scores or disease risk estimates."
    )

    image_col, chart_col = st.columns(
        [1, 2]
    )

    with image_col:

        st.image(
            result["preprocessed_image"],
            caption="Model input after preprocessing",
            width="stretch"
        )

    with chart_col:

        show_probability_chart(result)

    with st.expander("Complete probability table"):

        probability_df = pd.DataFrame(
            result["probabilities"]
        )

        probability_df["probability_percent"] = (
            probability_df["probability"] * 100
        )

        st.dataframe(
            probability_df[
                [
                    "class_name",
                    "probability_percent"
                ]
            ],
            hide_index=True,
            width="stretch"
        )

    with st.expander("Inference performance details"):

        st.write({
            "Model": result["model"],
            "Device": result["device"],
            "Preprocessing (ms)": round(
                result["preprocessing_ms"], 2
            ),
            "Model loading (ms)": round(
                result["model_loading_ms"], 2
            ),
            "Inference (ms)": round(
                result["inference_ms"], 2
            ),
            "Total processing (ms)": round(
                result["total_ms"], 2
            )
        })

    # ----------------------------------------------
    # Grad-CAM integration
    # ----------------------------------------------

    st.divider()

    st.subheader("Grad-CAM Explainability")

    if not explanation_engine.supports_gradcam(
        selected_model
    ):

        st.info(
            "Grad-CAM is currently available for "
            "Standard Swin and Improved Swin."
        )

        show_report_download(
            prediction=result,
            image_bytes=image_bytes,
            image_name=uploaded_file.name
        )

        return
    target_selection = st.selectbox(
        "Explanation target",
        ["Predicted class"] + list(
            CLASS_MAPPING.keys()
        )
    )

    target_class = (
        None
        if target_selection == "Predicted class"
        else target_selection
    )

    opacity = st.slider(
        "Heatmap overlay opacity",
        min_value=0.0,
        max_value=1.0,
        value=0.40,
        step=0.05
    )

    explanation_key = (
        prediction_key,
        target_selection
    )

    if (
        st.session_state.get("explanation_key")
        != explanation_key
    ):

        st.session_state.pop(
            "explanation_result",
            None
        )

    if st.button(
        "Generate Grad-CAM",
        type="primary",
        width="stretch"
    ):

        st.session_state.pop(
            "explanation_result",
            None
        )

        try:

            with st.spinner(
                "Generating class-specific Grad-CAM..."
            ):

                explanation = (
                    explanation_engine.explain(
                        image_bytes,
                        experiment=selected_model,
                        target_class=target_class,
                        alpha=opacity
                    )
                )

            st.session_state[
                "explanation_result"
            ] = explanation

            st.session_state[
                "explanation_key"
            ] = explanation_key

        except Exception as error:

            st.error(
                f"Grad-CAM generation failed: {error}"
            )

    explanation = st.session_state.get(
        "explanation_result"
    )

    if explanation is None:

        show_report_download(
            prediction=result,
            image_bytes=image_bytes,
            image_name=uploaded_file.name
        )

        return

    if explanation["degenerate_heatmap"]:

        st.warning(
            "The selected target produced a degenerate "
            "heatmap. No meaningful spatial activation "
            "pattern is displayed."
        )

    overlay = create_heatmap_overlay(
        rgb_image=explanation["processed_image"],
        heatmap=explanation["heatmap"],
        alpha=opacity
    )

    col1, col2, col3 = st.columns(3)
    with col1:

        prediction_card(
            "Explanation target",
            explanation["target_class"]
        )

    col2.metric(
        "Target probability",
        f"{explanation['target_probability']:.2%}"
    )

    col3.metric(
        "Grad-CAM latency",
        f"{explanation['gradcam_ms']:.2f} ms"
    )

    col1, col2, col3 = st.columns(3)

    col1.image(
        explanation["processed_image"],
        caption="Preprocessed image",
        width="stretch"
    )

    col2.image(
        explanation["colored_heatmap"],
        caption="Grad-CAM heatmap",
        width="stretch"
    )

    col3.image(
        overlay,
        caption="Activation overlay",
        width="stretch"
    )

    st.caption(
        "Warm regions represent relatively stronger positive "
        "class-specific activation. Heatmaps are generated "
        "at 7 × 7 native resolution and interpolated to "
        "224 × 224. They are not validated lesion maps."
    )

    st.download_button(
        "Download Grad-CAM Overlay",
        data=image_to_png(overlay),
        file_name="retinaai_gradcam_overlay.png",
        mime="image/png",
        width="stretch"
    )

    show_report_download(
        prediction=result,
        image_bytes=image_bytes,
        image_name=uploaded_file.name,
        explanation=explanation,
        overlay_alpha=opacity
    )


# --------------------------------------------------
# 10. Explainability overview
# --------------------------------------------------

def show_explainability():

    st.title("Explainable AI — Grad-CAM")

    research_notice()

    st.write(
        "Gradient-weighted Class Activation Mapping "
        "(Grad-CAM) visualizes spatial regions contributing "
        "to a selected model class output."
    )

    st.subheader("Implementation")

    implementation_df = pd.DataFrame({
        "Property": [
            "Supported models",
            "Target layer",
            "Native resolution",
            "Visualization resolution",
            "Inference device",
            "Precision"
        ],
        "Configuration": [
            "Standard Swin and Improved Swin",
            "layers.3.blocks.1.norm1",
            "7 × 7",
            "224 × 224",
            "CPU",
            "FP32"
        ]
    })

    st.dataframe(
        implementation_df,
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Use the Image Analysis page to generate "
        "interactive Grad-CAM explanations."
    )

    st.warning(
        "The explainability experiments do not establish "
        "clinical lesion localization or consistently "
        "superior explanation faithfulness for Improved Swin."
    )


# --------------------------------------------------
# 11. Methodology page
# --------------------------------------------------

def show_methodology():

    st.title("Research Methodology")

    st.subheader("Dataset preparation")

    st.write(
        "The internal dataset was audited for exact "
        "duplicates, ambiguous labels and high-similarity "
        "images before generating similarity-group-aware "
        "training, validation and test splits."
    )

    dataset_df = pd.DataFrame({
        "Split": [
            "Training",
            "Validation",
            "Testing"
        ],
        "Images": [
            3058,
            649,
            655
        ]
    })

    st.dataframe(
        dataset_df,
        hide_index=True
    )

    st.subheader("Improved Swin training strategy")

    training_df = pd.DataFrame({
        "Setting": [
            "Dropout",
            "Weight decay",
            "Weighted loss",
            "Label smoothing"
        ],
        "Standard Swin": [
            "0.3",
            "0.0001",
            "Disabled",
            "0.0"
        ],
        "Improved Swin": [
            "0.5",
            "0.001",
            "Enabled",
            "0.1"
        ]
    })

    st.dataframe(
        training_df,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "The Improved Swin experiment changes the training "
        "regularization strategy, not the Swin backbone."
    )


# --------------------------------------------------
# 12. Limitations page
# --------------------------------------------------

def show_limitations():

    st.title("Research Limitations")

    research_notice()

    st.markdown(
        """
        - The models are not clinically validated.
        - External performance is substantially lower
          than internal performance.
        - All seven models achieved lower external
          accuracy than the majority-class baseline.
        - External macro F1 superiority of Improved Swin
          has not been statistically established.
        - Internal similarity grouping does not guarantee
          patient-level independence.
        - Clinical equivalence of dataset annotations
          has not been established.
        - Model probabilities are not calibrated
          clinical confidence estimates.
        - Grad-CAM heatmaps are not validated lesion maps.
        - CPU and GPU inference can produce different
          predictions near classification boundaries.
        - Independent training-run variability has
          not been evaluated.
        """
    )


# --------------------------------------------------
# 13. Navigation routing
# --------------------------------------------------

if page == "Overview":

    show_overview()

elif page == "Image Analysis":

    show_image_analysis()

elif page == "Explainability":

    show_explainability()

elif page == "Methodology":

    show_methodology()

elif page == "Limitations":

    show_limitations()

elif page == "Model Comparison":

    show_model_comparison()

elif page == "Research Dashboard":

    show_research_dashboard()


# --------------------------------------------------
# 14. Application footer
# --------------------------------------------------

st.divider()

st.caption(
    "RetinaAI | Explainable Multi-Class Retinal Disease "
    "Classification Using Swin Transformer | "
    "Academic Research Demonstration"
)
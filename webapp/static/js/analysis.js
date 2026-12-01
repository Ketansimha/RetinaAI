
"use strict";

const byId = id => document.getElementById(id);

const modelSelect = byId("model-select");
const imageUpload = byId("image-upload");
const analyzeButton = byId("analyze-button");
const resetButton = byId("reset-button");

const messageBox = byId("message");
const loadingPanel = byId("loading-panel");
const predictionSection = byId("prediction-section");

const MAX_IMAGE_BYTES = 20 * 1024 * 1024;

let models = [];
let selectedFile = null;
let previewURL = null;
let busy = false;
let latestPrediction = null;


// ==========================================
// 1. UTILITIES
// ==========================================

function showMessage(text, type = "error") {

    messageBox.textContent = text;

    messageBox.className = `message ${type}`;
}


function formatPercentage(value) {

    return `${(value * 100).toFixed(2)}%`;
}


function formatMilliseconds(value) {

    return `${Number(value).toFixed(2)} ms`;
}


function selectedModel() {

    return models.find(
        model => model.experiment === modelSelect.value
    );
}


function updateControls() {

    modelSelect.disabled = busy || models.length === 0;

    imageUpload.disabled = busy;

    resetButton.disabled = busy;

    byId("save-history").disabled = busy;

    analyzeButton.disabled = (
        busy ||
        !selectedFile ||
        !selectedModel()
    );

    if (typeof updateGradcamControls === "function") {

        updateGradcamControls();
    }

    if (typeof updateReportControls === "function") {

        updateReportControls();
    }
}

async function readResponse(response) {

    if (response.status === 401) {

        window.location.replace("/login");

        throw new Error("Session expired.");
    }

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {

        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : "Request failed. Please try again."
        );
    }

    return data;
}


// ==========================================
// 2. MODEL DISCOVERY
// ==========================================

async function loadModels() {

    try {

        const response = await fetch("/api/models", {

            credentials: "same-origin",

            cache: "no-store"
        });

        const data = await readResponse(response);

        models = data.models;

        modelSelect.replaceChildren();

        for (const model of models) {

            const option = document.createElement("option");

            option.value = model.experiment;

            option.textContent = model.display_name;

            modelSelect.appendChild(option);
        }

        if (models.some(
            model => model.experiment === data.default_model
        )) {

            modelSelect.value = data.default_model;
        }

        if (models.length === 0) {

            throw new Error(
                "No trained models are available."
            );
        }

        renderModelMetadata();

    } catch (error) {

        showMessage(error.message);

    } finally {

        updateControls();
    }
}


function renderModelMetadata() {

    const model = selectedModel();

    if (!model) return;

    byId("model-name").textContent =
        model.display_name;

    byId("model-architecture").textContent =
        model.architecture;

    byId("model-resolution").textContent =
        `${model.image_size} × ${model.image_size}`;

    byId("model-classes").textContent =
        model.num_classes;

    byId("model-parameters").textContent =
        Number(model.parameter_count).toLocaleString();

    byId("model-size").textContent =
        `${model.size_mib.toFixed(2)} MiB`;

    byId("model-epoch").textContent =
        model.best_epoch;

    byId("model-gradcam").textContent =
        model.gradcam_supported
            ? "Available"
            : "Not supported";
}


// ==========================================
// 3. RESET PREVIOUS RESULTS
// ==========================================

function clearPrediction() {

    latestPrediction = null;

    predictionSection.hidden = true;

    byId("probability-chart").replaceChildren();

    byId("processed-image").removeAttribute("src");

    byId("gradcam-placeholder").hidden = true;

    // Remove outdated Grad-CAM explanations.

    if (typeof clearGradcam === "function") {

        clearGradcam();
    }

    // Remove outdated PDF report configuration.

    if (typeof clearReport === "function") {

        clearReport();
    }
}


function clearPreview() {

    if (previewURL) {

        URL.revokeObjectURL(previewURL);

        previewURL = null;
    }

    byId("image-preview").removeAttribute("src");

    byId("preview-section").hidden = true;

    byId("file-information").textContent = "";
}


function resetAnalysis() {

    if (busy) return;

    byId("save-history").checked = false;

    selectedFile = null;

    imageUpload.value = "";

    clearPreview();

    clearPrediction();

    showMessage("");

    updateControls();
}


// ==========================================
// 4. IMAGE UPLOAD
// ==========================================

imageUpload.addEventListener("change", () => {

    byId("save-history").checked = false;

    clearPreview();

    clearPrediction();

    showMessage("");

    selectedFile = null;

    const file = imageUpload.files[0];

    if (!file) {

        updateControls();

        return;
    }

    if (!["image/jpeg", "image/png"].includes(file.type)) {

        showMessage(
            "Only JPEG and PNG images are supported."
        );

        imageUpload.value = "";

        updateControls();

        return;
    }

    if (file.size > MAX_IMAGE_BYTES || file.size === 0) {

        showMessage(
            "Select a non-empty image up to 20 MiB."
        );

        imageUpload.value = "";

        updateControls();

        return;
    }

    selectedFile = file;

    previewURL = URL.createObjectURL(file);

    byId("image-preview").src = previewURL;

    byId("preview-section").hidden = false;

    byId("file-information").textContent =
        `${file.name} · ${(file.size / 1024).toFixed(2)} KiB`;

    updateControls();
});


// ==========================================
// 5. MODEL SELECTION
// ==========================================

modelSelect.addEventListener("change", () => {

    clearPrediction();

    showMessage("");

    renderModelMetadata();

    updateControls();
});


resetButton.addEventListener("click", resetAnalysis);


// ==========================================
// 6. RENDER PREDICTION
// ==========================================

function renderPrediction(result) {

    byId("predicted-class").textContent =
        result.predicted_class;

    byId("top-probability").textContent =
        formatPercentage(result.top_probability);

    byId("inference-latency").textContent =
        formatMilliseconds(result.inference_ms);

    byId("processed-image").src =
        result.preprocessed_image;

    byId("processed-caption").textContent =
        `${result.model_input_size} × ` +
        `${result.model_input_size} model input`;

    const chart = byId("probability-chart");

    chart.replaceChildren();

    result.probabilities.forEach((item, index) => {

        const row = document.createElement("div");

        row.className = "probability-row";

        const header = document.createElement("div");

        header.className = "probability-header";

        const name = document.createElement("span");

        name.textContent = item.class_name;

        const value = document.createElement("strong");

        value.textContent =
            formatPercentage(item.probability);

        header.append(name, value);

        const track = document.createElement("div");

        track.className = "probability-track";

        const fill = document.createElement("div");

        fill.className = "probability-fill";

        if (index === 0) {

            fill.classList.add("top-class");
        }

        const percentage = Math.max(
            0,
            Math.min(100, item.probability * 100)
        );

        fill.style.width = `${percentage}%`;

        track.appendChild(fill);

        row.append(header, track);

        chart.appendChild(row);
    });

    byId("preprocessing-time").textContent =
        formatMilliseconds(result.preprocessing_ms);

    byId("loading-time").textContent =
        formatMilliseconds(result.model_loading_ms);

    byId("forward-time").textContent =
        formatMilliseconds(result.inference_ms);

    byId("total-time").textContent =
        formatMilliseconds(result.total_ms);

    // Preserve the latest verified prediction.

    latestPrediction = result;


    // ======================================
    // INITIALIZE GRAD-CAM EXPLAINABILITY
    // ======================================

    const supportsGradcam =
        selectedModel()?.gradcam_supported === true;

    byId("gradcam-placeholder").hidden =
        !supportsGradcam;

    if (
        supportsGradcam &&
        typeof prepareGradcamTargets === "function"
    ) {

        prepareGradcamTargets(result);
    }


    // ======================================
    // INITIALIZE PDF RESEARCH REPORT
    // ======================================

    if (typeof prepareReport === "function") {

        prepareReport(result);
    }


    // Display completed analysis.

    predictionSection.hidden = false;

    predictionSection.scrollIntoView({

        behavior: "smooth",

        block: "start"
    });
}


// ==========================================
// 7. SEND IMAGE TO PREDICTION API
// ==========================================

analyzeButton.addEventListener("click", async () => {

    if (busy || !selectedFile || !selectedModel()) {

        return;
    }

    busy = true;

    clearPrediction();

    showMessage("");

    loadingPanel.hidden = false;

    analyzeButton.textContent = "Analyzing...";

    updateControls();

    try {

        const form = new FormData();

        form.append("file", selectedFile);

        form.append(
            "experiment",
            modelSelect.value
        );
form.append(
    "save_history",
    String(byId("save-history").checked)
);
        const response = await fetch("/api/predict", {

            method: "POST",

            credentials: "same-origin",

            body: form
        });

        const result = await readResponse(response);

        renderPrediction(result);

       showMessage(

    result.history_warning
        ? "Analysis completed, but not saved: " +
          result.history_warning
        : result.history_id
            ? "Analysis completed and saved to history."
            : "Image analysis completed successfully.",

    result.history_warning ? "error" : "success"
);

byId("save-history").checked = false;

    } catch (error) {

        clearPrediction();

        showMessage(error.message);

    } finally {

        busy = false;

        loadingPanel.hidden = true;

        analyzeButton.textContent = "Analyze Image";

        updateControls();
    }

});


// ==========================================
// 8. LOGOUT
// ==========================================

byId("logout-button").addEventListener("click", async () => {

    if (busy) {

        showMessage(
            "Please finish the current operation first."
        );

        return;
    }

    try {

        const response = await fetch("/api/auth/logout", {

            method: "POST",

            credentials: "same-origin"
        });

        await readResponse(response);

        resetAnalysis();

        window.location.replace("/login");

    } catch (error) {

        showMessage(error.message);
    }

});


// ==========================================
// 9. BROWSER SESSION HANDLING
// ==========================================

window.addEventListener("pageshow", event => {

    if (event.persisted) {

        window.location.reload();
    }

});


// ==========================================
// 10. INITIALIZE APPLICATION
// ==========================================

loadModels();

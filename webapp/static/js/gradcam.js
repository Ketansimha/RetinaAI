
"use strict";

const camTarget = byId("gradcam-target");
const camOpacity = byId("gradcam-opacity");
const camButton = byId("generate-gradcam");

const camResults = byId("gradcam-results");
const camLoading = byId("gradcam-loading");
const camMessage = byId("gradcam-message");

let latestGradcam = null;
let camBusy = false;


// ==========================================
// MESSAGE HANDLING
// ==========================================

function showCamMessage(text, type = "error") {

    camMessage.textContent = text;

    camMessage.className = `message ${type}`;
}


// ==========================================
// CLEAR PREVIOUS EXPLANATION
// ==========================================

function clearGradcam() {

    latestGradcam = null;

    camResults.hidden = true;

    byId("degenerate-warning").hidden = true;

    [
        "cam-original",
        "cam-heatmap",
        "cam-overlay"
    ].forEach(id => {

        byId(id).removeAttribute("src");
    });

    [
        "download-original",
        "download-heatmap",
        "download-overlay"
    ].forEach(id => {

        byId(id).removeAttribute("href");
    });

    showCamMessage("");
}


// ==========================================
// CONTROL STATE
// ==========================================

function updateGradcamControls() {

    const unavailable = (
        !latestPrediction ||
        !selectedFile ||
        !selectedModel()?.gradcam_supported
    );

    camButton.disabled = (
        busy || camBusy || unavailable
    );

    camTarget.disabled = (
        busy || camBusy || unavailable
    );

    camOpacity.disabled = (
        busy || camBusy || unavailable
    );
}


// ==========================================
// LOAD AVAILABLE TARGET CLASSES
// ==========================================

function prepareGradcamTargets(result) {

    clearGradcam();

    camTarget.replaceChildren();

    const defaultOption =
        document.createElement("option");

    defaultOption.value = "";

    defaultOption.textContent =
        `Predicted Category (${result.predicted_class})`;

    camTarget.appendChild(defaultOption);

    const classes = [...result.probabilities].sort(
        (a, b) => a.label - b.label
    );

    for (const item of classes) {

        const option =
            document.createElement("option");

        option.value = String(item.label);

        option.textContent = item.class_name;

        camTarget.appendChild(option);
    }

    camTarget.value = "";

    camOpacity.value = "40";

    byId("opacity-value").textContent = "40%";

    updateGradcamControls();
}


// ==========================================
// TARGET AND OPACITY SELECTION
// ==========================================

camTarget.addEventListener("change", () => {

    clearGradcam();
});


camOpacity.addEventListener("input", () => {

    byId("opacity-value").textContent =
        `${camOpacity.value}%`;

    clearGradcam();
});


// ==========================================
// RENDER GENERATED IMAGES
// ==========================================

function setCamImage(imageId, downloadId, source) {

    if (
        typeof source !== "string" ||
        !source.startsWith("data:image/png;base64,")
    ) {

        throw new Error(
            "Invalid explanation image response."
        );
    }

    byId(imageId).src = source;

    byId(downloadId).href = source;
}


function renderGradcam(result) {

    if (
        result.experiment !== latestPrediction.experiment ||
        result.predicted_label !== latestPrediction.predicted_label
    ) {

        throw new Error(
            "Explanation does not match the current prediction."
        );
    }

    byId("cam-target-class").textContent =
        result.target_class;

    byId("cam-target-probability").textContent =
        formatPercentage(result.target_probability);

    byId("cam-latency").textContent =
        formatMilliseconds(result.gradcam_ms);

    setCamImage(
        "cam-original",
        "download-original",
        result.processed_image
    );

    setCamImage(
        "cam-heatmap",
        "download-heatmap",
        result.colored_heatmap
    );

    setCamImage(
        "cam-overlay",
        "download-overlay",
        result.overlay
    );

    byId("cam-model").textContent =
        result.model;

    byId("cam-prediction").textContent =
        result.predicted_class;

    byId("cam-layer").textContent =
        result.target_layer;

    byId("cam-native-shape").textContent =
        result.native_shape.join(" × ");

    byId("cam-heatmap-shape").textContent =
        result.heatmap_shape.join(" × ");

    byId("cam-alpha").textContent =
        formatPercentage(result.alpha);

    byId("cam-total-time").textContent =
        formatMilliseconds(result.total_ms);

    byId("degenerate-warning").hidden =
        !result.degenerate_heatmap;

    latestGradcam = result;

    camResults.hidden = false;

    camResults.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}


// ==========================================
// GENERATE GRAD-CAM
// ==========================================

camButton.addEventListener("click", async () => {

    if (
        busy ||
        camBusy ||
        !selectedFile ||
        !latestPrediction ||
        !selectedModel()?.gradcam_supported
    ) {

        return;
    }

    clearGradcam();

    busy = true;

    camBusy = true;

    camLoading.hidden = false;

    camButton.textContent =
        "Generating Grad-CAM...";

    updateControls();

    updateGradcamControls();

    try {

        const form = new FormData();

        form.append(
            "file",
            selectedFile
        );

        form.append(
            "experiment",
            latestPrediction.experiment
        );

        form.append(
            "alpha",
            String(Number(camOpacity.value) / 100)
        );

        if (camTarget.value !== "") {

            form.append(
                "target_class",
                camTarget.value
            );
        }

        const response = await fetch("/api/gradcam", {

            method: "POST",

            credentials: "same-origin",

            body: form
        });

        const result = await readResponse(response);

        renderGradcam(result);

        showCamMessage(
            "Grad-CAM generated successfully.",
            "success"
        );

    } catch (error) {

        clearGradcam();

        showCamMessage(error.message);

    } finally {

        busy = false;

        camBusy = false;

        camLoading.hidden = true;

        camButton.textContent =
            "Generate Grad-CAM";

        updateControls();

        updateGradcamControls();
    }

});


updateGradcamControls();

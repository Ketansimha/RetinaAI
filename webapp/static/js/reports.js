
"use strict";

const reportButton = byId("download-report");

const reportIncludeGradcam =
    byId("report-include-gradcam");

const reportLoading =
    byId("report-loading");

const reportMessage =
    byId("report-message");

let reportBusy = false;


// ==========================================
// MESSAGE HANDLING
// ==========================================

function showReportMessage(text, type = "error") {

    reportMessage.textContent = text;

    reportMessage.className = `message ${type}`;
}


// ==========================================
// RESET REPORT STATE
// ==========================================

function clearReport() {

    reportIncludeGradcam.checked = false;

    byId("report-model").textContent = "--";

    byId("report-prediction").textContent = "--";

    byId("report-gradcam-option").hidden = true;

    byId("report-summary").textContent = "";

    showReportMessage("");
}


// ==========================================
// REPORT CONFIGURATION
// ==========================================

function prepareReport(result) {

    clearReport();

    byId("report-model").textContent =
        result.model;

    byId("report-prediction").textContent =
        result.predicted_class;

    const supportsGradcam =
        selectedModel()?.gradcam_supported === true;

    byId("report-gradcam-option").hidden =
        !supportsGradcam;

    updateReportControls();
}


function updateReportControls() {

    const unavailable =
        !latestPrediction || !selectedFile;

    reportButton.disabled = (
        busy || reportBusy || unavailable
    );

    reportIncludeGradcam.disabled = (
        busy ||
        reportBusy ||
        unavailable ||
        !selectedModel()?.gradcam_supported
    );

    renderReportSummary();
}


function renderReportSummary() {

    const summary = byId("report-summary");

    if (!latestPrediction) {

        summary.textContent =
            "Complete image analysis to generate a report.";

        return;
    }

    const includeGradcam = (
        reportIncludeGradcam.checked &&
        selectedModel()?.gradcam_supported
    );

    if (!includeGradcam) {

        summary.textContent =
            "Classification-only research report. " +
            "The server will regenerate the prediction " +
            "and include historical model evaluation.";

        return;
    }

    const targetText =
        camTarget.options[
            camTarget.selectedIndex
        ]?.textContent || "Predicted Category";

    summary.textContent =
        `Classification and Grad-CAM report. ` +
        `Explanation target: ${targetText}. ` +
        `Overlay opacity: ${camOpacity.value}%. ` +
        "The server will regenerate both outputs.";
}


// ==========================================
// CONFIGURATION EVENTS
// ==========================================

reportIncludeGradcam.addEventListener(
    "change",
    renderReportSummary
);

camTarget.addEventListener(
    "change",
    renderReportSummary
);

camOpacity.addEventListener(
    "input",
    renderReportSummary
);


// ==========================================
// PDF DOWNLOAD
// ==========================================

reportButton.addEventListener("click", async () => {

    if (
        busy ||
        reportBusy ||
        !selectedFile ||
        !latestPrediction
    ) {

        return;
    }

    const includeGradcam = (
        reportIncludeGradcam.checked &&
        selectedModel()?.gradcam_supported === true
    );

    busy = true;

    reportBusy = true;

    reportLoading.hidden = false;

    reportButton.textContent =
        "Generating PDF...";

    showReportMessage("");

    updateControls();

    updateReportControls();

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
            "include_gradcam",
            String(includeGradcam)
        );

        if (includeGradcam) {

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
        }

        const response = await fetch(
            "/api/reports/generate",
            {
                method: "POST",
                credentials: "same-origin",
                body: form
            }
        );

        if (!response.ok) {

            await readResponse(response);
        }

        const contentType =
            response.headers.get("content-type") || "";

        if (!contentType.startsWith("application/pdf")) {

            throw new Error(
                "Server did not return a PDF document."
            );
        }

        const reportId =
            response.headers.get("x-report-id") || "";

        if (!/^RAI-[A-F0-9]{10}$/.test(reportId)) {

            throw new Error(
                "Invalid report identifier."
            );
        }

        const blob = await response.blob();

        if (blob.size < 1000) {

            throw new Error(
                "Generated report is incomplete."
            );
        }

        const signature = await blob
            .slice(0, 5)
            .text();

        if (signature !== "%PDF-") {

            throw new Error(
                "Invalid PDF response."
            );
        }

        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");

        link.href = url;

        link.download =
            `RetinaAI_${reportId}.pdf`;

        document.body.appendChild(link);

        link.click();

        link.remove();

        setTimeout(() => {

            URL.revokeObjectURL(url);

        }, 10000);

        showReportMessage(
            `Report ${reportId} generated. ` +
            "Download initiated successfully.",
            "success"
        );

    } catch (error) {

        showReportMessage(error.message);

    } finally {

        busy = false;

        reportBusy = false;

        reportLoading.hidden = true;

        reportButton.textContent =
            "Generate & Download PDF";

        updateControls();

        updateReportControls();
    }

});


updateReportControls();

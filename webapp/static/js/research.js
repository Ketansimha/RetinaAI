
"use strict";

const $ = id => document.getElementById(id);

const API = "/api/research";

const SVG_NS = "http://www.w3.org/2000/svg";

const COLORS = [
    "#22d3ee",
    "#f59e0b",
    "#34d399",
    "#f87171",
    "#a78bfa",
    "#60a5fa",
    "#f472b6",
    "#a3e635",
    "#fb923c"
];

const DEFAULT_MODEL = "EXP07_swin_tiny_improved";

const METRIC_NAMES = {
    accuracy: "Accuracy",
    macro_f1: "Macro F1",
    macro_precision: "Macro Precision",
    macro_recall: "Macro Recall",
    weighted_f1: "Weighted F1",
    macro_roc_auc: "Macro ROC-AUC",
    mean_cross_entropy_loss: "Cross-entropy Loss"
};

let overviewData;
let comparisonData;
let statisticsData;
let classwiseData;
let matrixData;
let rocData;

const cache = new Map();

const requestVersions = {};


// ==========================================
// 1. UTILITIES
// ==========================================

function showMessage(text, type = "error") {

    $("research-message").textContent = text;

    $("research-message").className =
        `message ${type}`;
}


async function fetchResearch(endpoint) {

    if (cache.has(endpoint)) {

        return cache.get(endpoint);
    }

    const response = await fetch(
        `${API}${endpoint}`,
        {
            credentials: "same-origin",
            cache: "no-store"
        }
    );

    if (response.status === 401) {

        window.location.replace("/login");

        throw new Error("Session expired.");
    }

    if (!response.ok) {

        throw new Error(
            `Unable to load ${endpoint}.`
        );
    }

    const data = await response.json();

    cache.set(endpoint, data);

    return data;
}


function element(tag, className, text) {

    const node = document.createElement(tag);

    if (className) node.className = className;

    if (text !== undefined) {

        node.textContent = text;
    }

    return node;
}


function svgElement(tag, attributes = {}, text) {

    const node = document.createElementNS(
        SVG_NS,
        tag
    );

    for (const [key, value] of Object.entries(
        attributes
    )) {

        node.setAttribute(key, value);
    }

    if (text !== undefined) {

        node.textContent = text;
    }

    return node;
}


function percent(value) {

    return typeof value === "number"
        && Number.isFinite(value)
        ? `${(value * 100).toFixed(2)}%`
        : "N/A";
}


function decimal(value, digits = 4) {

    return typeof value === "number"
        && Number.isFinite(value)
        ? value.toFixed(digits)
        : "N/A";
}


function number(value) {

    return typeof value === "number"
        && Number.isFinite(value)
        ? value.toLocaleString()
        : "N/A";
}


function humanize(value) {

    return String(value)
        .replaceAll("_", " ")
        .replace(/\b\w/g, letter =>
            letter.toUpperCase()
        );
}


function modelName(experiment) {

    return overviewData.models.find(
        model => model.experiment === experiment
    )?.display_name || experiment;
}


function fillSelect(id, options, selected) {

    const select = $(id);

    select.replaceChildren();

    for (const item of options) {

        const option = document.createElement(
            "option"
        );

        option.value = item.value;

        option.textContent = item.label;

        select.appendChild(option);
    }

    if (options.some(
        item => item.value === selected
    )) {

        select.value = selected;
    }
}


// Prevent outdated asynchronous results
// from replacing a more recent selection.

async function guardedLoad(key, endpoint, render) {

    const version = (
        requestVersions[key] || 0
    ) + 1;

    requestVersions[key] = version;

    try {

        const data = await fetchResearch(endpoint);

        if (requestVersions[key] === version) {

            render(data);
        }

    } catch (error) {

        if (requestVersions[key] === version) {

            showMessage(error.message);
        }
    }
}


// ==========================================
// 2. REUSABLE TABLES AND CHARTS
// ==========================================

function renderTable(id, rows, columns) {

    const container = $(id);

    container.replaceChildren();

    if (!rows.length) {

        container.appendChild(
            element("p", "muted", "No records available.")
        );

        return;
    }

    const table = element(
        "table",
        "research-table"
    );

    const thead = element("thead");

    const heading = element("tr");

    for (const column of columns) {

        heading.appendChild(
            element("th", "", column.label)
        );
    }

    thead.appendChild(heading);

    table.appendChild(thead);

    const tbody = element("tbody");

    for (const row of rows) {

        const tr = element("tr");

        for (const column of columns) {

            const value = row[column.key];

            const display = column.format
                ? column.format(value)
                : value ?? "N/A";

            tr.appendChild(
                element("td", "", display)
            );
        }

        tbody.appendChild(tr);
    }

    table.appendChild(tbody);

    container.appendChild(table);
}


function renderBars(id, rows, options = {}) {

    const container = $(id);

    container.replaceChildren();

    const maximum = options.maximum || 1;

    const formatter = options.format || percent;

    for (const row of rows) {

        const group = element(
            "div",
            "research-bar-group"
        );

        const header = element(
            "div",
            "probability-header"
        );

        header.append(
            element("span", "", row.label),
            element("strong", "", formatter(row.value))
        );

        const track = element(
            "div",
            "probability-track"
        );

        const fill = element(
            "div",
            "probability-fill"
        );

        const width = Math.max(
            0,
            Math.min(
                100,
                row.value / maximum * 100
            )
        );

        fill.style.width = `${width}%`;

        if (row.color) {

            fill.style.background = row.color;
        }

        track.appendChild(fill);

        group.append(header, track);

        container.appendChild(group);
    }
}


function addLegend(container, series) {

    const legend = element(
        "div",
        "chart-legend"
    );

    for (const line of series) {

        const item = element(
            "div",
            "legend-item"
        );

        const color = element(
            "span",
            "legend-color"
        );

        color.style.background = line.color;

        item.append(
            color,
            element("span", "", line.label)
        );

        legend.appendChild(item);
    }

    container.appendChild(legend);
}


function renderLineChart(id, series, options = {}) {

    const container = $(id);

    container.replaceChildren();

    const validSeries = series.filter(
        line => line.points.length > 0
    );

    if (!validSeries.length) {

        container.appendChild(
            element(
                "p",
                "muted",
                "Required chart data is unavailable."
            )
        );

        return;
    }

    const width = 680;
    const height = 350;

    const margin = {
        left: 68,
        right: 25,
        top: 22,
        bottom: 55
    };

    const plotWidth =
        width - margin.left - margin.right;

    const plotHeight =
        height - margin.top - margin.bottom;

    const points = validSeries.flatMap(
        line => line.points
    );

    const xmin = options.xmin ??
        Math.min(...points.map(point => point.x));

    const xmax = options.xmax ??
        Math.max(...points.map(point => point.x));

    const ymin = options.ymin ?? 0;

    const ymax = options.ymax ??
        Math.max(
            0.001,
            ...points.map(point => point.y)
        ) * 1.08;

    const scaleX = value =>
        margin.left +
        (value - xmin) /
        Math.max(xmax - xmin, 0.00001) *
        plotWidth;

    const scaleY = value =>
        margin.top + plotHeight -
        (value - ymin) /
        Math.max(ymax - ymin, 0.00001) *
        plotHeight;

    const svg = svgElement(
        "svg",
        {
            viewBox: `0 0 ${width} ${height}`,
            role: "img",
            "aria-label": options.title || "Research chart"
        }
    );

    // Axis grid and labels.

    for (let i = 0; i <= 5; i++) {

        const yValue =
            ymin + (ymax - ymin) * i / 5;

        const y = scaleY(yValue);

        svg.appendChild(
            svgElement("line", {
                x1: margin.left,
                y1: y,
                x2: width - margin.right,
                y2: y,
                stroke: "#234354",
                "stroke-width": 1
            })
        );

        svg.appendChild(
            svgElement("text", {
                x: margin.left - 10,
                y: y + 4,
                fill: "#94a9bd",
                "font-size": 11,
                "text-anchor": "end"
            }, options.yFormat
                ? options.yFormat(yValue)
                : yValue.toFixed(2)
            )
        );
    }

    for (let i = 0; i <= 5; i++) {

        const xValue =
            xmin + (xmax - xmin) * i / 5;

        const x = scaleX(xValue);

        svg.appendChild(
            svgElement("text", {
                x,
                y: height - 30,
                fill: "#94a9bd",
                "font-size": 11,
                "text-anchor": "middle"
            }, options.xFormat
                ? options.xFormat(xValue)
                : xValue.toFixed(1)
            )
        );
    }

    svg.appendChild(
        svgElement("text", {
            x: margin.left + plotWidth / 2,
            y: height - 5,
            fill: "#cbd5e1",
            "font-size": 12,
            "text-anchor": "middle"
        }, options.xLabel || "")
    );

    svg.appendChild(
        svgElement("text", {
            transform: `translate(15 ${
                margin.top + plotHeight / 2
            }) rotate(-90)`,
            fill: "#cbd5e1",
            "font-size": 12,
            "text-anchor": "middle"
        }, options.yLabel || "")
    );

    // Plot each series.

    for (const line of validSeries) {

        const coordinates = line.points.map(
            point =>
                `${scaleX(point.x)},${scaleY(point.y)}`
        ).join(" ");

        const polyline = svgElement(
            "polyline",
            {
                points: coordinates,
                fill: "none",
                stroke: line.color,
                "stroke-width": 2.5,
                "stroke-linejoin": "round",
                "stroke-dasharray":
                    line.dashed ? "6 5" : "none"
            }
        );

        polyline.appendChild(
            svgElement("title", {}, line.label)
        );

        svg.appendChild(polyline);
    }

    // Mark the original best training epoch.

    if (
        Number.isFinite(options.bestEpoch) &&
        options.bestEpoch >= xmin &&
        options.bestEpoch <= xmax
    ) {

        const x = scaleX(options.bestEpoch);

        svg.appendChild(
            svgElement("line", {
                x1: x,
                y1: margin.top,
                x2: x,
                y2: height - margin.bottom,
                stroke: "#f59e0b",
                "stroke-dasharray": "5 5",
                "stroke-width": 1.5
            })
        );

        svg.appendChild(
            svgElement("text", {
                x,
                y: margin.top - 7,
                fill: "#f59e0b",
                "font-size": 10,
                "text-anchor": "middle"
            }, `Best: ${options.bestEpoch}`)
        );
    }

    container.appendChild(svg);

    addLegend(container, validSeries);
}


// ==========================================
// 3. RESEARCH OVERVIEW
// ==========================================

function renderOverview(data) {

    const values = data.overview;

    const stats = [

        ["Trained Models", values.trained_models],

        ["Classification Categories",
            values.classification_categories],

        ["Final Dataset Images",
            values.final_dataset_images],

        ["Internal Test Images",
            values.internal_test_images],

        ["Training Images", values.training_images],

        ["Validation Images", values.validation_images],

        ["Primary External Images",
            values.external_primary_images],

        ["Matched Internal Images",
            values.matched_internal_images]
    ];

    const container = $("overview-stats");

    container.replaceChildren();

    for (const [label, value] of stats) {

        const card = element(
            "article",
            "glass-card"
        );

        card.append(
            element("div", "stat-value", number(value)),
            element("div", "stat-label", label)
        );

        container.appendChild(card);
    }

    const options = data.models.map(model => ({

        value: model.experiment,

        label: model.display_name

    }));

    for (const id of [

        "training-model",
        "matrix-model",
        "roc-model",
        "classwise-model"

    ]) {

        fillSelect(id, options, DEFAULT_MODEL);
    }

    fillSelect(
        "roc-class",
        [
            {
                value: "all",
                label: "All Nine Categories"
            },
            ...data.class_names.map((name, label) => ({
                value: String(label),
                label: name
            }))
        ],
        "all"
    );

    const list = $("limitations-list");

    list.replaceChildren();

    for (const limitation of data.limitations) {

        list.appendChild(
            element("li", "", limitation)
        );
    }

    $("research-provenance").textContent =
        `Research schema: ${data.schema_version} · ` +
        `Exported: ${new Date(
            data.generated_at
        ).toLocaleString()} · Original aggregate results`;
}


// ==========================================
// 4. MODEL COMPARISON
// ==========================================

function renderComparison() {

    const cohort = $("comparison-cohort").value;

    const metric = $("comparison-metric").value;

    const rows = comparisonData[cohort];

    const descriptions = {

        internal:
            "655 internal test images · Nine reference classes",

        matched_internal:
            "534 matched internal images · Four reference classes",

        external:
            "4,615 primary external images · Four reference classes"
    };

    $("comparison-description").textContent =
        `${descriptions[cohort]} · Nine model outputs`;

    renderBars(
        "comparison-chart",
        rows.map(row => ({
            label: row.model,
            value: row[metric],
            color: row.experiment === DEFAULT_MODEL
                ? "#14b8a6"
                : "#0891b2"
        }))
    );

    const best = [...rows].sort(
        (a, b) => b[metric] - a[metric]
    )[0];

    $("comparison-finding").textContent =
        `Highest observed ${METRIC_NAMES[metric]}: ` +
        `${best.model} — ${percent(best[metric])}. ` +
        "This ranking does not establish statistical superiority.";

    renderTable(
        "comparison-table",
        rows,
        [
            {key: "model", label: "Model"},
            {key: "images", label: "Images", format: number},
            {key: "accuracy", label: "Accuracy", format: percent},
            {key: "macro_precision", label: "Precision", format: percent},
            {key: "macro_recall", label: "Recall", format: percent},
            {key: "macro_f1", label: "Macro F1", format: percent},
            {key: "weighted_f1", label: "Weighted F1", format: percent},
            {key: "macro_roc_auc", label: "ROC-AUC", format: decimal},
            {key: "cohen_kappa", label: "Kappa", format: decimal},
            {key: "mcc", label: "MCC", format: decimal}
        ]
    );
}


// ==========================================
// 5. TRAINING HISTORY
// ==========================================

function findColumn(rows, candidates) {

    return candidates.find(
        key => rows.some(row =>
            Number.isFinite(row[key])
        )
    );
}


function historySeries(
    rows,
    key,
    label,
    color
) {

    return {
        label,
        color,
        points: rows.filter(
            row =>
                Number.isFinite(row.epoch) &&
                Number.isFinite(row[key])
        ).map(row => ({
            x: row.epoch,
            y: row[key]
        }))
    };
}


function renderTraining(data) {

    const rows = data.history;

    $("training-summary").textContent =
        `${modelName(data.experiment)} · ` +
        `${data.environment} · ` +
        `${data.epochs} recorded epochs · ` +
        `Selected epoch: ${data.best_epoch}`;

    const trainAccuracy = findColumn(
        rows,
        ["train_accuracy", "train_acc"]
    );

    const valAccuracy = findColumn(
        rows,
        [
            "val_accuracy",
            "validation_accuracy",
            "val_acc"
        ]
    );

    const accuracySeries = [

        historySeries(
            rows,
            trainAccuracy,
            "Training",
            COLORS[0]
        ),

        historySeries(
            rows,
            valAccuracy,
            "Validation",
            COLORS[1]
        )
    ];

    // Preserve original accuracy units rather than
    // silently converting uncertain historical data.

    renderLineChart(
        "accuracy-chart",
        accuracySeries,
        {
            title: "Recorded training accuracy",
            xLabel: "Epoch",
            yLabel: "Accuracy (recorded units)",
            bestEpoch: data.best_epoch
        }
    );

    const validationLoss = findColumn(
        rows,
        ["val_loss", "validation_loss"]
    );

    renderLineChart(
        "loss-chart",
        [
            historySeries(
                rows,
                "train_loss",
                "Training Loss",
                COLORS[0]
            ),
            historySeries(
                rows,
                validationLoss,
                "Validation Loss",
                COLORS[1]
            )
        ],
        {
            title: "Training and validation loss",
            xLabel: "Epoch",
            yLabel: "Loss",
            bestEpoch: data.best_epoch
        }
    );

    const columns = Object.keys(rows[0]).map(key => ({

        key,

        label: humanize(key),

        format: key === "epoch"
            ? number
            : value => decimal(value, 6)

    }));

    renderTable(
        "training-table",
        rows,
        columns
    );
}


function loadTraining() {

    const experiment = $("training-model").value;

    $("accuracy-chart").replaceChildren();

    $("loss-chart").replaceChildren();

    $("training-table").replaceChildren();

    $("training-summary").textContent =
        "Loading selected experiment...";

    return guardedLoad(
        "training",
        `/training/${encodeURIComponent(experiment)}`,
        renderTraining
    );
}


// ==========================================
// 6. CONFUSION MATRICES
// ==========================================

function renderMatrix() {

    if (!matrixData) return;

    const data = matrixData;

    const normalized =
        $("matrix-mode").value === "normalized";

    const container = $("matrix-container");

    container.replaceChildren();

    const table = element(
        "table",
        "matrix-table"
    );

    const header = element("tr");

    header.appendChild(
        element("th", "", "Reference / Prediction")
    );

    for (const name of data.predicted_classes) {

        header.appendChild(
            element("th", "", name)
        );
    }

    table.appendChild(header);

    const maximum = Math.max(
        1,
        ...data.matrix.flat()
    );

    let correct = 0;

    data.matrix.forEach((row, rowIndex) => {

        const tr = element("tr");

        const className =
            data.reference_classes[rowIndex];

        tr.appendChild(
            element("th", "", className)
        );

        const total = row.reduce(
            (sum, count) => sum + count,
            0
        );

        row.forEach((count, columnIndex) => {

            const predictedName =
                data.predicted_classes[columnIndex];

            const fraction = total
                ? count / total
                : 0;

            const intensity = normalized
                ? fraction
                : count / maximum;

            const cell = element(
                "td",
                "",
                normalized
                    ? percent(fraction)
                    : count
            );

            cell.style.background =
                `rgba(34, 211, 238, ${
                    0.04 + intensity * 0.85
                })`;

            cell.style.color =
                intensity > 0.6
                    ? "#04131c"
                    : "#e2e8f0";

            cell.title =
                `${className} → ${predictedName}: ` +
                `${count} images (${percent(fraction)})`;

            if (className === predictedName) {

                correct += count;

                cell.style.outline =
                    "1px solid #34d399";
            }

            tr.appendChild(cell);
        });

        table.appendChild(tr);
    });

    container.appendChild(table);

    $("matrix-summary").textContent =
        `${modelName(data.experiment)} · ` +
        `${data.images.toLocaleString()} images · ` +
        `${data.reference_classes.length} × ` +
        `${data.predicted_classes.length} matrix · ` +
        `Correct: ${correct} · ` +
        `Accuracy: ${percent(correct / data.images)}`;
}


function loadMatrix() {

    const experiment = $("matrix-model").value;

    const cohort = $("matrix-cohort").value;

    matrixData = null;

    $("matrix-container").replaceChildren();

    $("matrix-summary").textContent =
        "Loading confusion matrix...";

    return guardedLoad(
        "matrix",
        `/confusion/${encodeURIComponent(experiment)}` +
        `?cohort=${encodeURIComponent(cohort)}`,
        data => {

            matrixData = data;

            renderMatrix();
        }
    );
}


// ==========================================
// 7. ROC CURVES
// ==========================================

function renderROC() {

    if (!rocData) return;

    const selectedClass = $("roc-class").value;

    const curves = rocData.curves.filter(
        curve =>
            selectedClass === "all" ||
            String(curve.label) === selectedClass
    );

    const series = curves.map(curve => ({

        label:
            `${curve.class_name} ` +
            `(AUC ${curve.auc.toFixed(3)})`,

        color: COLORS[curve.label],

        points: curve.fpr.map((value, index) => ({
            x: value,
            y: curve.tpr[index]
        }))
    }));

    series.push({

        label: "Random reference",

        color: "#64748b",

        dashed: true,

        points: [
            {x: 0, y: 0},
            {x: 1, y: 1}
        ]
    });

    renderLineChart(
        "roc-chart",
        series,
        {
            title: `ROC curves — ${
                modelName(rocData.experiment)
            }`,
            xmin: 0,
            xmax: 1,
            ymin: 0,
            ymax: 1,
            xLabel: "False Positive Rate",
            yLabel: "True Positive Rate"
        }
    );
}


function loadROC() {

    const experiment = $("roc-model").value;

    rocData = null;

    $("roc-chart").textContent =
        "Loading ROC curves...";

    return guardedLoad(
        "roc",
        `/roc/${encodeURIComponent(experiment)}`,
        data => {

            rocData = data;

            renderROC();
        }
    );
}


// ==========================================
// 8. GENERALIZATION ANALYSIS
// ==========================================

function renderGeneralization() {

    const metric =
        $("generalization-metric").value;

    const container = $("generalization-chart");

    container.replaceChildren();

    addLegend(container, [

        {
            label: "Matched Internal",
            color: "#22d3ee"
        },

        {
            label: "Primary External",
            color: "#f59e0b"
        }
    ]);

    const rows = comparisonData.matched_internal.map(
        internal => {

            const external =
                comparisonData.external.find(
                    row =>
                        row.experiment ===
                        internal.experiment
                );

            return {
                model: internal.model,
                experiment: internal.experiment,
                internal: internal[metric],
                external: external[metric],
                difference:
                    external[metric] - internal[metric]
            };
        }
    );

    for (const row of rows) {

        const group = element(
            "div",
            "research-bar-group"
        );

        group.appendChild(
            element("strong", "", row.model)
        );

        for (const [value, color] of [

            [row.internal, "#22d3ee"],

            [row.external, "#f59e0b"]

        ]) {

            const header = element(
                "div",
                "probability-header",
                percent(value)
            );

            const track = element(
                "div",
                "probability-track"
            );

            const fill = element(
                "div",
                "probability-fill"
            );

            fill.style.width =
                `${Math.max(
                    0,
                    Math.min(100, value * 100)
                )}%`;

            fill.style.background = color;

            track.appendChild(fill);

            group.append(header, track);
        }

        container.appendChild(group);
    }

    renderTable(
        "generalization-table",
        rows,
        [
            {key: "model", label: "Model"},
            {key: "internal", label: "Matched Internal", format: percent},
            {key: "external", label: "Primary External", format: percent},
            {
                key: "difference",
                label: "External − Internal",
                format: value =>
                    `${(value * 100).toFixed(2)} pp`
            }
        ]
    );

    const improved = rows.find(
        row => row.experiment === DEFAULT_MODEL
    );

    const baseline =
        comparisonData.majority_baseline?.accuracy;

    const baselineText =
        Number.isFinite(baseline)
            ? ` External majority-class accuracy: ${
                percent(baseline)
            }.`
            : "";

    $("generalization-finding").textContent =
        `Improved Swin ${METRIC_NAMES[metric]}: ` +
        `${percent(improved.internal)} internally versus ` +
        `${percent(improved.external)} externally. ` +
        "Strong cross-dataset generalization has not been established." +
        baselineText;
}


// ==========================================
// 9. CLASSWISE RESULTS
// ==========================================

function renderClasswise() {

    const experiment = $("classwise-model").value;

    const cohort = $("classwise-cohort").value;

    const rows = classwiseData.records.filter(
        row =>
            row.experiment === experiment &&
            row.cohort === cohort
    );

    renderTable(
        "classwise-table",
        rows,
        [
            {key: "class_name", label: "Category"},
            {key: "support", label: "Reference Support", format: number},
            {key: "predicted_count", label: "Predicted", format: number},
            {key: "precision", label: "Precision", format: percent},
            {key: "recall", label: "Recall", format: percent},
            {key: "f1_score", label: "F1", format: percent},
            {key: "specificity", label: "Specificity", format: percent},
            {key: "roc_auc", label: "ROC-AUC", format: decimal}
        ]
    );
}


// ==========================================
// 10. BOOTSTRAP CONFIDENCE INTERVALS
// ==========================================

function renderConfidence() {

    const metric = $("statistics-metric").value;

    const rows =
        statisticsData.confidence_intervals.filter(
            row => row.metric === metric
        );

    const container = $("confidence-chart");

    container.replaceChildren();

    if (!rows.length) return;

    const width = 720;

    const left = 155;

    const right = 30;

    const height = rows.length * 44 + 60;

    const minimum = Math.min(
        0,
        ...rows.map(row => row.ci_lower)
    );

    const maximum = Math.max(
        0.001,
        ...rows.map(row => row.ci_upper)
    ) * 1.12;

    const scale = value =>
        left +
        (value - minimum) /
        (maximum - minimum) *
        (width - left - right);

    const svg = svgElement(
        "svg",
        {
            viewBox: `0 0 ${width} ${height}`,
            role: "img",
            "aria-label":
                `${metric}: 95% bootstrap confidence intervals`
        }
    );

    rows.forEach((row, index) => {

        const y = 25 + index * 44;

        svg.appendChild(
            svgElement("text", {
                x: left - 12,
                y: y + 4,
                fill: "#cbd5e1",
                "font-size": 12,
                "text-anchor": "end"
            }, row.model)
        );

        svg.appendChild(
            svgElement("line", {
                x1: scale(row.ci_lower),
                y1: y,
                x2: scale(row.ci_upper),
                y2: y,
                stroke: "#67e8f9",
                "stroke-width": 4,
                "stroke-linecap": "round"
            })
        );

        const dot = svgElement("circle", {

            cx: scale(row.point_estimate),

            cy: y,

            r: 6,

            fill: "#f59e0b"

        });

        dot.appendChild(
            svgElement(
                "title",
                {},
                `${row.model}: ${
                    decimal(row.point_estimate)
                } [${decimal(row.ci_lower)}, ${
                    decimal(row.ci_upper)
                }]`
            )
        );

        svg.appendChild(dot);
    });

    for (let i = 0; i <= 5; i++) {

        const value =
            minimum + (maximum - minimum) * i / 5;

        svg.appendChild(
            svgElement("text", {
                x: scale(value),
                y: height - 20,
                fill: "#94a9bd",
                "font-size": 11,
                "text-anchor": "middle"
            }, value.toFixed(2))
        );
    }

    container.appendChild(svg);

    renderTable(
        "confidence-table",
        rows,
        [
            {key: "model", label: "Model"},
            {key: "point_estimate", label: "Estimate", format: decimal},
            {key: "ci_lower", label: "95% CI Lower", format: decimal},
            {key: "ci_upper", label: "95% CI Upper", format: decimal},
            {key: "bootstrap_repetitions", label: "Repetitions", format: number}
        ]
    );
}


function renderStatistics(data) {

    statisticsData = data;

    const metrics = [...new Set(

        data.confidence_intervals.map(
            row => row.metric
        )

    )];

    fillSelect(
        "statistics-metric",
        metrics.map(metric => ({
            value: metric,
            label:
                METRIC_NAMES[metric] ||
                humanize(metric)
        })),
        "accuracy"
    );

    renderConfidence();

    renderTable(
        "paired-table",
        data.paired_swin_comparison,
        [
            {key: "metric", label: "Metric", format: humanize},
            {key: "standard_estimate", label: "Standard", format: decimal},
            {key: "improved_estimate", label: "Improved", format: decimal},
            {key: "observed_difference", label: "Difference", format: decimal},
            {key: "ci_lower", label: "95% CI Lower", format: decimal},
            {key: "ci_upper", label: "95% CI Upper", format: decimal},
            {
                key: "ci_contains_zero",
                label: "CI Contains Zero",
                format: value =>
                    value === true ? "Yes" :
                    value === false ? "No" :
                    "N/A"
            },
            {key: "interpretation", label: "Interpretation"}
        ]
    );
}


// ==========================================
// 11. EXPLAINABILITY RESEARCH
// ==========================================

function renderExplainability(data) {

    renderTable(
        "background-table",
        data.background_activation,
        [
            {key: "model", label: "Model"},
            {key: "analysis_group", label: "Group", format: humanize},
            {key: "heatmaps", label: "Heatmaps", format: number},
            {key: "mean_background_area", label: "Background Area", format: percent},
            {key: "mean_background_activation", label: "Background Activation", format: percent},
            {key: "mean_background_enrichment", label: "Enrichment", format: decimal}
        ]
    );

    renderTable(
        "faithfulness-table",
        data.faithfulness,
        [
            {key: "model", label: "Model"},
            {key: "strategy", label: "Deletion Strategy", format: humanize},
            {key: "samples", label: "Samples", format: number},
            {key: "mean_integrated_drop", label: "Mean Integrated Drop", format: decimal},
            {key: "median_integrated_drop", label: "Median Integrated Drop", format: decimal}
        ]
    );
}


// ==========================================
// 12. APPLICATION BENCHMARKS
// ==========================================

function renderBenchmark(data) {

    const rows = data.models;

    const total = rows.reduce(
        (sum, row) => sum + row.images,
        0
    );

    const matching = rows.reduce(
        (sum, row) =>
            sum + row.matching_predictions,
        0
    );

    $("benchmark-finding").textContent =
        `${matching}/${total} matching model-image predictions ` +
        `(${percent(matching / total)} agreement). ` +
        "CPU–GPU prediction agreement is not classification accuracy.";

    const maximum = Math.max(
        ...rows.map(row => row.mean_inference_ms)
    );

    renderBars(
        "benchmark-chart",
        rows.map(row => ({
            label: row.model,
            value: row.mean_inference_ms,
            color: "#0891b2"
        })),
        {
            maximum,
            format: value =>
                `${value.toFixed(2)} ms`
        }
    );

    renderTable(
        "benchmark-table",
        rows,
        [
            {key: "model", label: "Model"},
            {key: "images", label: "Images", format: number},
            {key: "prediction_agreement", label: "CPU–GPU Agreement", format: percent},
            {key: "mean_inference_ms", label: "Mean Inference (ms)", format: value => decimal(value, 2)},
            {key: "p95_inference_ms", label: "P95 Inference (ms)", format: value => decimal(value, 2)},
            {key: "first_model_loading_ms", label: "Initial Loading (ms)", format: value => decimal(value, 2)},
            {key: "status", label: "Verification Status"}
        ]
    );
}


// ==========================================
// 13. INTERACTION HANDLERS
// ==========================================

$("comparison-cohort").addEventListener(
    "change",
    renderComparison
);

$("comparison-metric").addEventListener(
    "change",
    renderComparison
);

$("training-model").addEventListener(
    "change",
    loadTraining
);

$("matrix-model").addEventListener(
    "change",
    loadMatrix
);

$("matrix-cohort").addEventListener(
    "change",
    loadMatrix
);

$("matrix-mode").addEventListener(
    "change",
    renderMatrix
);

$("roc-model").addEventListener(
    "change",
    loadROC
);

$("roc-class").addEventListener(
    "change",
    renderROC
);

$("generalization-metric").addEventListener(
    "change",
    renderGeneralization
);

$("statistics-metric").addEventListener(
    "change",
    renderConfidence
);

$("classwise-model").addEventListener(
    "change",
    renderClasswise
);

$("classwise-cohort").addEventListener(
    "change",
    renderClasswise
);


// ==========================================
// 14. AUTHENTICATION AND LOGOUT
// ==========================================

$("logout-button").addEventListener(
    "click",
    async () => {

        const button = $("logout-button");

        button.disabled = true;

        try {

            const response = await fetch(
                "/api/auth/logout",
                {
                    method: "POST",
                    credentials: "same-origin"
                }
            );

            if (
                response.ok ||
                response.status === 401
            ) {

                cache.clear();

                window.location.replace("/login");

                return;
            }

            throw new Error("Logout failed.");

        } catch (error) {

            showMessage(error.message);

            button.disabled = false;
        }
    }
);


window.addEventListener("pageshow", event => {

    if (event.persisted) {

        window.location.reload();
    }
});


// ==========================================
// 15. INITIALIZE RESEARCH DASHBOARD
// ==========================================

async function initializeResearch() {

    try {

        const [

            overview,

            comparison,

            statistics,

            explainability,

            benchmark,

            classwise

        ] = await Promise.all([

            fetchResearch("/overview"),

            fetchResearch("/comparison"),

            fetchResearch("/statistics"),

            fetchResearch("/explainability"),

            fetchResearch("/benchmark"),

            fetchResearch("/classwise")
        ]);

        overviewData = overview;

        comparisonData = comparison;

        classwiseData = classwise;

        renderOverview(overview);

        renderComparison();

        renderGeneralization();

        renderStatistics(statistics);

        renderExplainability(explainability);

        renderBenchmark(benchmark);

        const cohorts = [...new Set(

            classwise.records.map(
                row => row.cohort
            )

        )];

        fillSelect(
            "classwise-cohort",
            cohorts.map(cohort => ({
                value: cohort,
                label: humanize(cohort)
            })),
            "external_primary"
        );

        renderClasswise();

        await Promise.all([

            loadTraining(),

            loadMatrix(),

            loadROC()
        ]);

        $("research-content").hidden = false;

    } catch (error) {

        showMessage(error.message);

    } finally {

        $("research-loading").hidden = true;
    }
}


initializeResearch();

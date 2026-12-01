
"use strict";

const historyList =
    document.getElementById("history-list");

const historyMessage =
    document.getElementById("history-message");


function createElement(tag, text, className) {

    const node = document.createElement(tag);

    if (text !== undefined) {
        node.textContent = text;
    }

    if (className) {
        node.className = className;
    }

    return node;
}


async function request(url, options = {}) {

    const response = await fetch(url, {
        credentials: "same-origin",
        cache: "no-store",
        ...options
    });

    if (response.status === 401) {

        window.location.replace("/login");

        throw new Error("Session expired.");
    }

    if (!response.ok) {

        throw new Error("Request failed.");
    }

    return response.json();
}


async function loadHistory() {

    historyMessage.textContent = "";

    try {

        const data = await request("/api/history");

        historyList.replaceChildren();

        if (!data.analyses.length) {

            historyList.appendChild(
                createElement(
                    "p",
                    "No saved analyses yet.",
                    "muted"
                )
            );

            return;
        }

        for (const record of data.analyses) {

            const card = createElement(
                "article",
                undefined,
                "glass-card feature-card"
            );

            const image = createElement("img");

            image.src =
                `/api/history/${record.id}/image`;

            image.alt = "Saved retinal image";

            image.loading = "lazy";

            image.style.width = "100%";

            image.style.height = "200px";

            image.style.objectFit = "contain";

            const category = createElement(
                "h3",
                record.predicted_class
            );

            const model = createElement(
                "p",
                record.model,
                "muted"
            );

            const probability = createElement(
                "strong",
                `Model probability: ${
                    (record.top_probability * 100)
                    .toFixed(2)
                }%`
            );

            const date = createElement(
                "p",
                new Date(
                    record.created_at * 1000
                ).toLocaleString(),
                "muted"
            );

            const details = createElement("details");

            details.appendChild(
                createElement(
                    "summary",
                    "View all probabilities"
                )
            );

            for (const item of record.probabilities) {

                details.appendChild(
                    createElement(
                        "p",
                        `${item.class_name}: ${
                            (item.probability * 100)
                            .toFixed(2)
                        }%`,
                        "muted"
                    )
                );
            }

            const remove = createElement(
                "button",
                "Delete Analysis",
                "btn btn-outline"
            );

            remove.addEventListener(
                "click",
                async () => {

                    if (!confirm(
                        "Delete this saved analysis?"
                    )) {
                        return;
                    }

                    remove.disabled = true;

                    try {

                        await request(
                            `/api/history/${record.id}`,
                            {method: "DELETE"}
                        );

                        await loadHistory();

                    } catch (error) {

                        historyMessage.textContent =
                            error.message;

                        remove.disabled = false;
                    }
                }
            );

            card.append(
                image,
                category,
                model,
                probability,
                date,
                details,
                remove
            );

            historyList.appendChild(card);
        }

    } catch (error) {

        historyMessage.textContent = error.message;
    }
}


document.getElementById("logout-button")
    .addEventListener("click", async () => {

        try {

            await request("/api/auth/logout", {
                method: "POST"
            });

            historyList.replaceChildren();

            window.location.replace("/login");

        } catch (error) {

            historyMessage.textContent = error.message;
        }
    });


window.addEventListener("pageshow", event => {

    if (event.persisted) {

        window.location.reload();
    }
});


loadHistory();

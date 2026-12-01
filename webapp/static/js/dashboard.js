
"use strict";

const welcomeTitle = document.getElementById(
    "welcome-title"
);

const userEmail = document.getElementById(
    "user-email"
);

const logoutButton = document.getElementById(
    "logout-button"
);

const messageBox = document.getElementById(
    "message"
);


function showError(message) {

    messageBox.textContent = message;
    messageBox.className = "message error";
}


async function loadDashboard() {

    try {

        const response = await fetch("/api/auth/me", {

            credentials: "same-origin",

            cache: "no-store"
        });

        if (response.status === 401) {

            window.location.replace("/login");

            return;
        }

        if (!response.ok) {

            throw new Error(
                "Unable to load your account."
            );
        }

        const user = await response.json();

        welcomeTitle.textContent = (
            `Welcome, ${user.full_name}`
        );

        userEmail.textContent = user.email;

    } catch (error) {

        welcomeTitle.textContent = "Workspace unavailable";

        showError(error.message);
    }

}


logoutButton.addEventListener("click", async () => {

    logoutButton.disabled = true;

    try {

        const response = await fetch("/api/auth/logout", {

            method: "POST",

            credentials: "same-origin"
        });

        if (!response.ok) {

            throw new Error("Logout failed.");
        }

        window.location.replace("/login");

    } catch (error) {

        showError(error.message);

        logoutButton.disabled = false;
    }

});


loadDashboard();


window.addEventListener("pageshow", event => {

    if (event.persisted) {

        loadDashboard();
    }

});

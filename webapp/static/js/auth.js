
"use strict";

const loginForm = document.getElementById("login-form");

const registerForm = document.getElementById("register-form");

const messageBox = document.getElementById("message");


function showMessage(text, type = "error") {

    if (!messageBox) return;

    messageBox.textContent = text;

    messageBox.className = `message ${type}`;
}


async function sendRequest(endpoint, payload) {

    const response = await fetch(endpoint, {
        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        credentials: "same-origin",

        body: JSON.stringify(payload)
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {

        if (response.status === 422) {

            throw new Error(
                "Please check the information you entered."
            );
        }

        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : "Request failed. Please try again."
        );
    }

    return data;
}


// ==========================================
// LOGIN
// ==========================================

if (loginForm) {

    loginForm.addEventListener("submit", async event => {

        event.preventDefault();

        const button = loginForm.querySelector(
            'button[type="submit"]'
        );

        const email = document.getElementById(
            "email"
        ).value.trim();

        const password = document.getElementById(
            "password"
        ).value;

        button.disabled = true;
        button.textContent = "Signing in...";

        showMessage("");

        try {

            await sendRequest(
                "/api/auth/login",
                { email, password }
            );

            showMessage(
                "Login successful. Opening workspace...",
                "success"
            );

            window.location.replace("/dashboard");

        } catch (error) {

            showMessage(error.message);

        } finally {

            button.disabled = false;
            button.textContent = "Sign In";
        }

    });

}


// ==========================================
// REGISTRATION
// ==========================================

if (registerForm) {

    registerForm.addEventListener("submit", async event => {

        event.preventDefault();

        const button = registerForm.querySelector(
            'button[type="submit"]'
        );

        const fullName = document.getElementById(
            "full-name"
        ).value.trim();

        const email = document.getElementById(
            "email"
        ).value.trim();

        const password = document.getElementById(
            "password"
        ).value;

        const confirmPassword = document.getElementById(
            "confirm-password"
        ).value;

        if (password !== confirmPassword) {

            showMessage("Passwords do not match.");

            return;
        }

        button.disabled = true;
        button.textContent = "Creating account...";

        showMessage("");

        try {

            await sendRequest(
                "/api/auth/register",
                {
                    full_name: fullName,
                    email,
                    password
                }
            );

            registerForm.reset();

            showMessage(
                "Account created successfully. Redirecting...",
                "success"
            );

            setTimeout(() => {

                window.location.replace("/login");

            }, 1200);

        } catch (error) {

            showMessage(error.message);

        } finally {

            button.disabled = false;
            button.textContent = "Create Account";
        }

    });

}


import os
import sys
import json
import time
import subprocess

from pathlib import Path

from datetime import datetime, timezone


# ==========================================
# REGRESSION CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

RUN_ID = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S%fZ")

OUTPUT_DIR = (
    ROOT
    / "backups"
    / "webapp_regression"
    / RUN_ID
)

TIMEOUT_SECONDS = 600


TEST_SUITES = [
    {
    "name": "Analysis History",
    "module": "webapp.tests.test_history",
    "marker": "ANALYSIS HISTORY TEST PASSED!",
    "checks": 13
},

    {
        "name": "Authentication",
        "module": "webapp.tests.test_auth",
        "marker": "AUTHENTICATION INTEGRATION PASSED!",
        "checks": 12
    },

    {
        "name": "Prediction API",
        "module": "webapp.tests.test_prediction",
        "marker": "PREDICTION API INTEGRATION PASSED!",
        "checks": 14
    },

    {
        "name": "Grad-CAM API",
        "module": "webapp.tests.test_explainability",
        "marker": "GRAD-CAM API INTEGRATION PASSED!",
        "checks": 13
    },

    {
        "name": "Research Analytics API",
        "module": "webapp.tests.test_research",
        "marker": "RESEARCH API INTEGRATION PASSED!",
        "checks": 19
    },

    {
        "name": "PDF Report API",
        "module": "webapp.tests.test_reports",
        "marker": "PDF REPORT API INTEGRATION PASSED!",
        "checks": 19
    },

    {
        "name": "Authentication Security",
        "module": "webapp.tests.test_rate_limiter",
        "marker": "AUTHENTICATION SECURITY TEST PASSED!",
        "checks": 12
    },

    {
        "name": "Upload Security",
        "module": "webapp.tests.test_upload_security",
        "marker": "UPLOAD SECURITY TEST PASSED!",
        "checks": 14
    },

    {
        "name": "Privacy and Session Security",
        "module": "webapp.tests.test_privacy",
        "marker": "PRIVACY AND SESSION SECURITY TEST PASSED!",
        "checks": 12
    },

    {
        "name": "Resource Management",
        "module": "webapp.tests.test_resource_management",
        "marker": "RESOURCE MANAGEMENT TEST PASSED!",
        "checks": 7
    }
]


# ==========================================
# TEST ENVIRONMENT
# ==========================================

def create_test_environment():

    environment = os.environ.copy()

    environment.update({

        "RETINAAI_ENV": "development",

        "RETINAAI_ORIGIN":
            "http://127.0.0.1:8000",

        "RETINAAI_SECURE_COOKIE": "0",

        "RETINAAI_ALLOW_REMOTE": "0",

        "PYTHONUTF8": "1",

        "PYTHONUNBUFFERED": "1"
    })

    environment.pop("PYTHONOPTIMIZE", None)

    return environment


# ==========================================
# EXECUTE INDIVIDUAL TEST SUITE
# ==========================================

def run_suite(suite, index):

    print("\n" + "=" * 65)

    print(
        f"[{index}/{len(TEST_SUITES)}] "
        f"{suite['name']}"
    )

    print("=" * 65)

    module = suite["module"]

    log_path = OUTPUT_DIR / (
        f"{index:02d}_{module.split('.')[-1]}.log"
    )

    start = time.perf_counter()

    output = ""

    return_code = None

    status = "FAILED"

    reason = None

    try:

        result = subprocess.run(

            [
                sys.executable,
                "-m",
                module
            ],

            cwd=ROOT,

            env=create_test_environment(),

            capture_output=True,

            text=True,

            encoding="utf-8",

            errors="replace",

            timeout=TIMEOUT_SECONDS
        )

        output = result.stdout

        if result.stderr:

            output += (
                "\n--- STDERR ---\n"
                + result.stderr
            )

        return_code = result.returncode

        if return_code != 0:

            reason = (
                f"Process returned exit code "
                f"{return_code}."
            )

        elif suite["marker"] not in result.stdout:

            reason = (
                "Expected completion marker missing."
            )

        else:

            status = "PASSED"

    except subprocess.TimeoutExpired as error:

        status = "TIMEOUT"

        reason = (
            f"Test exceeded "
            f"{TIMEOUT_SECONDS} seconds."
        )

        output = error.stdout or ""

        if isinstance(output, bytes):

            output = output.decode(
                "utf-8",
                errors="replace"
            )

        stderr = error.stderr or ""

        if isinstance(stderr, bytes):

            stderr = stderr.decode(
                "utf-8",
                errors="replace"
            )

        output += "\n" + stderr

    except Exception as error:

        reason = str(error)

        output = reason

    duration = time.perf_counter() - start

    log_path.write_text(
        output,
        encoding="utf-8"
    )

    print(output)

    print("Suite status:", status)

    print(f"Execution time: {duration:.2f} seconds")

    print("Log file:", log_path.name)

    return {

        "name": suite["name"],

        "module": module,

        "status": status,

        "return_code": return_code,

        "expected_checks": suite["checks"],

        "checks_in_passed_suite": (
            suite["checks"]
            if status == "PASSED"
            else 0
        ),

        "duration_seconds": round(duration, 3),

        "log_file": log_path.name,

        "failure_reason": reason
    }


# ==========================================
# COMPLETE REGRESSION PIPELINE
# ==========================================

def run_regression():

    if not __debug__:

        raise RuntimeError(
            "Regression tests require assertions enabled."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    start = time.perf_counter()

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    print("=" * 65)
    print("RETINAAI COMPLETE REGRESSION PIPELINE")
    print("=" * 65)

    print("Python:", sys.version.split()[0])

    print("Project root:", ROOT)

    print("Test suites:", len(TEST_SUITES))

    print("Execution mode: Sequential")

    print("Device: CPU")

    print("Remote loading: Disabled")

    print("Run ID:", RUN_ID)

    results = []

    for index, suite in enumerate(
        TEST_SUITES,
        start=1
    ):

        result = run_suite(
            suite,
            index
        )

        results.append(result)

    passed = sum(
        row["status"] == "PASSED"
        for row in results
    )

    failed = len(results) - passed

    expected_checks = sum(
        row["expected_checks"]
        for row in results
    )

    passed_suite_checks = sum(
        row["checks_in_passed_suite"]
        for row in results
    )

    total_duration = (
        time.perf_counter() - start
    )

    summary = {

        "application": "RetinaAI",

        "version": "2.0.0",

        "run_id": RUN_ID,

        "started_at": started_at,

        "finished_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "python_version": sys.version.split()[0],

        "device": "cpu",

        "execution_mode": "sequential",

        "total_suites": len(results),

        "passed_suites": passed,

        "failed_suites": failed,

        "expected_checks": expected_checks,

        "checks_in_passed_suites":
            passed_suite_checks,

        "total_duration_seconds":
            round(total_duration, 3),

        "overall_status": (
            "PASSED"
            if failed == 0
            else "FAILED"
        ),

        "results": results
    }

    summary_path = (
        OUTPUT_DIR / "regression_summary.json"
    )

    summary_path.write_text(

        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FINAL REGRESSION SUMMARY")
    print("=" * 65)

    for row in results:

        print(
            f"{row['name']:<32}"
            f"{row['status']:<10}"
            f"{row['duration_seconds']:.2f}s"
        )

    print("-" * 65)

    print(
        "Passed suites:",
        passed,
        "/",
        len(results)
    )

    print("Failed suites:", failed)

    print(
        "Checks in passed suites:",
        passed_suite_checks,
        "/",
        expected_checks
    )

    print(
        "Total execution time:",
        f"{total_duration:.2f} seconds"
    )

    print("Results directory:", OUTPUT_DIR)

    print("Summary file:", summary_path)

    if failed == 0:

        print("\nCOMPLETE REGRESSION PIPELINE PASSED!")

        return 0

    print("\nREGRESSION PIPELINE FAILED!")

    return 1


if __name__ == "__main__":

    sys.exit(run_regression())

"""Validate a sample booking and run local fitted booking pipelines."""

import calendar
import logging
from datetime import date
from functools import lru_cache
from math import isfinite

import joblib
import numpy as np
import pandas as pd

from src.dashboard_roster import MODEL_SPECS
from src.preprocessing import ROOT, Configuration, get_clustering_data, load_clean_data


DEFAULT_BOOKING = {
    "LeadTime": 88,
    "ArrivalDateYear": 2017,
    "ArrivalDateMonth": "July",
    "ArrivalDateWeekNumber": 30,
    "ArrivalDateDayOfMonth": 25,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 3,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Meal": "BB",
    "Country": "PRT",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "DepositType": "No Deposit",
    "Agent": "9",
    "Company": None,
    "CustomerType": "Transient",
    "ADR": 110.0,
}

LOG = logging.getLogger(__name__)
NULLABLE_FIELDS = {"Children", "Country", "Agent", "Company"}
MONTHS = list(calendar.month_name)[1:]


def _booking_frame(values):
    if not isinstance(values, dict):
        raise ValueError("Enter a booking as a JSON object.")

    unknown = values.keys() - DEFAULT_BOOKING.keys()
    if unknown:
        raise ValueError(f"Unknown booking field: {', '.join(sorted(map(str, unknown)))}.")
    booking = DEFAULT_BOOKING | values
    for field, default in DEFAULT_BOOKING.items():
        value = booking[field]
        if field in NULLABLE_FIELDS and (
            value is None or (isinstance(value, str) and value.strip().upper() in {"", "NULL"})
        ):
            booking[field] = np.nan
            continue

        if field == "IsRepeatedGuest" and isinstance(value, bool):
            value = int(value)

        if isinstance(default, (int, float)):
            try:
                if not isinstance(value, (int, float, str)) or isinstance(value, bool):
                    raise ValueError
                number = float(value)
                if not isfinite(number) or number < 0:
                    raise ValueError
                if isinstance(default, int):
                    if not number.is_integer() or number > 2_147_483_647:
                        raise ValueError
                    number = int(number)
            except (ValueError, OverflowError):
                kind = "a non-negative whole number" if isinstance(default, int) else "a finite non-negative number"
                raise ValueError(f"{field} must be {kind}.") from None
            booking[field] = number
        else:
            if field in {"Agent", "Company"} and isinstance(value, int) and not isinstance(value, bool):
                value = str(value)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string.")
            booking[field] = value.strip()

    if booking["IsRepeatedGuest"] not in (0, 1):
        raise ValueError("IsRepeatedGuest must be 0 or 1.")
    if not 1 <= booking["ArrivalDateWeekNumber"] <= 53:
        raise ValueError("ArrivalDateWeekNumber must be between 1 and 53.")
    if not 1000 <= booking["ArrivalDateYear"] <= 9999:
        raise ValueError("ArrivalDateYear must be a four-digit year.")
    month = booking["ArrivalDateMonth"].title()
    try:
        date(booking["ArrivalDateYear"], MONTHS.index(month) + 1, booking["ArrivalDateDayOfMonth"])
    except ValueError:
        raise ValueError("Enter a valid arrival date using the full month name.") from None
    booking["ArrivalDateMonth"] = month
    if booking["Adults"] == booking["Children"] == booking["Babies"] == 0:
        raise ValueError("Enter at least one guest.")
    return pd.DataFrame([booking])


@lru_cache(maxsize=32)
def _load_pipeline(path, modified_at, size):
    # mtime and size refresh the cache when a training run replaces an artifact.
    return joblib.load(path)


@lru_cache(maxsize=2)
def _legacy_adr_cap(source_modified_at):
    # The older GMM runners capped the cleaned H2 data before fitting.
    settings = Configuration["clustering"]
    return load_clean_data()["ADR"].quantile(settings["adr_cap_quantile"])


def _prediction(path, frame, task):
    info = path.stat()
    artifact = _load_pipeline(path, info.st_mtime_ns, info.st_size)
    threshold = None
    if isinstance(artifact, dict):
        estimator = artifact["estimator"]
        threshold = artifact.get("threshold")
    else:
        estimator = artifact

    if task == "Clustering":
        clustering_inputs = get_clustering_data(frame, cap_adr=False)
        frame = frame.assign(MarketSegment=clustering_inputs["MarketSegment"])
        if "adr_cap" not in estimator.named_steps:
            source = ROOT / "data" / "raw" / "H2.csv"
            frame = frame.assign(ADR=frame["ADR"].clip(upper=_legacy_adr_cap(source.stat().st_mtime_ns)))

    model_input = frame.loc[:, getattr(estimator, "feature_names_in_", frame.columns)]
    if task == "Regression":
        return {"prediction": float(estimator.predict(model_input)[0])}

    if task == "Classification":
        canceled_index = list(estimator.classes_).index(1)
        probability = float(estimator.predict_proba(model_input)[0, canceled_index])
        if threshold is None:
            label = int(estimator.predict(model_input)[0])
            threshold = float(getattr(estimator, "best_threshold_", 0.5))
        else:
            label = int(probability >= threshold)
        return {"prediction": label, "probability": probability, "threshold": threshold}

    label = int(estimator.predict(model_input)[0])
    result = {"prediction": label}
    if hasattr(estimator, "predict_proba"):
        result["probability"] = float(estimator.predict_proba(model_input)[0, label])
    return result


def predict_booking(values):
    """Run each installed baseline and tuned model on the same sample booking.

    Missing and unreadable artifacts are reported for their model variants
    while the other fitted models can still return predictions.
    """
    frame = _booking_frame(values)
    results = []
    for model_id, name, task, before, after in MODEL_SPECS:
        for variant, filename in (("Before tuning", before), ("After tuning", after)):
            path = ROOT / "artifacts" / filename
            result = {
                "id": model_id, "model": name, "task": task, "variant": variant,
                "available": path.is_file(),
            }
            if not result["available"]:
                result["error"] = "This fitted model is missing. Generate its artifact using the README setup."
            else:
                try:
                    prediction = _prediction(path, frame, task)
                    if not all(isfinite(value) for value in prediction.values()):
                        raise ValueError("Fitted model returned a non-finite result.")
                    result.update(prediction)
                except Exception:
                    LOG.exception("Failed to run local artifact %s", filename)
                    result["error"] = "This fitted model could not run. Regenerate its artifact and try again."
            results.append(result)
    return results

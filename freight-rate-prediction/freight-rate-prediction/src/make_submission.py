"""Train the final model on ALL labelled data and write the submission files.

    python -m src.make_submission

Writes:
  validation_predictions.csv                 (load_id,predicted_rate - 12,000 rows)
  data/december_chart_inputs_predicted.csv   (7 original columns, predicted_rate filled)
then run the official scorer (see README).
"""
import numpy as np
import pandas as pd

from . import pipeline
from .cleaning import repair_features
from .config import DATA, DEC_CSV, ROOT, TARGET, TEMPLATE_CSV, TRAIN_CSV, VALID_CSV


def city_coords(*frames):
    """pickup/delivery city -> lat/lon (constant per city in the data)."""
    parts = []
    for d in frames:
        parts.append(d[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(d[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def main():
    train = repair_features(pd.read_csv(TRAIN_CSV))
    valid = repair_features(pd.read_csv(VALID_CSV))

    fitted = pipeline.fit(train, model="blend", fset="core+geo", clean_labels=True)
    print(f"trained on {len(train) - fitted.n_dropped:,} rows ({fitted.n_dropped} corrupted labels dropped); "
          f"recent level = {fitted.level:+.4f} (log), last train date = {fitted.last_date.date()}")

    # ---- 12,000 validation predictions -------------------------------------------------
    pred = pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": pipeline.predict(fitted, valid).round(2)})
    template = pd.read_csv(TEMPLATE_CSV)
    assert list(template.load_id) == list(pred.load_id), "template order differs from validation.csv"
    pred.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(pred.predicted_rate.describe().round(1).to_dict())

    # ---- December chart (fixed lane; only the date changes) -----------------------------
    dec = pd.read_csv(DEC_CSV)
    xy = city_coords(train, valid)
    d = dec.copy()
    d["date"] = pd.to_datetime(d["date"])
    for side in ["pickup", "delivery"]:
        d[f"{side}_lat"], d[f"{side}_lon"] = xy.loc[d[side], "lat"].to_numpy(), xy.loc[d[side], "lon"].to_numpy()
    # unused by the chosen model, but repair_features / build_features expect these columns
    d["market_index"], d["quote_signal"] = np.nan, np.nan
    d = repair_features(d)
    dec["predicted_rate"] = pipeline.predict(fitted, d).round(2)
    out = DATA / "december_chart_inputs_predicted.csv"
    dec.to_csv(out, index=False)
    print(dec[["date", "predicted_rate"]].iloc[[0, 15, 30]].to_string(index=False))


if __name__ == "__main__":
    main()

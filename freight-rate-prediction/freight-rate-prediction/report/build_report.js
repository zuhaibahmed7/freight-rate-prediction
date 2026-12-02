// Builds report/Freight_Rate_Report.docx  (run: node report/build_report.js from repo root)
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, LevelFormat, BorderStyle, HeadingLevel, PageNumber, Footer,
} = require("docx");

const FONT = "Arial", W = 9360, TEAL = "064A56";
const p = (text, o = {}) => new Paragraph({ spacing: { after: 100, line: 276 }, ...o,
  children: Array.isArray(text) ? text : [new TextRun({ text, font: FONT, size: 21, ...(o.run || {}) })] });
const r = (text, o = {}) => new TextRun({ text, font: FONT, size: 21, ...o });
const bullet = (parts) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 60, line: 270 },
  children: (Array.isArray(parts) ? parts : [parts]).map((t) => (typeof t === "string" ? r(t) : t)) });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const img = (path, wpx, hpx, caption) => [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 40 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path), transformation: { width: wpx, height: hpx },
      altText: { title: caption, description: caption, name: caption } })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: [new TextRun({ text: caption, font: FONT, size: 17, italics: true, color: "455A60" })] }),
];

const border = { style: BorderStyle.SINGLE, size: 4, color: "C9D3D6" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, header, rows, boldFirstCol = false, hi = -1) {
  const cell = (t, w, isH, ri, ci) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: isH ? { fill: TEAL, type: ShadingType.CLEAR, color: "auto" }
      : ri === hi ? { fill: "E3F0F2", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ spacing: { after: 0 }, children: [new TextRun({ text: String(t), font: FONT, size: 18,
      bold: isH || (boldFirstCol && ci === 0) || ri === hi, color: isH ? "FFFFFF" : "000000" })] })],
  });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths, rows: [
    new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, widths[i], true, -1, i)) }),
    ...rows.map((row, ri) => new TableRow({ cantSplit: true, children: row.map((t, i) => cell(t, widths[i], false, ri, i)) })),
  ] });
}
const gap = () => new Paragraph({ spacing: { after: 120 }, children: [] });

const c = [];
c.push(new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "Freight Rate Prediction", font: FONT, size: 40, bold: true, color: TEAL })] }));
c.push(new Paragraph({ spacing: { after: 200 }, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: TEAL, space: 4 } },
  children: [new TextRun({ text: "Approach, validation strategy and December chart  |  Machine Learning Engineer assessment", font: FONT, size: 22, color: "455A60" })] }));

c.push(h1("1. Summary"));
c.push(p("The task is to predict posted_rate (US$) for 12,000 future loads (Nov–Dec 2025) from 48,000 labelled loads (Jan–Oct 2025). The final model is a 50/50 blend of LightGBM and a smooth ridge model on log(rate), using distance, equipment, weight and geography only, trained after removing 677 corrupted labels, with a small decaying correction for the most recent price level."));
c.push(table([4200, 2580, 2580], ["Out-of-time backtest (61-day forecasts, 4 origins)", "Clean-label rows", "All rows (incl. corrupted)"], [
  ["MAPE", "2.43%", "4.71%"], ["Median APE", "2.05%", "2.08%"], ["MAE", "$58.4", "$112.6"], ["RMSE", "$86.4", "$637.2"],
  ["Unseen-city hold-out MAPE", "2.08%", "–"],
], true));
c.push(p([r("Reading the table: ", { bold: true, size: 20 }), r("about 1.4% of labels are corrupted by a 2.2–4.7× factor (up or down) and cannot be predicted, so they dominate RMSE on ‘all rows’ (median APE is unaffected). The noise floor on clean rows is roughly 4–5% per load, so ~2.4% MAPE is a strong result.", { size: 20 })], { spacing: { before: 100, after: 100 } }));

c.push(h1("2. Data exploration and data-quality issues"));
c.push(table([2000, 3560, 3800], ["Issue", "Evidence", "Treatment"], [
  ["Corrupted labels", "677 train rows (1.4%) have rate ~0.2–0.45× or ~2.2–4.7× the expected value; no rows in between (clear gap)", "Detected with a robust log-log baseline (|log residual| ≥ 0.4) and dropped from training; also excluded from the ‘clean’ evaluation. Improves MAE $70.4 → $65.3"],
  ["Negative weight", "292 train / 145 validation rows; |weight| matches the normal distribution", "Treated as sign flips: abs(), plus a flag"],
  ["Missing weight", "300 train / 165 validation", "Median imputation plus a missing flag"],
  ["Clipped weight", "~1,200 rows exactly at 47,500", "Kept (physical cap)"],
  ["Missing market_index", "374 train / 249 validation (random)", "Not used by final model (see §4)"],
  ["Unseen cities", "72 cities in validation vs 64 in train; 8 new, touching 12% of rows", "Geography enters as smooth lat/lon and bearing, not city IDs; tested with city hold-out"],
  ["Distance", "70-mile floor; ≈1.06–1.3× straight-line distance", "Kept; log-distance plus haversine features"],
]));
c.push(gap());
c.push(p([r("Key findings. ", { bold: true }), r("(1) Rate is almost linear in distance (corr 0.91) with falling rate-per-mile on longer hauls; Reefer is ~13% and Flatbed ~8% more per mile than Dry Van. (2) Heavier loads cost more, monotonically (about −4% for ≤20k lb to +3% for 40k+ lb). (3) Geography matters beyond distance: pickup and delivery city effects both correlate −0.83 with latitude (northern lanes are cheaper) and are stable over time (r = 0.97 between halves of the year). (4) A market-wide daily price level drifts by ±6% (Figure 3); its day-to-day autocorrelation is 0.96 but falls to 0.55 at 30 days and ~0 at 60 days.")]));
c.push(...img("report/figures/fig1_label_corruption.png", 520, 238, "Figure 1: label corruption is cleanly separable from normal noise"));

c.push(h1("3. Validation and data-split approach"));
c.push(p("validation.csv is the future (Nov–Dec 2025) and the daily price level drifts, so a random split would leak that level and overstate accuracy. I therefore used time-based expanding-window forecast backtests that mimic the real task (train on the past, predict the next 61 days):"));
c.push(bullet("Origins 1 Jun, 1 Jul, 1 Aug, 1 Sep 2025: train on all earlier data, test on the next 61 days (Jun–Jul, Jul–Aug, Aug–Sep, Sep–Oct)."));
c.push(bullet("Unseen-city hold-out: 8 random cities (any lane touching them) removed from training, tested on Sep–Oct lanes that touch them; averaged over 5 draws. This mirrors the 8 unseen cities in the real validation set."));
c.push(bullet("Metrics are reported on clean-label rows and on all rows, because unpredictable corrupted labels would otherwise swamp MAE/RMSE."));
c.push(bullet("Cleaning and feature statistics (weight median, label-corruption baseline, recent level) are fit on the training window only, so no test information leaks. Final model: retrained on all 48,000 labelled rows."));

c.push(h1("4. Model and feature selection"));
c.push(p("Every candidate was scored with the backtests above. Results below are MAPE on clean-label rows."));
c.push(...img("report/figures/fig3_feature_ablation.png", 520, 238, "Figure 2: feature ablation (LightGBM, out-of-time)"));
c.push(table([4400, 1500, 1500, 1960], ["Experiment", "MAPE", "MAE ($)", "Decision"], [
  ["Core features only (distance, equipment, weight)", "3.43%", "77.9", "baseline"],
  ["+ geography (lat/lon, haversine, bearing)", "2.74%", "66.1", "keep"],
  ["+ market_index, quote_signal", "2.95%", "68.1", "drop (hurts)"],
  ["+ date-level / 7- / 30-day market_index", "3.54%", "84.8", "drop (hurts)"],
  ["+ calendar (month, day of year, weekday)", "3.18%", "75.1", "drop (hurts)"],
  ["Model: LightGBM / GeoRidge / 50-50 blend", "2.74 / 2.75 / 2.69%", "66.1 / 66.6 / 65.3", "blend"],
  ["Keep vs drop corrupted training labels (blend)", "2.69% vs 2.92%", "65.3 vs 70.4", "drop"],
  ["Recent-level correction: none / τ=30d / τ=60d / τ=∞", "2.69 / 2.43 / 2.56 / 3.06%", "65.3 / 58.4 / 61.1 / 72.2", "τ = 30 days"],
], false, 7));
c.push(gap());
c.push(h2("Reasoning behind the choices"));
c.push(bullet([r("Log target. ", { bold: true }), r("Rates span $57–$25k and errors are multiplicative, so modelling log(rate) makes errors proportional to price.")]));
c.push(bullet([r("Blend of two different learners. ", { bold: true }), r("LightGBM captures interactions; the degree-3 ridge on (log-distance, weight, lat/lon of both ends, equipment) is smooth and extrapolates sensibly to unseen cities. The blend is best on time folds (2.69%) and on the city hold-out (2.08%, vs 2.21% for LightGBM alone). Several LightGBM configurations (15–63 leaves, learning rate 0.015–0.03) landed within 0.02 pp in exploratory runs, so defaults were kept: the remaining error is noise, not model capacity.")]));
c.push(bullet([r("Dropping market_index / quote_signal / calendar. ", { bold: true }), r("They fit in-sample but degrade every out-of-time test. Figure 3 shows why: market_index co-moves with the price level, but the offset between them shifts (e.g. January vs September have similar index values but ~6% different rates). A model that learns the mapping is wrong when it moves again. A side benefit: the December chart inputs contain no market_index, so the model needs none.")]));
c.push(bullet([r("Recent-level correction. ", { bold: true }), r("The daily price level is persistent for weeks, so I add the mean in-sample log-residual of the last 14 training days, decayed by exp(−days ahead/30). This cut MAPE from 2.69% to 2.43%. Pure persistence (τ = ∞) is worse at 61 days (3.06%), so a decay is essential. τ was chosen on only four backtests, so treat the gain as approximate.")]));
c.push(...img("report/figures/fig2_level_vs_market_index.png", 520, 238, "Figure 3: the daily price level drifts; market_index does not map to it stably"));

c.push(h1("5. Error analysis (final pipeline, clean-label rows)"));
c.push(table([3120, 3120, 3120], ["Slice", "MAPE", "Rows"], [
  ["Dry Van / Reefer / Flatbed", "2.25% / 2.54% / 2.88%", "21,301 / 9,503 / 6,831"],
  ["Distance ≤250 / 250–500 / 500–1,000 mi", "2.74% / 2.38% / 2.39%", "2,142 / 5,998 / 11,760"],
  ["Distance 1,000–2,000 / >2,000 mi", "2.42% / 2.50%", "11,783 / 5,952"],
  ["Origin 1 Jun / 1 Jul / 1 Aug / 1 Sep", "3.37% / 2.32% / 2.03% / 1.99%", "–"],
]));
c.push(p("Errors are balanced across haul length and equipment. The earliest origin is worst because it has only five months of history while the price level was moving fastest; later origins, which resemble the real task (ten months of history), reach ~2%. Backtest windows overlap by design, so rows can appear in two windows.", { spacing: { before: 100, after: 100 } }));

c.push(h1("6. Fixed December chart (produced by score.py)"));
c.push(...img("scorer_results/candidate_december.png", 540, 177, "Figure 4: December 2025 predicted rate, Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb"));
c.push(p("The model predicts about $828 and edges down by only ~$1.6 over the month (the chart’s y-axis is zoomed, which exaggerates the slope). This is intentional. The model has no date feature; the only date dependence is the decaying recent-level correction, which fades toward zero over December. I did not add seasonality because the data cannot support it: there is no December history, and calendar features made out-of-time accuracy worse. Sanity check: median monthly Dry Van rates on this lane in Jan–Oct ranged $778–$916."));

c.push(h1("7. Limitations"));
c.push(bullet("No labels exist for Nov–Dec, so the real price level could differ by a few percent from the recent-level assumption; this is the main source of risk."));
c.push(bullet("The hidden validation labels probably contain the same ~1.4% corruption; those rows will inflate any RMSE/MAE regardless of model quality."));
c.push(bullet("If market_index relates to rate more stably in Nov–Dec than it did in Jan–Oct, excluding it forgoes some gain; the backtests do not support including it."));

c.push(h1("8. Reproducibility"));
c.push(p("Code, run instructions and all intermediate outputs are in the GitHub repository (README.md). From the repo root: pip install -r requirements.txt; python -m src.validate; python -m src.make_submission; python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs_predicted.csv"));

const doc = new Document({
  creator: "Candidate", title: "Freight Rate Prediction Report",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: TEAL }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: "263238" }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1200, right: 1440, bottom: 1200, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Page ", font: FONT, size: 16, color: "78909C" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "78909C" })] })] }) },
    children: c,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync("report/Freight_Rate_Report.docx", b); console.log("report written"); });

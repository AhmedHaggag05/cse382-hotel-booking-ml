"use strict";

const find = (selector) => document.querySelector(selector);
const views = [...document.querySelectorAll(".view")];
const navLinks = [...document.querySelectorAll(".rail nav a")];
const filters = [...document.querySelectorAll("[data-task]")];
const modelSelect = find("#model-select");
const form = find("#booking-form");
const tasks = ["Classification", "Regression", "Clustering"];
const lowerIsBetter = new Set(["MAE", "MSE", "RMSE", "Davies–Bouldin"]);
const shareMetrics = new Set(["Smallest cluster share", "Largest cluster share", "Noise share"]);
const descriptiveMetrics = new Set([...shareMetrics, "Number of clusters"]);
const primaryMetric = { Classification: "F1", Regression: "MAE", Clustering: "Silhouette" };
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("en", { maximumFractionDigits: 4 });
const signed = new Intl.NumberFormat("en", { maximumFractionDigits: 4, signDisplay: "exceptZero" });
const rate = new Intl.NumberFormat("en", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
let models = [];
let modelTask = "All";
let defaultBooking;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The local dashboard request failed.");
  return data;
}

function navigate(focusHeading = false) {
  const view = views.find((section) => "#" + section.id === location.hash) || views[0];
  views.forEach((section) => { section.hidden = section !== view; });
  navLinks.forEach((link) => {
    if (link.hash === "#" + view.id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (focusHeading) {
    window.scrollTo(0, 0);
    view.querySelector("h1").focus({ preventScroll: true });
  }
}

function formatMetric(label, value) {
  if (!Number.isFinite(value)) return "—";
  return shareMetrics.has(label) ? percent.format(value) : number.format(value);
}

function delta(before, after) {
  return Number.isFinite(before) && Number.isFinite(after) ? after - before : null;
}

function formatDelta(label, change) {
  if (change === null) return "—";
  if (shareMetrics.has(label)) return signed.format(change * 100) + " pp";
  return signed.format(change);
}

function metricSummary(model, metric) {
  const summary = element("div", undefined, "metric-summary");
  const before = model.before[metric];
  const after = model.after[metric];
  const change = delta(before, after);
  const direction = lowerIsBetter.has(metric) ? "Lower is better" : "Higher is better";
  [
    ["Before tuning", formatMetric(metric, before), metric],
    ["After tuning", formatMetric(metric, after), metric],
    ["Change", formatDelta(metric, change), direction],
  ].forEach(([label, value, caption]) => {
    const stat = element("div", undefined, "stat");
    stat.append(element("span", label), element("strong", value), element("small", caption));
    summary.append(stat);
  });
  return summary;
}

function metricsTable(model, labels) {
  const wrap = element("div", undefined, "metrics-wrap");
  const table = element("table", undefined, "metrics");
  table.setAttribute("aria-label", "Before and after tuning metrics");
  const header = table.createTHead().insertRow();
  ["Metric", "Before tuning", "After tuning", "Change"].forEach((title) => {
    const th = element("th", title);
    th.scope = "col";
    header.append(th);
  });
  const body = table.createTBody();
  labels.forEach((label) => {
    const before = model.before[label];
    const after = model.after[label];
    const change = delta(before, after);
    const row = body.insertRow();
    const cell = element("th", label);
    cell.scope = "row";
    row.append(cell);
    row.insertCell().textContent = formatMetric(label, before);
    row.insertCell().textContent = formatMetric(label, after);
    const changeCell = row.insertCell();
    changeCell.textContent = formatDelta(label, change);
    if (change !== null && change !== 0 && !descriptiveMetrics.has(label)) {
      const improved = lowerIsBetter.has(label) ? change < 0 : change > 0;
      changeCell.className = improved ? "up" : "down";
    }
  });
  wrap.append(table);
  return wrap;
}

function renderModel() {
  const container = find("#model-detail");
  container.replaceChildren();
  const model = models.find(({ id }) => id === modelSelect.value);
  if (!model) {
    container.append(element("p", "No models are available for this task.", "muted"));
    return;
  }

  const panel = element("article", undefined, "panel");
  const header = element("header", undefined, "model-head");
  const identity = element("div");
  identity.append(
    element("span", model.task, "task-label"),
    element("h2", model.name),
    element("p", model.evaluation || "", "muted"),
  );
  header.append(identity);
  panel.append(header);

  const labels = [...new Set([...Object.keys(model.before), ...Object.keys(model.after)])];
  if (labels.length) {
    if (labels.includes(primaryMetric[model.task])) panel.append(metricSummary(model, primaryMetric[model.task]));
    panel.append(metricsTable(model, labels));
    const settings = element("div", undefined, "model-settings");
    const search = Number.isInteger(model.search_configurations) ? model.search_configurations + " candidates" : "";
    const tunedLabel = [model.after_label, search, model.selection_metric].filter(Boolean).join(" · ");
    [[model.before_label, "Baseline"], [tunedLabel, "Tuned"]].forEach(([label, title]) => {
      if (label) {
        const line = element("p");
        line.append(element("strong", title + " · "), document.createTextNode(label));
        settings.append(line);
      }
    });
    if (settings.childElementCount) panel.append(settings);
  } else {
    panel.append(element("p", "No evaluation results have been exported for this model.", "muted"));
  }
  container.append(panel);

  if (Object.keys(model.holdout || {}).length) {
    const holdout = element("section", undefined, "panel holdout");
    const measures = element("dl");
    Object.entries(model.holdout).forEach(([label, value]) => {
      const measure = element("div");
      measure.append(element("dt", label), element("dd", formatMetric(label, value)));
      measures.append(measure);
    });
    holdout.append(element("h2", "Tuned holdout results"), measures);
    container.append(holdout);
  }
}

function filterModels() {
  const selected = modelSelect.value;
  modelSelect.replaceChildren();
  models.filter(({ task }) => modelTask === "All" || task === modelTask).forEach(({ id, name }) => {
    modelSelect.add(new Option(name, id));
  });
  if ([...modelSelect.options].some(({ value }) => value === selected)) modelSelect.value = selected;
  modelSelect.disabled = !modelSelect.options.length;
  filters.forEach((button) => button.setAttribute("aria-pressed", button.dataset.task === modelTask));
  renderModel();
}

function renderDiagrams(diagrams) {
  const status = find("#diagram-state");
  status.textContent = diagrams.length ? "" : "No diagrams are available. Generate them from H2 using the dashboard setup command in the README.";
  const gallery = find("#diagrams");
  gallery.replaceChildren();
  diagrams.forEach(({ title, url, description }) => {
    const figure = element("figure", undefined, "panel");
    const imageLink = element("a");
    imageLink.href = url;
    imageLink.target = "_blank";
    imageLink.rel = "noopener";
    imageLink.setAttribute("aria-label", "Open " + title + " at full size in a new tab");
    const image = element("img");
    image.src = url;
    image.alt = title;
    image.loading = "lazy";
    imageLink.append(image);
    const caption = element("figcaption");
    caption.append(element("h2", title), element("p", description, "muted"));
    figure.append(imageLink, caption);
    gallery.append(figure);
  });
}

const monthNames = "January February March April May June July August September October November December".split(" ");
const fieldGroups = [
  ["Stay and guests", {
    ArrivalDateYear: ["Arrival year", { min: 1000, max: 9999 }],
    ArrivalDateMonth: ["Arrival month", monthNames],
    ArrivalDateDayOfMonth: ["Arrival day", { min: 1, max: 31 }],
    ArrivalDateWeekNumber: ["Arrival week number", { min: 1, max: 53 }],
    LeadTime: ["Lead time (days)"],
    ADR: ["Recorded ADR", { step: "any", help: "Input for clustering and some classifiers." }],
    StaysInWeekNights: ["Weeknight stays"],
    StaysInWeekendNights: ["Weekend nights"],
    Adults: ["Adults"],
    Children: ["Children", { optional: true }],
    Babies: ["Babies"],
  }],
  ["Booking profile", {
    Meal: ["Meal plan", ["BB", "FB", "HB", "SC"]],
    Country: ["Country code", { optional: true }],
    MarketSegment: ["Market segment", ["Aviation", "Complementary", "Corporate", "Direct", "Groups", "Offline TA/TO", "Online TA", "Undefined"]],
    DistributionChannel: ["Distribution channel", ["Corporate", "Direct", "GDS", "TA/TO", "Undefined"]],
    ReservedRoomType: ["Reserved room type", ["A", "B", "C", "D", "E", "F", "G"]],
    DepositType: ["Deposit type", ["No Deposit", "Non Refund", "Refundable"]],
    CustomerType: ["Customer type", ["Contract", "Group", "Transient", "Transient-Party"]],
    Agent: ["Agent ID", { optional: true }],
    Company: ["Company ID", { optional: true }],
    IsRepeatedGuest: ["Returning guest", [[0, "No"], [1, "Yes"]]],
    PreviousCancellations: ["Previous cancellations"],
    PreviousBookingsNotCanceled: ["Previous bookings kept"],
  }],
];

function renderBooking(booking) {
  defaultBooking = booking;
  const fields = find("#booking-fields");
  fields.replaceChildren();
  fieldGroups.forEach(([title, group]) => {
    const fieldset = element("fieldset", undefined, "field-group");
    const grid = element("div", undefined, "field-grid");
    Object.entries(group).forEach(([key, [caption, options = {}]]) => {
      if (!(key in booking)) return;
      const value = booking[key];
      const label = element("label");
      label.append(element("span", caption));
      let control;
      if (Array.isArray(options)) {
        control = element("select");
        const choices = options.map((entry) => Array.isArray(entry) ? entry : [entry, entry]);
        if (!choices.some(([entry]) => entry === value)) choices.unshift([value, value]);
        choices.forEach(([optionValue, optionLabel]) => {
          control.add(new Option(optionLabel, optionValue, optionValue === value));
        });
      } else {
        control = element("input");
        control.type = typeof value === "number" ? "number" : "text";
        control.defaultValue = value ?? "";
        control.required = !options.optional;
        if (control.type === "number") {
          control.min = options.min ?? 0;
          control.step = options.step ?? 1;
          if (options.max !== undefined) control.max = options.max;
        } else {
          control.maxLength = 80;
        }
      }
      control.name = key;
      label.append(control);
      if (options.help) label.append(element("small", options.help));
      grid.append(label);
    });
    fieldset.append(element("legend", title), grid);
    fields.append(fieldset);
  });
  find("#booking-state").hidden = true;
  find("#lab").hidden = false;
}

function renderPredictions(predictions) {
  const results = find("#prediction-results");
  results.replaceChildren();
  const successful = predictions.filter(({ error }) => !error).length;
  const installed = predictions.filter(({ available }) => available !== false).length;
  let message;
  if (installed > 0) {
    message = successful + " of " + predictions.length + " model variants ran successfully.";
    if (installed < predictions.length) message += " Prepare the missing pipelines using the README setup commands.";
  } else {
    message = "No saved pipelines are available. Prepare the dashboard artifacts using the README setup commands.";
  }
  find("#prediction-status").textContent = message;
  tasks.forEach((task) => {
    const rows = predictions.filter((result) => result.task === task);
    if (!rows.length) return;
    const group = element("section", undefined, "prediction-group");
    group.append(element("h3", task));
    if (task === "Clustering") {
      group.append(element("p", "Cluster numbers are specific to each fitted model. DBSCAN assigns nearby bookings to fitted clusters and reports noise when no core point is within range.", "muted cluster-note"));
    }
    const pairs = new Map();
    rows.forEach((result) => {
      if (!pairs.has(result.id)) pairs.set(result.id, []);
      pairs.get(result.id).push(result);
    });
    pairs.forEach((pair) => {
      const row = element("div", undefined, "prediction-row");
      row.append(element("h4", pair[0].model));
      const variants = element("div", undefined, "prediction-variants");
      pair.forEach((result) => variants.append(predictionVariant(result)));
      row.append(variants);
      group.append(row);
    });
    results.append(group);
  });
}

function predictionVariant(result) {
  const variant = element("div", undefined, "prediction-variant");
  variant.append(element("span", result.variant, "variant-label"));
  if (result.error) {
    variant.append(element("p", result.error, "error"));
    return variant;
  }

  const value = element("p");
  if (result.task === "Classification") {
    value.append(element("span", result.prediction === 1 ? "Canceled" : "Not canceled", "prediction-value"));
    if (Number.isFinite(result.probability)) {
      value.append(element("small", percent.format(result.probability) + " cancellation probability"));
    }
    if (Number.isFinite(result.threshold) && result.threshold !== 0.5) {
      value.append(element("small", percent.format(result.threshold) + " cancellation cutoff"));
    }
  } else if (result.task === "Regression") {
    value.append(element("span", rate.format(result.prediction) + " ADR", "prediction-value"));
  } else {
    value.append(element("span", result.prediction === -1 ? "Noise / outlier" : "Cluster " + result.prediction, "prediction-value"));
    if (Number.isFinite(result.probability)) {
      value.append(element("small", percent.format(result.probability) + " membership probability"));
    }
  }
  variant.append(value);
  return variant;
}

const initialPredictionStatus = find("#prediction-status").textContent;
let bookingRevision = 0;
function clearPredictions() {
  bookingRevision += 1;
  find("#booking-error").hidden = true;
  find("#prediction-results").replaceChildren();
  const status = find("#prediction-status");
  if (status.textContent !== initialPredictionStatus) status.textContent = initialPredictionStatus;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearPredictions();
  const submittedRevision = bookingRevision;
  const button = find("#run-models");
  button.disabled = true;
  find("#prediction-status").textContent = "Running saved models…";
  const booking = {};
  new FormData(form).forEach((value, key) => {
    booking[key] = value.trim() === "" ? null : typeof defaultBooking[key] === "number" ? Number(value) : value.trim();
  });
  try {
    const predictions = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(booking),
    });
    if (submittedRevision === bookingRevision) renderPredictions(predictions);
  } catch (error) {
    if (submittedRevision === bookingRevision) {
      const message = find("#booking-error");
      message.textContent = error.message;
      message.hidden = false;
      find("#prediction-status").textContent = initialPredictionStatus;
    }
  } finally {
    button.disabled = false;
  }
});

form.addEventListener("reset", clearPredictions);
form.addEventListener("input", clearPredictions);
modelSelect.addEventListener("change", renderModel);
filters.forEach((button) => button.addEventListener("click", () => {
  modelTask = button.dataset.task;
  filterModels();
}));
find(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  find("#main").focus();
});
window.addEventListener("hashchange", () => navigate(true));
navigate();

api("/api/models").then((data) => {
  models = data;
  filterModels();
  find("#model-state").hidden = true;
  find("#model-content").hidden = false;
}).catch(() => {
  find("#model-state").textContent = "Model results could not be loaded. Check the local dashboard server and reload.";
});
api("/api/diagrams").then(renderDiagrams).catch(() => {
  find("#diagram-state").textContent = "Preprocessing diagrams could not be loaded. Check the local dashboard server and reload.";
});
api("/api/sample").then(renderBooking).catch(() => {
  find("#booking-state").textContent = "The example booking could not be loaded. Check the local dashboard server and reload.";
});

"use strict";

const controls = {
  dataset: document.getElementById("datasetSelect"),
  target: document.getElementById("targetSelect"),
  aggregation: document.getElementById("aggregationSelect"),
  objective: document.getElementById("objectiveSelect"),
};

const selectionTitle = document.getElementById("selectionTitle");
const selectionMeta = document.getElementById("selectionMeta");
const methodGrid = document.getElementById("methodGrid");
const repositoryLink = document.getElementById("repositoryLink");

const datasetOrder = ["iris", "HC", "Garch"];
const aggregationOrder = ["mean", "worst"];
const objectiveOrder = ["topology", "statistics", "density", "combined"];

let manifest = null;
let entries = [];

function unique(values) {
  return [...new Set(values)];
}

function byKnownOrder(order, valueAccessor = (value) => value) {
  return (a, b) => {
    const aValue = valueAccessor(a);
    const bValue = valueAccessor(b);
    const aIndex = order.indexOf(aValue);
    const bIndex = order.indexOf(bValue);
    if (aIndex !== -1 && bIndex !== -1) return aIndex - bIndex;
    if (aIndex !== -1) return -1;
    if (bIndex !== -1) return 1;
    return String(aValue).localeCompare(String(bValue));
  };
}

function currentState() {
  return {
    dataset: controls.dataset.value,
    target: controls.target.value,
    aggregation: controls.aggregation.value,
    objective: controls.objective.value,
  };
}

function matchingEntries(filters) {
  return entries.filter((entry) => {
    return Object.entries(filters).every(([key, value]) => !value || String(entry[key]) === String(value));
  });
}

function setOptions(select, options, labelFor, preferredValue) {
  const nextValue = options.includes(preferredValue) ? preferredValue : options[0];
  select.replaceChildren(
    ...options.map((value) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = labelFor(value);
      return option;
    }),
  );
  select.value = nextValue || "";
}

function labelsFor(field) {
  if (field === "dataset") {
    const labels = Object.fromEntries(entries.map((entry) => [entry.dataset, entry.dataset_label]));
    return (value) => labels[value] || value;
  }
  if (field === "target_token") {
    const labels = Object.fromEntries(entries.map((entry) => [entry.target_token, entry.target_label]));
    return (value) => labels[value] || value;
  }
  if (field === "aggregation") {
    return (value) => manifest.metadata.aggregations[value] || value;
  }
  if (field === "objective") {
    return (value) => manifest.metadata.objectives[value] || value;
  }
  return (value) => value;
}

function syncControls() {
  const state = currentState();

  const datasets = unique(entries.map((entry) => entry.dataset)).sort(byKnownOrder(datasetOrder));
  setOptions(controls.dataset, datasets, labelsFor("dataset"), state.dataset);
  const dataset = controls.dataset.value;

  const targets = unique(matchingEntries({ dataset }).map((entry) => entry.target_token)).sort((a, b) => {
    const aEntry = entries.find((entry) => entry.target_token === a);
    const bEntry = entries.find((entry) => entry.target_token === b);
    return (aEntry?.target_pct || 0) - (bEntry?.target_pct || 0);
  });
  setOptions(controls.target, targets, labelsFor("target_token"), state.target);
  const target = controls.target.value;

  const aggregations = unique(
    matchingEntries({ dataset, target_token: target }).map((entry) => entry.aggregation),
  ).sort(byKnownOrder(aggregationOrder));
  setOptions(controls.aggregation, aggregations, labelsFor("aggregation"), state.aggregation);
  const aggregation = controls.aggregation.value;

  const objectives = unique(
    matchingEntries({ dataset, target_token: target, aggregation }).map((entry) => entry.objective),
  ).sort(byKnownOrder(objectiveOrder));
  setOptions(controls.objective, objectives, labelsFor("objective"), state.objective);
}

function selectedEntry() {
  const state = currentState();
  return entries.find((entry) => {
    return (
      entry.dataset === state.dataset &&
      entry.target_token === state.target &&
      entry.aggregation === state.aggregation &&
      entry.objective === state.objective
    );
  });
}

function formatNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "n/a";
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
}

function formatPair(pair) {
  if (!pair) return "n/a";
  return `(${formatNumber(pair.x, 4)}, ${formatNumber(pair.y, 4)})`;
}

function summaryRows(method) {
  const summary = method.summary || {};
  const rows = [
    ["Disp. achieved", summary.displacement_achieved_pct === null ? "baseline" : `${formatNumber(summary.displacement_achieved_pct, 3)}%`],
    ["Mean", formatPair(summary.mean)],
    ["Std.", formatPair(summary.std)],
    ["Corr.", formatNumber(summary.correlation, 3)],
  ];
  if (summary.topology) {
    rows.push([
      "Structural H0 / H1",
      `${formatNumber(summary.topology.bottleneck_h0, 3)} / ${formatNumber(summary.topology.bottleneck_h1, 3)}`,
    ]);
  }
  if (summary.density) {
    rows.push([
      "Distributional L2 / L\u221e",
      `${formatNumber(summary.density.l2, 3)} / ${formatNumber(summary.density.linf, 3)}`,
    ]);
  }
  return rows;
}

function buildSummaryTable(method) {
  const table = document.createElement("table");
  table.className = "summary-table";
  const caption = document.createElement("caption");
  caption.textContent = "Summary";
  table.appendChild(caption);
  const tbody = document.createElement("tbody");
  for (const [label, value] of summaryRows(method)) {
    const row = document.createElement("tr");
    const th = document.createElement("th");
    const td = document.createElement("td");
    th.scope = "row";
    th.textContent = label;
    td.textContent = value;
    row.append(th, td);
    tbody.appendChild(row);
  }
  table.appendChild(tbody);
  return table;
}

function buildFigure(entry, method, visual) {
  const figure = document.createElement("figure");
  figure.className = "figure-block";
  const caption = document.createElement("figcaption");
  caption.textContent = visual.label;
  const image = document.createElement("img");
  image.src = method.images[visual.key];
  image.alt = `${entry.dataset_label} ${entry.target_label} ${method.label} ${visual.label}`;
  image.loading = "lazy";
  image.decoding = "async";
  figure.append(caption, image);
  return figure;
}

function buildMethodPanel(entry, methodKey) {
  const methodMeta = manifest.metadata.methods[methodKey];
  const method = entry.methods[methodKey];
  const panel = document.createElement("article");
  panel.className = "method-panel";

  const header = document.createElement("div");
  header.className = "method-header";
  const title = document.createElement("div");
  title.className = "method-title";
  const swatch = document.createElement("span");
  swatch.className = "swatch";
  swatch.style.backgroundColor = methodMeta.color;
  const label = document.createElement("span");
  label.textContent = methodMeta.label;
  title.append(swatch, label);
  header.appendChild(title);
  panel.appendChild(header);

  if (!method || !method.available) {
    const message = document.createElement("div");
    message.className = "unavailable";
    message.textContent = "Not available for this selection.";
    panel.appendChild(message);
    return panel;
  }

  const body = document.createElement("div");
  body.className = "method-body";
  for (const visual of manifest.metadata.visualization_order) {
    body.appendChild(buildFigure(entry, method, visual));
  }
  body.appendChild(buildSummaryTable(method));
  panel.appendChild(body);
  return panel;
}

function render() {
  syncControls();
  const entry = selectedEntry();
  if (!entry) {
    selectionTitle.textContent = "No result is available for this selection";
    selectionMeta.replaceChildren();
    methodGrid.replaceChildren();
    return;
  }

  selectionTitle.textContent = `${entry.dataset_label} | ${entry.target_label} displacement | ${entry.aggregation_label} | ${entry.objective_label}`;
  selectionMeta.replaceChildren(
    chip(`x: ${entry.axis_labels.x}`),
    chip(`y: ${entry.axis_labels.y}`),
    chip("PD and distributional maps are computed in original data coordinates"),
  );

  const methodPanels = manifest.metadata.method_order.map((methodKey) => buildMethodPanel(entry, methodKey));
  methodGrid.replaceChildren(...methodPanels);
}

function chip(text) {
  const span = document.createElement("span");
  span.className = "meta-chip";
  span.textContent = text;
  return span;
}

async function init() {
  const response = await fetch("assets/manifest.json");
  if (!response.ok) {
    throw new Error(`Unable to load manifest: ${response.status}`);
  }
  manifest = await response.json();
  entries = manifest.entries;
  repositoryLink.href = manifest.metadata.repository_url;
  Object.values(controls).forEach((select) => select.addEventListener("change", render));
  render();
}

init().catch((error) => {
  selectionTitle.textContent = "Unable to load reviewer results";
  selectionMeta.replaceChildren(chip(error.message));
});

/* DriftGuard Offline-First Control Plane Client */

const PRESETS = {
  safe: { amount: 650, hour: 14, distance_km: 3, txn_velocity_1h: 1, device_trust_score: 0.94, merchant_risk_score: 0.10 },
  night: { amount: 68000, hour: 2, distance_km: 920, txn_velocity_1h: 5, device_trust_score: 0.18, merchant_risk_score: 0.79 },
  velocity: { amount: 5200, hour: 14, distance_km: 18, txn_velocity_1h: 22, device_trust_score: 0.72, merchant_risk_score: 0.92 },
};

const SLIDERS = [
  ["inp-amount", "val-amount", (v) => Number(v).toFixed(0)],
  ["inp-hour", "val-hour", (v) => Number(v).toFixed(0)],
  ["inp-distance", "val-distance", (v) => Number(v).toFixed(0)],
  ["inp-velocity", "val-velocity", (v) => Number(v).toFixed(0)],
  ["inp-device", "val-device", (v) => Number(v).toFixed(2)],
  ["inp-merchant", "val-merchant", (v) => Number(v).toFixed(2)],
];

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function withButtonBusy(buttonEl, asyncFn) {
  if (!buttonEl || buttonEl.disabled) return;
  buttonEl.disabled = true;
  try {
    await asyncFn();
  } catch (err) {
    showToast(`Action failed: ${err.message}`, "error");
  } finally {
    buttonEl.disabled = false;
  }
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

function showToast(message, tone = "success") {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.className = `toast toast-${tone}`;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    el.className = "toast hidden";
  }, 5000);
}

function pillClassForDrift(status) {
  if (status === "DRIFT_DETECTED") return "pill pill-danger";
  if (status === "WARNING") return "pill pill-warning";
  return "pill pill-healthy";
}

function pillClassForVerdict(verdict) {
  if (verdict === "FRAUD") return "pill pill-danger";
  if (verdict === "REVIEW") return "pill pill-warning";
  return "pill pill-healthy";
}

function syncSliders() {
  for (const [inputId, labelId, fmt] of SLIDERS) {
    const input = document.getElementById(inputId);
    const label = document.getElementById(labelId);
    label.textContent = fmt(input.value);
  }
}

function applyPreset(name) {
  const preset = PRESETS[name];
  if (!preset) return;
  document.getElementById("inp-amount").value = preset.amount;
  document.getElementById("inp-hour").value = preset.hour;
  document.getElementById("inp-distance").value = preset.distance_km;
  document.getElementById("inp-velocity").value = preset.txn_velocity_1h;
  document.getElementById("inp-device").value = preset.device_trust_score;
  document.getElementById("inp-merchant").value = preset.merchant_risk_score;
  syncSliders();
}

function renderPrediction(result) {
  const pct = Math.round(result.fraud_probability * 100);
  const circumference = 2 * Math.PI * 64;
  const offset = circumference * (1 - result.fraud_probability);

  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = offset.toFixed(2);
  arc.style.stroke =
    result.verdict === "FRAUD"
      ? "var(--rose)"
      : result.verdict === "REVIEW"
      ? "var(--amber)"
      : "var(--emerald)";

  document.getElementById("gauge-percent").textContent = `${pct}%`;
  const badge = document.getElementById("verdict-badge");
  badge.textContent = result.verdict;
  badge.className = pillClassForVerdict(result.verdict);

  document.getElementById("pred-meta").textContent =
    `${result.model_version} (${result.algorithm}) • ${result.latency_ms.toFixed(2)} ms`;

  const container = document.getElementById("contrib-list");
  const maxImpact = Math.max(
    0.05,
    ...result.contributions.map((c) => Math.abs(c.impact))
  );

  container.innerHTML = result.contributions
    .map((c) => {
      const width = Math.min(100, Math.round((Math.abs(c.impact) / maxImpact) * 100));
      const color = c.direction === "increases_risk" ? "var(--rose)" : "var(--emerald)";
      const sign = c.impact >= 0 ? "+" : "";
      return `
        <div class="contrib-item">
          <div class="contrib-top">
            <span><strong>${escapeHtml(c.feature)}</strong> <span class="muted">(${Number(c.value).toFixed(3)})</span></span>
            <span class="mono" style="color:${color}">${sign}${Number(c.impact).toFixed(3)}</span>
          </div>
          <div class="contrib-bar-bg">
            <div class="contrib-bar-fill" style="width:${width}%; background:${color}"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderOverview(data) {
  const { champion, telemetry, drift, auto_heal_enabled } = data;
  if (champion) {
    document.getElementById("kpi-version").textContent = champion.version;
    document.getElementById("kpi-algo").textContent = champion.algorithm;
    document.getElementById("kpi-regime").textContent = `Regime: ${champion.regime}`;
    document.getElementById("kpi-f1").textContent = champion.metrics.f1.toFixed(3);
    document.getElementById("kpi-auc").textContent = `ROC-AUC: ${champion.metrics.roc_auc.toFixed(3)}`;
  }

  document.getElementById("kpi-psi").textContent = drift.overall_psi.toFixed(3);
  document.getElementById("kpi-ks").textContent = `Max KS: ${drift.max_ks.toFixed(3)} (n=${drift.sample_count})`;

  const headerPill = document.getElementById("header-drift-pill");
  const kpiPill = document.getElementById("kpi-drift-badge");
  headerPill.textContent = drift.status.replace("_", " ");
  headerPill.className = pillClassForDrift(drift.status);
  kpiPill.textContent = drift.status.replace("_", " ");
  kpiPill.className = pillClassForDrift(drift.status);

  document.getElementById("kpi-total-preds").textContent = telemetry.total_predictions;
  document.getElementById("kpi-latency").textContent = `Avg Latency: ${telemetry.avg_latency_ms.toFixed(2)} ms`;
  document.getElementById("toggle-auto-heal").checked = Boolean(auto_heal_enabled);

  renderDrift(drift);
  renderTelemetrySummary(telemetry);
}

function renderDrift(drift) {
  document.getElementById("drift-recommendation").textContent = drift.recommendation;
  const chart = document.getElementById("psi-chart");
  chart.innerHTML = drift.features
    .map((f) => {
      const pct = Math.min(100, Math.round((f.psi / 0.5) * 100));
      const color =
        f.status === "DRIFT_DETECTED"
          ? "var(--rose)"
          : f.status === "WARNING"
          ? "var(--amber)"
          : "var(--emerald)";
      return `
        <div class="psi-row">
          <span class="mono">${escapeHtml(f.feature)}</span>
          <div class="psi-bar-area">
            <div class="psi-threshold warn" title="Warning 0.10"></div>
            <div class="psi-threshold alert" title="Alert 0.25"></div>
            <div class="psi-bar-fill" style="width:${pct}%; background:${color}"></div>
          </div>
          <span class="mono" style="text-align:right">${Number(f.psi).toFixed(3)}</span>
        </div>
      `;
    })
    .join("");

  document.getElementById("drift-table-body").innerHTML = drift.features
    .map(
      (f) => `
      <tr>
        <td class="mono">${escapeHtml(f.feature)}</td>
        <td class="mono">${Number(f.psi).toFixed(4)}</td>
        <td class="mono">${Number(f.ks_statistic).toFixed(4)}</td>
        <td class="mono">${Number(f.baseline_mean).toFixed(2)}</td>
        <td class="mono">${Number(f.current_mean).toFixed(2)}</td>
        <td><span class="${pillClassForDrift(f.status)}">${escapeHtml(f.status)}</span></td>
      </tr>
    `
    )
    .join("");
}

function renderTelemetrySummary(t) {
  document.getElementById("telemetry-summary-line").textContent =
    `SAFE: ${t.safe_count} • REVIEW: ${t.review_count} • FRAUD: ${t.fraud_count}`;

  const total = Math.max(1, t.total_predictions);
  const safeW = (t.safe_count / total) * 100;
  const revW = (t.review_count / total) * 100;
  const fraudW = (t.fraud_count / total) * 100;

  document.getElementById("verdict-bars").innerHTML = `
    <div style="width:${safeW}%; background:var(--emerald)" title="SAFE ${t.safe_count}"></div>
    <div style="width:${revW}%; background:var(--amber)" title="REVIEW ${t.review_count}"></div>
    <div style="width:${fraudW}%; background:var(--rose)" title="FRAUD ${t.fraud_count}"></div>
  `;
}

function renderPredictionsTable(rows) {
  document.getElementById("predictions-table-body").innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td class="mono">${escapeHtml(r.prediction_id)}</td>
        <td class="mono">${escapeHtml(r.model_version)}</td>
        <td class="mono">₹${Number(r.features.amount).toFixed(0)}</td>
        <td class="mono">${Number(r.features.txn_velocity_1h)}</td>
        <td class="mono">${(Number(r.fraud_probability) * 100).toFixed(1)}%</td>
        <td><span class="${pillClassForVerdict(r.verdict)}">${escapeHtml(r.verdict)}</span></td>
        <td class="mono">${Number(r.latency_ms).toFixed(2)} ms</td>
      </tr>
    `
    )
    .join("");
}

function renderPipelineRuns(runs) {
  if (!runs.length) return;
  const latest = runs[0];
  document.getElementById("pipeline-latest-meta").textContent =
    `${latest.run_id} • trigger=${latest.trigger} • regime=${latest.regime}`;
  document.getElementById("pipeline-gate-reason").textContent = latest.gate_reason;

  document.getElementById("pipeline-stages").innerHTML = latest.stages
    .map((s) => {
      const cls =
        s.status === "PASSED"
          ? "pill pill-healthy"
          : s.status === "SKIPPED"
          ? "pill pill-warning"
          : "pill pill-danger";
      return `
        <div class="stage-card">
          <div class="stage-top">
            <span class="stage-title">${escapeHtml(s.name)}</span>
            <span class="${cls}">${escapeHtml(s.status)}</span>
          </div>
          <span class="mono muted">${Number(s.duration_ms).toFixed(1)} ms</span>
          <p class="stage-summary">${escapeHtml(s.summary)}</p>
        </div>
      `;
    })
    .join("");

  document.getElementById("candidates-table-body").innerHTML = latest.candidates
    .map(
      (c) => `
      <tr>
        <td><strong>${escapeHtml(c.algorithm)}</strong></td>
        <td class="mono">${Number(c.metrics.f1).toFixed(4)}</td>
        <td class="mono">${Number(c.metrics.precision).toFixed(4)}</td>
        <td class="mono">${Number(c.metrics.recall).toFixed(4)}</td>
        <td class="mono">${Number(c.metrics.roc_auc).toFixed(4)}</td>
        <td class="mono">${Number(c.metrics.avg_latency_ms).toFixed(3)} ms</td>
        <td>${c.selected ? '<span class="pill pill-healthy">Winner</span>' : '<span class="muted">Challenger</span>'}</td>
      </tr>
    `
    )
    .join("");

  document.getElementById("pipeline-runs-body").innerHTML = runs
    .map(
      (r) => `
      <tr>
        <td class="mono">${escapeHtml(r.run_id)}</td>
        <td>${escapeHtml(r.trigger)}</td>
        <td>${escapeHtml(r.regime)}</td>
        <td>${r.promoted ? '<span class="pill pill-healthy">YES</span>' : '<span class="pill pill-warning">NO</span>'}</td>
        <td class="mono">${escapeHtml(r.new_version || r.previous_champion || "-")}</td>
      </tr>
    `
    )
    .join("");
}

function renderModels(models) {
  document.getElementById("models-table-body").innerHTML = models
    .map((m) => {
      const isChamp = m.stage === "CHAMPION";
      const ver = escapeHtml(m.version);
      const stageBadge = isChamp
        ? '<span class="pill pill-healthy">CHAMPION</span>'
        : '<span class="badge badge-info">ARCHIVED</span>';
      const actionBtn = isChamp
        ? '<span class="muted">Active Serving</span>'
        : `<button class="btn btn-secondary btn-sm" onclick="promoteVersion('${ver}')">Promote / Rollback</button>`;
      return `
        <tr>
          <td class="mono"><strong>${ver}</strong></td>
          <td>${stageBadge}</td>
          <td>${escapeHtml(m.algorithm)}</td>
          <td>${escapeHtml(m.regime)}</td>
          <td class="mono">${escapeHtml(m.dataset_hash)}</td>
          <td class="mono">${Number(m.metrics.f1).toFixed(4)}</td>
          <td class="mono">${Number(m.metrics.roc_auc).toFixed(4)}</td>
          <td class="mono">${Number(m.metrics.avg_latency_ms).toFixed(3)} ms</td>
          <td>${actionBtn}</td>
        </tr>
      `;
    })
    .join("");
}

async function refreshAll() {
  try {
    const [overview, preds, runs, models] = await Promise.all([
      api("/api/v1/overview"),
      api("/api/v1/predictions?limit=20"),
      api("/api/v1/pipeline/runs?limit=10"),
      api("/api/v1/models"),
    ]);
    renderOverview(overview);
    renderPredictionsTable(preds);
    renderPipelineRuns(runs);
    renderModels(models);
  } catch (err) {
    showToast(`Failed to refresh dashboard: ${err.message}`, "error");
  }
}

window.promoteVersion = async function (version) {
  try {
    const promoted = await api(`/api/v1/models/${version}/promote`, { method: "POST" });
    showToast(`Hot-swapped active Champion to ${promoted.version} (${promoted.algorithm})`, "success");
    await refreshAll();
  } catch (err) {
    showToast(`Promotion failed: ${err.message}`, "error");
  }
};

function currentFormPayload() {
  return {
    amount: Number(document.getElementById("inp-amount").value),
    hour: Number(document.getElementById("inp-hour").value),
    distance_km: Number(document.getElementById("inp-distance").value),
    txn_velocity_1h: Number(document.getElementById("inp-velocity").value),
    device_trust_score: Number(document.getElementById("inp-device").value),
    merchant_risk_score: Number(document.getElementById("inp-merchant").value),
  };
}

function setupEvents() {
  // Tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
    });
  });

  // Sliders & Presets
  SLIDERS.forEach(([inputId]) => {
    document.getElementById(inputId).addEventListener("input", syncSliders);
  });
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
      document.getElementById("predict-form").requestSubmit();
    });
  });

  // Predict form
  const predictForm = document.getElementById("predict-form");
  const submitBtn = predictForm.querySelector('button[type="submit"]');
  predictForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    await withButtonBusy(submitBtn, async () => {
      const result = await api("/api/v1/predict", {
        method: "POST",
        body: JSON.stringify(currentFormPayload()),
      });
      renderPrediction(result);
      await refreshAll();
    });
  });

  // Header controls
  const btnNormal = document.getElementById("btn-sim-normal");
  btnNormal.addEventListener("click", () =>
    withButtonBusy(btnNormal, async () => {
      const res = await api("/api/v1/simulate", {
        method: "POST",
        body: JSON.stringify({ regime: "baseline", count: 25 }),
      });
      showToast(
        `Injected ${res.injected} baseline transactions (PSI ${res.drift.overall_psi.toFixed(3)})`,
        "success"
      );
      await refreshAll();
    })
  );

  const btnDrift = document.getElementById("btn-sim-drift");
  btnDrift.addEventListener("click", () =>
    withButtonBusy(btnDrift, async () => {
      const res = await api("/api/v1/simulate", {
        method: "POST",
        body: JSON.stringify({ regime: "drifted", count: 40 }),
      });
      if (res.auto_heal_run && res.auto_heal_run.promoted) {
        const postPsi = res.post_heal_drift
          ? ` • Post-heal PSI ${res.post_heal_drift.overall_psi.toFixed(3)}`
          : "";
        showToast(
          `Drift detected (PSI ${res.drift.overall_psi.toFixed(3)}) — Auto-Heal promoted ${res.auto_heal_run.new_version}${postPsi}!`,
          "success"
        );
      } else {
        showToast(
          `Injected ${res.injected} drifted transactions • Status: ${res.drift.status} (PSI ${res.drift.overall_psi.toFixed(3)})`,
          "warn"
        );
      }
      await refreshAll();
    })
  );

  const btnRetrain = document.getElementById("btn-retrain");
  btnRetrain.addEventListener("click", () =>
    withButtonBusy(btnRetrain, async () => {
      showToast("Running 5-stage Continuous Training pipeline...", "warn");
      const run = await api("/api/v1/pipeline/retrain", {
        method: "POST",
        body: JSON.stringify({ regime: "drifted", trigger: "manual" }),
      });
      if (run.promoted) {
        showToast(`Pipeline promoted ${run.new_version} (${run.gate_reason})`, "success");
      } else {
        showToast(`Pipeline completed: ${run.gate_reason}`, "warn");
      }
      await refreshAll();
    })
  );

  document.getElementById("toggle-auto-heal").addEventListener("change", async (e) => {
    try {
      const res = await api("/api/v1/auto-heal", {
        method: "POST",
        body: JSON.stringify({ enabled: e.target.checked }),
      });
      showToast(
        `Self-healing Auto-Retrain ${res.auto_heal_enabled ? "ENABLED" : "DISABLED"}`,
        res.auto_heal_enabled ? "success" : "warn"
      );
    } catch (err) {
      e.target.checked = !e.target.checked;
      showToast(`Failed to toggle Auto-Heal: ${err.message}`, "error");
    }
  });

  const btnReset = document.getElementById("btn-reset-demo");
  btnReset.addEventListener("click", () =>
    withButtonBusy(btnReset, async () => {
      const res = await api("/api/v1/traffic/reset", { method: "POST" });
      showToast(`Cleared ${res.cleared} live traffic events`, "success");
      await refreshAll();
    })
  );
}

document.addEventListener("DOMContentLoaded", async () => {
  syncSliders();
  setupEvents();
  await refreshAll();
  try {
    const preview = await api("/api/v1/predict?record_telemetry=false", {
      method: "POST",
      body: JSON.stringify(currentFormPayload()),
    });
    renderPrediction(preview);
  } catch (err) {
    showToast(`Initial preview unavailable: ${err.message}`, "warn");
  }
});

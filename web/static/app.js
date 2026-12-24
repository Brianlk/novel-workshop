"use strict";

const state = {
  providers: [],
  modelName: "style_elm",
  artifactsDir: "",
};

const el = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);
}

function setStatus(message) {
  el("status").textContent = message || "";
}

function probabilityHtml(probabilities) {
  return Object.entries(probabilities || {})
    .map(([name, score]) => `<span class="chip">${escapeHtml(name)} ${(Number(score) * 100).toFixed(1)}%</span>`)
    .join("");
}

async function loadProviders() {
  try {
    const response = await fetch("/api/providers");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.providers = await response.json();
    const select = el("provider");
    select.innerHTML = "";
    state.providers.forEach((provider) => {
      const option = document.createElement("option");
      option.value = provider.id;
      option.textContent = provider.name;
      select.appendChild(option);
    });
    select.addEventListener("change", syncModels);
    if (state.providers.length > 0) syncModels();
  } catch (error) {
    setStatus(`Provider 列表加载失败：${error.message}`);
  }
}

function syncModels() {
  const provider = state.providers.find((item) => item.id === el("provider").value);
  const input = el("model");
  const list = el("model-options");
  list.innerHTML = "";
  if (!provider) {
    input.value = "";
    return;
  }
  provider.models.forEach((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.name;
    list.appendChild(option);
  });
  input.value = provider.models[0] ? provider.models[0].id : "";
}

function radarUrl(path) {
  if (!path) return "";
  const value = String(path);
  if (value.startsWith("/reports/")) return value;
  const name = value.replace(/\\/g, "/").split("/").pop();
  return `/reports/${encodeURIComponent(name)}`;
}

function predictionAuthor(data) {
  return data.predicted_author ?? data.original_author ?? data.author ?? "";
}

function predictionProbabilities(data) {
  return data.probabilities ?? data.original_probabilities ?? {};
}

function renderPrediction(data) {
  el("result").hidden = false;
  el("prediction").innerHTML = `
    <h3>文风识别</h3>
    <p>预测作者：<strong>${escapeHtml(predictionAuthor(data))}</strong></p>
    <div class="chips">${probabilityHtml(predictionProbabilities(data))}</div>`;
}

function consistencyHtml(data) {
  if (typeof data.style_consistent !== "boolean") return "";
  const ok = data.style_consistent;
  const top1 = data.generated_author || "其他作者";
  const label = ok ? "通过" : `未通过（重试后仍偏向 ${top1}）`;
  const color = ok ? "#1a7f37" : "var(--danger)";
  return `
    <div class="consistency" style="border-left:4px solid ${color};padding:8px 12px;background:#f7f8fa;border-radius:6px;margin:8px 0;">
      <p>风格一致性（目标作者 ${escapeHtml(data.original_author ?? data.author ?? "")}）：<strong style="color:${color};">${label}</strong></p>
      <p class="muted">判定依据：${escapeHtml(data.consistency_reason || "")}</p>
      <p class="muted">目标作者概率：${Number(data.target_author_prob ?? 0).toFixed(3)}；特征余弦相似度：${Number(data.vector_cosine ?? 0).toFixed(3)}</p>
    </div>`;
}

function renderPipeline(data) {
  el("result").hidden = false;
  const radar = data.radar_image
    ? `<img class="radar" src="${radarUrl(data.radar_image)}" alt="文风雷达图">`
    : `<p class="muted">雷达图未生成：${escapeHtml(data.radar_error || "不可用")}</p>`;
  const referenceList = (data.references || []).filter((text) => String(text || "").trim());
  const referencesBlock = referenceList.length
    ? `<h4>参考片段</h4><ol>${referenceList.map((text) => `<li>${escapeHtml(text)}</li>`).join("")}</ol>`
    : "";
  const retryInfo = data.retry_used
    ? `<p class="muted">已触发修正重生成：共 ${Number(data.attempts || 2)} 次尝试${data.retry_feedback ? `；反馈：${escapeHtml(data.retry_feedback)}` : ""}</p>`
    : "";
  el("pipeline").innerHTML = `
    <h3>完整链路</h3>
    <p>原文风格：<strong>${escapeHtml(data.original_author ?? data.author ?? "")}</strong></p>
    <div class="chips">${probabilityHtml(data.original_probabilities ?? data.probabilities)}</div>
    <h4>提示词</h4><pre>${escapeHtml(data.prompt)}</pre>
    ${referencesBlock}
    <h4>生成文本</h4><pre class="generated-text" style="max-height:none;">${escapeHtml(data.generated_text)}</pre>
    ${consistencyHtml(data)}
    ${retryInfo}
    <h4>ELM 对生成文的识别明细</h4>
    <p>top1 作者：<strong>${escapeHtml(data.generated_author ?? "")}</strong></p>
    <div class="chips">${probabilityHtml(data.generated_probabilities)}</div>
    <h4>文风雷达图</h4>${radar}`;
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
  return data;
}

async function runPredict() {
  setStatus("正在识别文风……");
  try {
    const data = await postJson("/api/classify/predict", {
      text: el("text").value,
      artifacts_dir: state.artifactsDir || undefined,
      name: state.modelName,
    });
    renderPrediction(data);
    setStatus("识别完成");
  } catch (error) {
    setStatus(`识别失败：${error.message}`);
  }
}

async function runPipeline() {
  setStatus("正在执行完整链路……");
  try {
    const data = await postJson("/api/classify/style-pipeline", {
      text: el("text").value,
      requirement: el("requirement").value,
      provider_id: el("provider").value,
      model: el("model").value,
      api_key: el("apiKey").value,
      artifacts_dir: state.artifactsDir || undefined,
      name: state.modelName,
    });
    renderPrediction(data);
    renderPipeline(data);
    setStatus("完整链路完成");
  } catch (error) {
    setStatus(`完整链路失败：${error.message}`);
  }
}

el("btnPredict").addEventListener("click", runPredict);
el("btnPipeline").addEventListener("click", runPipeline);
loadProviders();

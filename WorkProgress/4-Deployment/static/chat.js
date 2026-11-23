const messages = {
  en: {
    subtitle: "Local GPT chat assistant", chatTitle: "Chat", messageLabel: "Your message",
    clearChat: "Clear chat", clearConfirm: "Clear all chat messages in this browser? Saved training preferences will not be deleted.",
    emptyChat: "Your conversation will appear here.", userRole: "You", assistantRole: "Assistant",
    storageError: "Chat history could not be saved in this browser.", storageReadError: "Chat history could not be loaded in this browser.",
    placeholder: "Ask something...", trainingMode: "Training mode: compare two answers",
    trainingNotice: "When enabled, each submitted message and its answers are saved locally for review. Selected pairs are not added to training automatically. Translation may use external services; avoid sensitive information.",
    send: "Send", response: "Response", choose: "Choose the better response",
    chooseA: "Choose A", chooseB: "Choose B", modelInformation: "Model information",
    darkTheme: "☾ Dark theme", lightTheme: "☀ Light theme", generating: "Generating...",
    saving: "Saving your selection...", saved: "Selection saved for review; it has not been merged into the training data.",
    cacheHit: "Input translation cache: hit", cacheMiss: "Input translation cache: miss",
    emptyMessage: "Enter a message first.", requestFailed: "Request failed",
    noDistinctResponses: "Could not generate a non-empty answer after four attempts. Try another question or improve the model.",
    oneAnswer: "Only one distinct model answer was available",
    writeCorrection: "Write my own answer", correctionTitle: "Write a better answer",
    correctionHelp: "Write a better answer for comparison. Your answer will be translated to English if needed and saved for review; nothing is merged automatically.",
    chooseRejected: "Which model answer is worse than yours?", rejectA: "Answer A", rejectB: "Answer B",
    missingRejected: "Select the model answer that is worse than yours.",
    improvedAnswer: "Your improved answer", improvedPlaceholder: "Write a better answer...",
    saveCorrection: "Save for review", emptyCorrection: "Enter a better answer first.",
    info_author: "Author", info_model_name: "Model name", info_parameters: "Parameters",
    info_weight_size: "Weight size", info_training_time: "Training time", info_training_started: "Training started",
    info_architecture: "Architecture", info_context_length: "Context length", info_generation: "Generation",
    info_training_method: "Training method", info_mean_reward: "Mean reward", info_sft_settings: "SFT settings",
  },
  "zh-TW": {
    subtitle: "本機 GPT 聊天助理", chatTitle: "聊天", messageLabel: "你的訊息",
    clearChat: "清除聊天", clearConfirm: "要清除這個瀏覽器中的所有聊天訊息嗎？已儲存的訓練偏好不會被刪除。",
    emptyChat: "對話將顯示在這裡。", userRole: "你", assistantRole: "助理",
    storageError: "無法在此瀏覽器儲存聊天記錄。", storageReadError: "無法在此瀏覽器讀取聊天記錄。",
    placeholder: "輸入問題……", trainingMode: "訓練模式：比較兩個回答",
    trainingNotice: "啟用後，每次送出的訊息及回答都會儲存在本機以供審核。所選配對不會自動加入訓練資料。翻譯可能使用外部服務，請勿輸入敏感資訊。",
    send: "送出", response: "回答", choose: "選擇較好的回答",
    chooseA: "選擇 A", chooseB: "選擇 B", modelInformation: "模型資訊",
    darkTheme: "☾ 深夜主題", lightTheme: "☀ 淺色主題", generating: "正在生成……",
    saving: "正在儲存選擇……", saved: "已儲存選擇供審核，尚未合併至訓練資料。",
    cacheHit: "輸入翻譯快取：命中", cacheMiss: "輸入翻譯快取：未命中",
    emptyMessage: "請先輸入訊息。", requestFailed: "請求失敗",
    noDistinctResponses: "嘗試四次後仍無法產生非空回答。請換個問題或改善模型。",
    oneAnswer: "模型只能產生一個不同的回答",
    writeCorrection: "自己寫回答", correctionTitle: "寫一個更好的回答",
    correctionHelp: "請寫一個更好的回答以供比較。必要時會翻譯成英文後儲存以供審核，不會自動合併。",
    chooseRejected: "哪個模型回答比你的回答差？", rejectA: "回答 A", rejectB: "回答 B",
    missingRejected: "請選擇比你的回答差的模型回答。",
    improvedAnswer: "你改進後的回答", improvedPlaceholder: "寫一個更好的回答……",
    saveCorrection: "儲存以供審核", emptyCorrection: "請先輸入更好的回答。",
    info_author: "作者", info_model_name: "模型名稱", info_parameters: "參數量",
    info_weight_size: "權重大小", info_training_time: "訓練時間", info_training_started: "訓練開始時間",
    info_architecture: "模型架構", info_context_length: "上下文長度", info_generation: "生成設定",
    info_training_method: "訓練方式", info_mean_reward: "平均獎勵", info_sft_settings: "SFT 設定",
  },
};

const $ = (id) => document.getElementById(id);
let language = localStorage.getItem("small-llm-chat-language") === "zh-TW" ? "zh-TW" : "en";
let theme = localStorage.getItem("small-llm-chat-theme") === "dark" ? "dark" : "light";
let preferenceId = null;
let cacheHit = null;
let statusKey = "";
let hasTwoCandidates = false;
const historyKey = "small-llm-chat-history";
let history = [];

function tr(key) { return messages[language][key] || key; }

function renderSettings() {
  document.documentElement.lang = language === "en" ? "en" : "zh-Hant";
  document.documentElement.dataset.theme = theme;
  document.querySelectorAll("[data-i18n]").forEach((node) => { node.textContent = tr(node.dataset.i18n); });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => { node.placeholder = tr(node.dataset.i18nPlaceholder); });
  $("languageToggle").textContent = language === "en" ? "繁體中文" : "English";
  $("themeToggle").textContent = tr(theme === "dark" ? "lightTheme" : "darkTheme");
  $("themeToggle").setAttribute("aria-pressed", String(theme === "dark"));
  $("cacheStatus").textContent = cacheHit === null ? "" : tr(cacheHit ? "cacheHit" : "cacheMiss");
  if (statusKey) $("status").textContent = tr(statusKey);
  renderHistory();
}

function renderHistory() {
  const container = $("chatHistory");
  container.replaceChildren();
  for (const turn of history) {
    for (const [role, text] of [["user", turn.message], ["assistant", turn.response]]) {
      const bubble = document.createElement("article");
      bubble.className = `chat-message ${role}`;
      const title = document.createElement("strong");
      title.textContent = tr(role === "user" ? "userRole" : "assistantRole");
      const content = document.createElement("pre");
      content.textContent = text;
      bubble.append(title, content);
      container.append(bubble);
    }
  }
  $("emptyChat").hidden = history.length > 0;
  container.scrollTop = container.scrollHeight;
}

function saveHistory() {
  try {
    localStorage.setItem(historyKey, JSON.stringify(history));
    return true;
  } catch (error) {
    showStatus("storageError", true);
    return false;
  }
}

function showStatus(key, error = false) {
  statusKey = key;
  $("status").textContent = tr(key);
  $("status").classList.toggle("error", error);
}

async function post(url, data) {
  const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error || `${tr("requestFailed")}: ${response.status}`);
    error.code = result.error_code;
    throw error;
  }
  return result;
}

$("languageToggle").addEventListener("click", () => {
  language = language === "en" ? "zh-TW" : "en";
  localStorage.setItem("small-llm-chat-language", language);
  renderSettings();
});
$("themeToggle").addEventListener("click", () => {
  theme = theme === "dark" ? "light" : "dark";
  localStorage.setItem("small-llm-chat-theme", theme);
  renderSettings();
});

$("clearChat").addEventListener("click", () => {
  if (!confirm(tr("clearConfirm"))) return;
  try {
    localStorage.removeItem(historyKey);
  } catch (error) {
    showStatus("storageError", true);
    return;
  }
  history = [];
  preferenceId = null;
  cacheHit = null;
  $("message").value = "";
  $("cacheStatus").textContent = "";
  $("choices").hidden = true;
  $("correction").hidden = true;
  $("improvedAnswer").value = "";
  document.querySelectorAll('input[name="rejectedChoice"]').forEach((input) => { input.checked = false; });
  showStatus("");
  renderHistory();
});

$("send").addEventListener("click", async () => {
  const message = $("message").value.trim();
  if (!message) { showStatus("emptyMessage", true); return; }
  $("send").disabled = true;
  $("clearChat").disabled = true;
  $("trainingMode").disabled = true;
  $("choices").hidden = true;
  $("correction").hidden = true;
  $("improvedAnswer").value = "";
  document.querySelectorAll('input[name="rejectedChoice"]').forEach((input) => { input.checked = false; });
  preferenceId = null;
  cacheHit = null;
  $("cacheStatus").textContent = "";
  showStatus("generating");
  try {
    const training = $("trainingMode").checked;
    const context = history.filter((turn) => turn.context && turn.context.prompt.trim() &&
      turn.context.response.trim() && turn.context.prompt.length <= 4000 &&
      turn.context.response.length <= 4000).slice(-20).map((turn) => turn.context);
    const result = await post("/api/chat", {message, training, history: training ? [] : context});
    cacheHit = result.translation_cache_hit;
    $("cacheStatus").textContent = tr(cacheHit ? "cacheHit" : "cacheMiss");
    if (result.preference_id) {
      preferenceId = result.preference_id;
      hasTwoCandidates = !result.needs_correction;
      if (result.needs_correction) {
        $("correctionTitle").dataset.i18n = "oneAnswer";
        $("correctionTitle").textContent = tr("oneAnswer");
        $("rejectedChoices").hidden = true;
        $("originalAnswer").hidden = false;
        $("originalAnswer").textContent = result.responses[0];
        $("improvedAnswer").value = "";
        $("saveCorrection").disabled = false;
        $("correction").hidden = false;
      } else {
        $("responseA").textContent = result.responses[0];
        $("responseB").textContent = result.responses[1];
        document.querySelectorAll("[data-choice]").forEach((button) => { button.disabled = false; });
        $("writeCorrection").disabled = false;
        $("choices").hidden = false;
      }
    }
    const displayedResponse = result.preference_id
      ? result.responses.map((response, index) => `${String.fromCharCode(65 + index)}: ${response}`).join("\n\n")
      : result.response;
    history.push({message, response: displayedResponse, context: result.context && result.context.response ? result.context : null});
    $("message").value = "";
    renderHistory();
    if (saveHistory()) showStatus("");
  } catch (error) {
    if (error.code === "no_distinct_responses") {
      showStatus("noDistinctResponses", true);
    } else {
      statusKey = "";
      $("status").textContent = error.message;
      $("status").classList.add("error");
    }
  } finally {
    $("send").disabled = false;
    $("clearChat").disabled = false;
    $("trainingMode").disabled = false;
  }
});

document.querySelectorAll("[data-choice]").forEach((button) => {
  button.addEventListener("click", async () => {
    if (!preferenceId) return;
    document.querySelectorAll("[data-choice]").forEach((item) => { item.disabled = true; });
    $("writeCorrection").disabled = true;
    $("saveCorrection").disabled = true;
    $("send").disabled = true;
    $("clearChat").disabled = true;
    $("trainingMode").disabled = true;
    showStatus("saving");
    try {
      await post("/api/preferences", {id: preferenceId, choice: button.dataset.choice});
      preferenceId = null;
      showStatus("saved");
    } catch (error) {
      statusKey = "";
      $("status").textContent = error.message;
      $("status").classList.add("error");
      document.querySelectorAll("[data-choice]").forEach((item) => { item.disabled = false; });
      $("writeCorrection").disabled = false;
      $("saveCorrection").disabled = false;
    } finally {
      $("send").disabled = false;
      $("clearChat").disabled = false;
      $("trainingMode").disabled = false;
    }
  });
});

$("writeCorrection").addEventListener("click", () => {
  if (!preferenceId) return;
  $("correctionTitle").dataset.i18n = "correctionTitle";
  $("correctionTitle").textContent = tr("correctionTitle");
  $("originalAnswer").hidden = true;
  $("rejectedChoices").hidden = false;
  $("saveCorrection").disabled = false;
  $("correction").hidden = false;
  $("improvedAnswer").focus();
});

$("saveCorrection").addEventListener("click", async () => {
  const answer = $("improvedAnswer").value.trim();
  if (!answer) { showStatus("emptyCorrection", true); return; }
  if (!preferenceId) return;
  const rejected = document.querySelector('input[name="rejectedChoice"]:checked');
  if (hasTwoCandidates && !rejected) { showStatus("missingRejected", true); return; }
  $("send").disabled = true;
  $("clearChat").disabled = true;
  $("trainingMode").disabled = true;
  $("saveCorrection").disabled = true;
  $("writeCorrection").disabled = true;
  document.querySelectorAll("[data-choice]").forEach((item) => { item.disabled = true; });
  showStatus("saving");
  try {
    const data = {id: preferenceId, choice: "correction", answer};
    if (hasTwoCandidates) data.rejected_choice = rejected.value;
    await post("/api/preferences", data);
    preferenceId = null;
    showStatus("saved");
  } catch (error) {
    statusKey = "";
    $("status").textContent = error.message;
    $("status").classList.add("error");
    $("saveCorrection").disabled = false;
    $("writeCorrection").disabled = false;
    document.querySelectorAll("[data-choice]").forEach((item) => { item.disabled = false; });
  } finally {
    $("send").disabled = false;
    $("clearChat").disabled = false;
    $("trainingMode").disabled = false;
  }
});

try {
  const saved = JSON.parse(localStorage.getItem(historyKey) || "[]");
  if (!Array.isArray(saved) || saved.some((turn) =>
    !turn || typeof turn.message !== "string" || typeof turn.response !== "string" ||
    (turn.context !== null && turn.context !== undefined &&
      (!turn.context || typeof turn.context.prompt !== "string" || typeof turn.context.response !== "string")))) {
    throw new Error("Invalid chat history");
  }
  history = saved;
} catch (error) {
  showStatus("storageReadError", true);
}
renderSettings();

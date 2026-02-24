const STORAGE_SESSIONS = "danny_chat_sessions_v1";
const STORAGE_ACTIVE_SESSION = "danny_chat_active_session_v1";
const STORAGE_API_BASE = "danny_api_base_v1";
const DEFAULT_API_CANDIDATES = ["http://127.0.0.1:8010", "http://127.0.0.1:8000"];

const sessionList = document.getElementById("sessionList");
const newChatBtn = document.getElementById("newChatBtn");
const chatTitle = document.getElementById("chatTitle");
const chatStream = document.getElementById("chatStream");
const chatEmpty = document.getElementById("chatEmpty");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const composerHint = document.getElementById("composerHint");

const settingsBtn = document.getElementById("settingsBtn");
const moodCheckBtn = document.getElementById("moodCheckBtn");
const closeSettingsBtn = document.getElementById("closeSettingsBtn");
const settingsModal = document.getElementById("settingsModal");
const alarmsBtn = document.getElementById("alarmsBtn");
const closeAlarmsBtn = document.getElementById("closeAlarmsBtn");
const alarmsModal = document.getElementById("alarmsModal");
const refreshAlarmsBtn = document.getElementById("refreshAlarmsBtn");
const stopAlarmBtn = document.getElementById("stopAlarmBtn");
const alarmsList = document.getElementById("alarmsList");
const alarmsMessage = document.getElementById("alarmsMessage");
const runtimePills = document.getElementById("runtimePills");
const statusJson = document.getElementById("statusJson");
const actionModeText = document.getElementById("actionModeText");
const toggleDryRunBtn = document.getElementById("toggleDryRunBtn");
const micStatusBadge = document.getElementById("micStatusBadge");
const cameraStatusBadge = document.getElementById("cameraStatusBadge");
const toggleMicMonitorBtn = document.getElementById("toggleMicMonitorBtn");
const toggleCameraMonitorBtn = document.getElementById("toggleCameraMonitorBtn");
const deviceHint = document.getElementById("deviceHint");

const shortcutForm = document.getElementById("shortcutForm");
const shortcutName = document.getElementById("shortcutName");
const shortcutPath = document.getElementById("shortcutPath");
const shortcutArgs = document.getElementById("shortcutArgs");
const shortcutsBody = document.getElementById("shortcutsBody");
const settingsMessage = document.getElementById("settingsMessage");

const memoryImportForm = document.getElementById("memoryImportForm");
const memoryParagraph = document.getElementById("memoryParagraph");
const refreshMemoryBtn = document.getElementById("refreshMemoryBtn");
const memoryBody = document.getElementById("memoryBody");
const memoryMessage = document.getElementById("memoryMessage");
const replyStyleForm = document.getElementById("replyStyleForm");
const replyStyleSelect = document.getElementById("replyStyleSelect");
const correctionForm = document.getElementById("correctionForm");
const correctionWrong = document.getElementById("correctionWrong");
const correctionRight = document.getElementById("correctionRight");
const correctionsBody = document.getElementById("correctionsBody");
const prefsMessage = document.getElementById("prefsMessage");
const emailSettingsForm = document.getElementById("emailSettingsForm");
const smtpHost = document.getElementById("smtpHost");
const smtpPort = document.getElementById("smtpPort");
const smtpUsername = document.getElementById("smtpUsername");
const smtpPassword = document.getElementById("smtpPassword");
const smtpFromEmail = document.getElementById("smtpFromEmail");
const smtpUseTls = document.getElementById("smtpUseTls");
const emailSendForm = document.getElementById("emailSendForm");
const emailTo = document.getElementById("emailTo");
const emailSubject = document.getElementById("emailSubject");
const emailBody = document.getElementById("emailBody");
const emailMessage = document.getElementById("emailMessage");
const emailContactForm = document.getElementById("emailContactForm");
const emailContactName = document.getElementById("emailContactName");
const emailContactAddress = document.getElementById("emailContactAddress");
const emailContactsBody = document.getElementById("emailContactsBody");
const todoForm = document.getElementById("todoForm");
const todoInput = document.getElementById("todoInput");
const todoRefreshBtn = document.getElementById("todoRefreshBtn");
const todoClearDoneBtn = document.getElementById("todoClearDoneBtn");
const todoBody = document.getElementById("todoBody");
const todoMessage = document.getElementById("todoMessage");
const reminderForm = document.getElementById("reminderForm");
const reminderMessageInput = document.getElementById("reminderMessageInput");
const reminderWhenInput = document.getElementById("reminderWhenInput");
const reminderRefreshBtn = document.getElementById("reminderRefreshBtn");
const reminderCancelNextBtn = document.getElementById("reminderCancelNextBtn");
const remindersBody = document.getElementById("remindersBody");
const remindersMessage = document.getElementById("remindersMessage");

const state = {
  apiBase: "",
  online: false,
  currentDryRun: true,
  status: null,
  sessions: [],
  activeSessionId: "",
  isSending: false,
  assistantPhase: "idle",
  micPermission: "unknown",
  cameraPermission: "unknown",
  micMonitorStream: null,
  cameraMonitorStream: null,
  alarms: [],
  activeAlarmId: null,
};

function createId(prefix = "id") {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function timestampNow() {
  return new Date().toISOString();
}

function formatTimestamp(iso) {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "--:--";
  }
}

function normalizeApiBase(raw) {
  const candidate = String(raw || "").trim().replace(/\/+$/, "");
  if (!candidate) {
    return "";
  }
  if (!/^https?:\/\//i.test(candidate)) {
    return `http://${candidate}`;
  }
  return candidate;
}

function setSettingsMessage(text, isError = false) {
  settingsMessage.textContent = text || "";
  settingsMessage.style.color = isError ? "#7f2a21" : "";
}

function setMemoryMessage(text, isError = false) {
  memoryMessage.textContent = text || "";
  memoryMessage.style.color = isError ? "#7f2a21" : "";
}

function setPrefsMessage(text, isError = false) {
  prefsMessage.textContent = text || "";
  prefsMessage.style.color = isError ? "#7f2a21" : "";
}

function setEmailMessage(text, isError = false) {
  emailMessage.textContent = text || "";
  emailMessage.style.color = isError ? "#7f2a21" : "";
}

function setTodoMessage(text, isError = false) {
  todoMessage.textContent = text || "";
  todoMessage.style.color = isError ? "#7f2a21" : "";
}

function setRemindersMessage(text, isError = false) {
  remindersMessage.textContent = text || "";
  remindersMessage.style.color = isError ? "#7f2a21" : "";
}

function setAlarmsMessage(text, isError = false) {
  alarmsMessage.textContent = text || "";
  alarmsMessage.style.color = isError ? "#7f2a21" : "";
}

function getActiveSession() {
  return state.sessions.find((item) => item.id === state.activeSessionId) || null;
}

function saveSessionState() {
  localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(state.sessions));
  localStorage.setItem(STORAGE_ACTIVE_SESSION, state.activeSessionId);
}

function loadSessionState() {
  let sessions = [];
  try {
    const parsed = JSON.parse(localStorage.getItem(STORAGE_SESSIONS) || "[]");
    if (Array.isArray(parsed)) {
      sessions = parsed.filter((item) => item && typeof item.id === "string");
    }
  } catch {
    sessions = [];
  }
  if (!sessions.length) {
    sessions = [createSessionData("New chat")];
  }
  state.sessions = sessions;
  const storedActive = localStorage.getItem(STORAGE_ACTIVE_SESSION) || "";
  state.activeSessionId = sessions.some((item) => item.id === storedActive)
    ? storedActive
    : sessions[0].id;
  saveSessionState();
}

function createSessionData(title = "New chat") {
  const now = timestampNow();
  return {
    id: createId("chat"),
    title,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

function createSession(title = "New chat") {
  const session = createSessionData(title);
  state.sessions.unshift(session);
  state.activeSessionId = session.id;
  saveSessionState();
  renderSessionList();
  renderChat();
}

function deleteSession(id) {
  if (state.sessions.length <= 1) {
    state.sessions = [createSessionData("New chat")];
    state.activeSessionId = state.sessions[0].id;
    saveSessionState();
    renderSessionList();
    renderChat();
    return;
  }
  state.sessions = state.sessions.filter((item) => item.id !== id);
  if (!state.sessions.some((item) => item.id === state.activeSessionId)) {
    state.activeSessionId = state.sessions[0].id;
  }
  saveSessionState();
  renderSessionList();
  renderChat();
}

function setActiveSession(id) {
  if (!state.sessions.some((item) => item.id === id)) {
    return;
  }
  state.activeSessionId = id;
  saveSessionState();
  renderSessionList();
  renderChat();
}

function maybePromoteSession(sessionId) {
  const index = state.sessions.findIndex((item) => item.id === sessionId);
  if (index <= 0) {
    return;
  }
  const [selected] = state.sessions.splice(index, 1);
  state.sessions.unshift(selected);
}

function appendMessage(role, text, extra = {}) {
  const session = getActiveSession();
  if (!session) {
    return;
  }
  const cleanText = String(text || "").trim();
  if (!cleanText) {
    return;
  }
  const message = {
    id: createId("msg"),
    role,
    text: cleanText,
    source: extra.source || "text",
    intent: extra.intent || "",
    detail: extra.detail || "",
    createdAt: timestampNow(),
  };
  session.messages.push(message);
  session.updatedAt = message.createdAt;
  if (role === "user" && (session.title === "New chat" || !session.title)) {
    session.title = cleanText.slice(0, 48);
  }
  maybePromoteSession(session.id);
  state.activeSessionId = session.id;
  saveSessionState();
  renderSessionList();
  renderChat();
}

function renderSessionList() {
  sessionList.innerHTML = "";
  for (const session of state.sessions) {
    const row = document.createElement("article");
    row.className = `session-item ${session.id === state.activeSessionId ? "active" : ""}`;

    const button = document.createElement("button");
    button.type = "button";
    button.className = "session-button";
    button.addEventListener("click", () => setActiveSession(session.id));

    const title = document.createElement("span");
    title.className = "session-title";
    title.textContent = session.title || "Untitled chat";
    button.appendChild(title);

    const timeChip = document.createElement("span");
    timeChip.className = "session-time";
    timeChip.textContent = formatTimestamp(session.updatedAt);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "delete-session";
    remove.textContent = "x";
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      deleteSession(session.id);
    });

    row.appendChild(button);
    row.appendChild(timeChip);
    row.appendChild(remove);
    sessionList.appendChild(row);
  }
}

function renderChat() {
  const session = getActiveSession();
  chatStream.innerHTML = "";
  chatTitle.textContent = session?.title || "New chat";

  if (!session || !session.messages.length) {
    chatEmpty.style.display = "block";
    return;
  }
  chatEmpty.style.display = "none";

  for (const item of session.messages) {
    const wrapper = document.createElement("article");
    wrapper.className = `message ${item.role}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = item.text;
    wrapper.appendChild(bubble);
    chatStream.appendChild(wrapper);
  }

  if (state.assistantPhase !== "idle") {
    const wrapper = document.createElement("article");
    wrapper.className = "message assistant typing";

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    const label = document.createElement("span");
    label.className = "typing-label";
    label.textContent = state.assistantPhase === "speaking" ? "Danny is speaking" : "Danny is thinking";

    const dots = document.createElement("span");
    dots.className = "typing-dots";
    for (let i = 0; i < 3; i += 1) {
      const dot = document.createElement("i");
      dots.appendChild(dot);
    }

    bubble.appendChild(label);
    bubble.appendChild(dots);
    wrapper.appendChild(bubble);
    chatStream.appendChild(wrapper);
  }

  chatStream.scrollTop = chatStream.scrollHeight;
}

function setOnlineStatus(isOnline, text) {
  state.online = Boolean(isOnline);
  sendBtn.disabled = !state.online || state.isSending;
  moodCheckBtn.disabled = !state.online || state.isSending;
  if (!state.isSending) {
    composerHint.textContent = state.online
      ? "Type and press Enter to send. Shift+Enter for a new line."
      : `Backend offline: ${text}`;
  }
}

function renderRuntimePills(status) {
  runtimePills.innerHTML = "";
  const pairs = [
    ["wake", status.wake_service_running],
    ["stt", status.stt_service_running],
    ["tts", status.tts_service_running],
    ["gesture", status.gesture_service_running],
    ["gesture-mode", status.gesture_enabled],
    ["memory", status.memory_enabled],
    ["conversation", status.conversation_active],
    ["sleeping", status.sleeping],
    ["dry-run", status.actions_dry_run],
  ];
  for (const [label, value] of pairs) {
    const pill = document.createElement("span");
    pill.className = `pill ${value ? "ok" : "bad"}`;
    pill.textContent = `${label}: ${value ? "on" : "off"}`;
    runtimePills.appendChild(pill);
  }
}

function setActionMode(dryRun) {
  state.currentDryRun = Boolean(dryRun);
  actionModeText.textContent = state.currentDryRun
    ? "Action mode: dry run (safe simulation)"
    : "Action mode: live control";
  toggleDryRunBtn.textContent = state.currentDryRun ? "Enable Live Control" : "Enable Dry Run";
  toggleDryRunBtn.className = `btn ${state.currentDryRun ? "btn-subtle" : "btn-danger"}`;
}

async function request(path, options = {}, timeoutMs = 9000) {
  if (!state.apiBase) {
    throw new Error("API base is not configured.");
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = {
      ...(options.headers || {}),
    };
    if (options.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    let response;
    try {
      response = await fetch(`${state.apiBase}${path}`, {
        ...options,
        headers,
        signal: controller.signal,
      });
    } catch (error) {
      if (error?.name === "AbortError") {
        throw new Error(`Request timeout after ${Math.round(timeoutMs / 1000)}s`);
      }
      throw error;
    }
    const text = await response.text();
    let payload = {};
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = { raw: text };
      }
    }
    if (!response.ok) {
      const detail = payload.detail || response.statusText;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return payload;
  } finally {
    clearTimeout(timer);
  }
}

async function canReachApi(base, timeoutMs = 1800) {
  const normalized = normalizeApiBase(base);
  if (!normalized) {
    return false;
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${normalized}/health`, { signal: controller.signal });
    if (!response.ok) {
      return false;
    }
    const payload = await response.json();
    return payload.status === "ok";
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

async function detectApiBase() {
  const stored = normalizeApiBase(localStorage.getItem(STORAGE_API_BASE) || "");
  const candidates = [stored, ...DEFAULT_API_CANDIDATES].filter(Boolean);
  for (const candidate of candidates) {
    if (await canReachApi(candidate)) {
      return normalizeApiBase(candidate);
    }
  }
  return stored || DEFAULT_API_CANDIDATES[0];
}

async function refreshStatus() {
  if (!state.apiBase) {
    setOnlineStatus(false, "API base missing.");
    return;
  }
  try {
    const [health, status] = await Promise.all([
      request("/health", { method: "GET" }, 3000),
      request("/status", { method: "GET" }, 3500),
    ]);
    state.status = status;
    setOnlineStatus(health.status === "ok", `Online at ${state.apiBase}`);
    renderRuntimePills(status);
    setActionMode(status.actions_dry_run);
    statusJson.textContent = JSON.stringify(status, null, 2);
    if (!alarmsModal.classList.contains("hidden")) {
      await refreshAlarms();
    }
  } catch (error) {
    setOnlineStatus(false, `Offline at ${state.apiBase}`);
    runtimePills.innerHTML = "";
    statusJson.textContent = JSON.stringify(
      { error: "Could not load runtime status.", detail: String(error) },
      null,
      2
    );
  }
}

function renderShortcuts(shortcuts) {
  shortcutsBody.innerHTML = "";
  const rows = Array.isArray(shortcuts) ? shortcuts : [];
  if (!rows.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 3;
    cell.className = "empty-row";
    cell.textContent = "No shortcuts saved.";
    row.appendChild(cell);
    shortcutsBody.appendChild(row);
    return;
  }
  for (const item of rows) {
    const row = document.createElement("tr");

    const nameCell = document.createElement("td");
    nameCell.textContent = item.name || "";
    row.appendChild(nameCell);

    const commandCell = document.createElement("td");
    commandCell.textContent = Array.isArray(item.command) ? item.command.join(" ") : "";
    row.appendChild(commandCell);

    const actionCell = document.createElement("td");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "btn btn-danger";
    remove.textContent = "Delete";
    remove.addEventListener("click", async () => {
      try {
        await request(`/settings/apps/${encodeURIComponent(item.name)}`, { method: "DELETE" });
        setSettingsMessage(`Removed shortcut: ${item.name}`);
        await refreshShortcuts();
      } catch (error) {
        setSettingsMessage(`Delete failed: ${String(error)}`, true);
      }
    });
    actionCell.appendChild(remove);
    row.appendChild(actionCell);
    shortcutsBody.appendChild(row);
  }
}

async function refreshShortcuts() {
  try {
    const payload = await request("/settings/apps", { method: "GET" }, 5000);
    renderShortcuts(payload.shortcuts || []);
  } catch (error) {
    setSettingsMessage(`Could not load shortcuts: ${String(error)}`, true);
  }
}

function renderMemory(facts) {
  memoryBody.innerHTML = "";
  const rows = Array.isArray(facts) ? facts : [];
  if (!rows.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 2;
    cell.className = "empty-row";
    cell.textContent = "No memory saved yet.";
    row.appendChild(cell);
    memoryBody.appendChild(row);
    return;
  }
  for (const item of rows) {
    const row = document.createElement("tr");
    const field = document.createElement("td");
    field.textContent = String(item.field || "").replaceAll("_", " ");
    row.appendChild(field);

    const values = document.createElement("td");
    values.textContent = Array.isArray(item.values) ? item.values.join(", ") : "";
    row.appendChild(values);
    memoryBody.appendChild(row);
  }
}

async function refreshMemory() {
  try {
    const payload = await request("/settings/memory", { method: "GET" }, 5000);
    renderMemory(payload.facts || []);
  } catch (error) {
    setMemoryMessage(`Could not load memory: ${String(error)}`, true);
  }
}

function renderCorrections(corrections) {
  correctionsBody.innerHTML = "";
  const entries = Object.entries(corrections || {});
  if (!entries.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 3;
    cell.className = "empty-row";
    cell.textContent = "No corrections saved.";
    row.appendChild(cell);
    correctionsBody.appendChild(row);
    return;
  }
  for (const [wrong, right] of entries.sort((a, b) => a[0].localeCompare(b[0]))) {
    const row = document.createElement("tr");
    const wrongCell = document.createElement("td");
    wrongCell.textContent = wrong;
    row.appendChild(wrongCell);
    const rightCell = document.createElement("td");
    rightCell.textContent = right;
    row.appendChild(rightCell);
    const actionCell = document.createElement("td");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "btn btn-danger";
    remove.textContent = "Delete";
    remove.addEventListener("click", async () => {
      try {
        const payload = await request("/preferences/corrections/remove", {
          method: "POST",
          body: JSON.stringify({ wrong }),
        });
        renderCorrections(payload.input_corrections || {});
        setPrefsMessage("Correction removed.");
      } catch (error) {
        setPrefsMessage(`Remove failed: ${String(error)}`, true);
      }
    });
    actionCell.appendChild(remove);
    row.appendChild(actionCell);
    correctionsBody.appendChild(row);
  }
}

async function refreshPreferences() {
  try {
    const payload = await request("/preferences", { method: "GET" }, 5000);
    replyStyleSelect.value = payload.reply_style || "auto";
    renderCorrections(payload.input_corrections || {});
  } catch (error) {
    setPrefsMessage(`Could not load preferences: ${String(error)}`, true);
  }
}

async function refreshEmailSettings() {
  try {
    const payload = await request("/email/settings", { method: "GET" }, 5000);
    smtpHost.value = payload.smtp_host || "";
    smtpPort.value = payload.smtp_port || 587;
    smtpUsername.value = payload.username || "";
    smtpFromEmail.value = payload.from_email || "";
    smtpUseTls.checked = Boolean(payload.use_tls);
    if (!payload.configured) {
      setEmailMessage("Email is not configured yet.");
    } else {
      setEmailMessage("Email settings loaded.");
    }
  } catch (error) {
    setEmailMessage(`Could not load email settings: ${String(error)}`, true);
  }
}

function renderEmailContacts(contacts) {
  emailContactsBody.innerHTML = "";
  const rows = Array.isArray(contacts) ? contacts : [];
  if (!rows.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 3;
    cell.className = "empty-row";
    cell.textContent = "No contacts saved yet.";
    row.appendChild(cell);
    emailContactsBody.appendChild(row);
    return;
  }
  for (const item of rows) {
    const row = document.createElement("tr");
    const nameCell = document.createElement("td");
    nameCell.textContent = item.name || "";
    row.appendChild(nameCell);

    const emailCell = document.createElement("td");
    emailCell.textContent = item.email || "";
    row.appendChild(emailCell);

    const actionCell = document.createElement("td");
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn btn-danger";
    removeBtn.textContent = "Remove";
    removeBtn.addEventListener("click", async () => {
      try {
        await request(`/email/contacts/${encodeURIComponent(item.name)}`, { method: "DELETE" });
        setEmailMessage(`Removed contact: ${item.name}`);
        await refreshEmailContacts();
      } catch (error) {
        setEmailMessage(`Could not remove contact: ${String(error)}`, true);
      }
    });
    actionCell.appendChild(removeBtn);
    row.appendChild(actionCell);
    emailContactsBody.appendChild(row);
  }
}

async function refreshEmailContacts() {
  try {
    const payload = await request("/email/contacts", { method: "GET" }, 5000);
    renderEmailContacts(payload.contacts || []);
  } catch (error) {
    setEmailMessage(`Could not load contacts: ${String(error)}`, true);
  }
}

function renderTodos(tasks) {
  todoBody.innerHTML = "";
  const rows = Array.isArray(tasks) ? tasks : [];
  if (!rows.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 3;
    cell.className = "empty-row";
    cell.textContent = "No tasks yet.";
    row.appendChild(cell);
    todoBody.appendChild(row);
    return;
  }
  for (const item of rows) {
    const row = document.createElement("tr");
    const textCell = document.createElement("td");
    textCell.textContent = item.text || "";
    row.appendChild(textCell);
    const statusCell = document.createElement("td");
    statusCell.textContent = item.done ? "done" : "open";
    row.appendChild(statusCell);
    const actionCell = document.createElement("td");
    if (!item.done) {
      const doneBtn = document.createElement("button");
      doneBtn.type = "button";
      doneBtn.className = "btn btn-subtle";
      doneBtn.textContent = "Done";
      doneBtn.addEventListener("click", async () => {
        try {
          await request("/todos/complete", {
            method: "POST",
            body: JSON.stringify({ selector: item.task_id }),
          });
          await refreshTodos();
        } catch (error) {
          setTodoMessage(`Done failed: ${String(error)}`, true);
        }
      });
      actionCell.appendChild(doneBtn);
    }
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "btn btn-danger";
    removeBtn.textContent = "Remove";
    removeBtn.addEventListener("click", async () => {
      try {
        await request("/todos/remove", {
          method: "POST",
          body: JSON.stringify({ selector: item.task_id }),
        });
        await refreshTodos();
      } catch (error) {
        setTodoMessage(`Remove failed: ${String(error)}`, true);
      }
    });
    actionCell.appendChild(removeBtn);
    row.appendChild(actionCell);
    todoBody.appendChild(row);
  }
}

async function refreshTodos() {
  try {
    const payload = await request("/todos?include_done=true", { method: "GET" }, 5000);
    renderTodos(payload.tasks || []);
  } catch (error) {
    setTodoMessage(`Could not load to-do list: ${String(error)}`, true);
  }
}

function renderRemindersTable(reminders) {
  remindersBody.innerHTML = "";
  const rows = Array.isArray(reminders) ? reminders : [];
  if (!rows.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 4;
    cell.className = "empty-row";
    cell.textContent = "No reminders.";
    row.appendChild(cell);
    remindersBody.appendChild(row);
    return;
  }
  for (const item of rows) {
    const row = document.createElement("tr");
    const whenCell = document.createElement("td");
    whenCell.textContent = item.remind_at_local || "--";
    row.appendChild(whenCell);
    const messageCell = document.createElement("td");
    messageCell.textContent = item.message || "";
    row.appendChild(messageCell);
    const statusCell = document.createElement("td");
    statusCell.textContent = item.status || "";
    row.appendChild(statusCell);
    const actionCell = document.createElement("td");
    if (item.status === "scheduled") {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn btn-danger";
      cancelBtn.textContent = "Cancel";
      cancelBtn.addEventListener("click", async () => {
        try {
          await request(`/reminders/${encodeURIComponent(item.reminder_id)}`, { method: "DELETE" });
          await refreshRemindersTable();
        } catch (error) {
          setRemindersMessage(`Cancel failed: ${String(error)}`, true);
        }
      });
      actionCell.appendChild(cancelBtn);
    }
    row.appendChild(actionCell);
    remindersBody.appendChild(row);
  }
}

async function refreshRemindersTable() {
  try {
    const payload = await request("/reminders?include_done=true", { method: "GET" }, 5000);
    renderRemindersTable(payload.reminders || []);
  } catch (error) {
    setRemindersMessage(`Could not load reminders: ${String(error)}`, true);
  }
}

function formatRemaining(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  if (total < 60) {
    return `${total}s`;
  }
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  if (mins < 60) {
    return `${mins}m ${secs}s`;
  }
  const hours = Math.floor(mins / 60);
  const remMins = mins % 60;
  return `${hours}h ${remMins}m`;
}

function renderAlarms(data) {
  const alarms = Array.isArray(data?.alarms) ? data.alarms : [];
  const activeAlarmId = data?.active_alarm_id || null;
  state.alarms = alarms;
  state.activeAlarmId = activeAlarmId;

  alarmsList.innerHTML = "";
  stopAlarmBtn.disabled = !activeAlarmId;

  if (!alarms.length) {
    const empty = document.createElement("p");
    empty.className = "status-text";
    empty.textContent = "No alarms scheduled.";
    alarmsList.appendChild(empty);
    return;
  }

  for (const alarm of alarms) {
    const row = document.createElement("article");
    row.className = `alarm-row ${alarm.is_active ? "active" : ""}`;

    const details = document.createElement("div");
    details.className = "alarm-details";

    const title = document.createElement("p");
    title.className = "alarm-title";
    title.textContent = alarm.scheduled_for_local || "Alarm";

    const meta = document.createElement("p");
    meta.className = "alarm-meta";
    const status = alarm.is_active ? "ringing" : (alarm.status || "scheduled");
    meta.textContent = `Status: ${status} | Remaining: ${formatRemaining(alarm.seconds_remaining)}`;

    details.appendChild(title);
    details.appendChild(meta);

    const actions = document.createElement("div");
    actions.className = "alarm-actions";

    if (alarm.is_active) {
      const badge = document.createElement("span");
      badge.className = "alarm-badge";
      badge.textContent = "Active";
      actions.appendChild(badge);
    }

    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn btn-subtle";
    cancelBtn.textContent = "Cancel";
    cancelBtn.addEventListener("click", async () => {
      cancelBtn.disabled = true;
      try {
        const payload = await request(`/alarms/${encodeURIComponent(alarm.alarm_id)}`, {
          method: "DELETE",
        });
        setAlarmsMessage(payload.message || "Alarm cancelled.");
      } catch (error) {
        setAlarmsMessage(`Cancel failed: ${String(error)}`, true);
      } finally {
        cancelBtn.disabled = false;
        await refreshAlarms();
        await refreshStatus();
      }
    });
    actions.appendChild(cancelBtn);

    row.appendChild(details);
    row.appendChild(actions);
    alarmsList.appendChild(row);
  }
}

async function refreshAlarms() {
  try {
    const payload = await request("/alarms", { method: "GET" }, 5000);
    renderAlarms(payload);
  } catch (error) {
    setAlarmsMessage(`Could not load alarms: ${String(error)}`, true);
  }
}

function speechFriendlyText(raw) {
  let text = String(raw || "");
  text = text.replace(/https?:\/\/\S+/gi, " ");
  text = text.replace(/www\.\S+/gi, " ");
  text = text.replace(/[<>{}[\]`*_#]/g, " ");
  text = text.replace(/\s+/g, " ").trim();
  return text.slice(0, 900);
}

async function speakReply(text) {
  const spoken = speechFriendlyText(text);
  if (!spoken) {
    return;
  }
  try {
    await request(
      "/tts/speak",
      {
        method: "POST",
        body: JSON.stringify({ text: spoken }),
      },
      15000
    );
  } catch {
    // Do not block chat flow if TTS fails.
  }
}

async function submitMessage(rawText, source = "text") {
  const text = String(rawText || "").trim();
  if (!text || state.isSending) {
    return;
  }
  appendMessage("user", text, { source });
  state.isSending = true;
  state.assistantPhase = "thinking";
  sendBtn.disabled = true;
  renderChat();
  composerHint.textContent = "Danny is thinking...";

  try {
    const payload = await request(
      "/command",
      {
        method: "POST",
        body: JSON.stringify({ text }),
      },
      180000
    );
    const reply = payload.assistant_reply || "Done.";
    const detail = payload.action_detail || "";
    appendMessage("assistant", reply, {
      source,
      intent: payload.intent || "",
      detail,
    });
    if (source === "voice") {
      state.assistantPhase = "speaking";
      renderChat();
      composerHint.textContent = "Danny is speaking...";
      await speakReply(reply);
    }
    await refreshStatus();
  } catch (error) {
    appendMessage("system", `Request failed: ${String(error)}`, { source });
  } finally {
    state.isSending = false;
    state.assistantPhase = "idle";
    renderChat();
    sendBtn.disabled = !state.online;
    composerHint.textContent = "Type and press Enter to send. Shift+Enter for a new line.";
  }
}

async function sendFromInput() {
  const text = messageInput.value.trim();
  if (!text) {
    return;
  }
  messageInput.value = "";
  autoResizeComposerInput();
  await submitMessage(text, "text");
}

async function checkMoodFromButton() {
  if (state.isSending) {
    return;
  }
  if (!state.online) {
    appendMessage("system", "Backend is offline. Start Danny and try again.", { source: "text" });
    return;
  }
  appendMessage("user", "Check my mood.", { source: "text" });
  state.isSending = true;
  state.assistantPhase = "thinking";
  renderChat();
  sendBtn.disabled = true;
  moodCheckBtn.disabled = true;
  composerHint.textContent = "Checking mood from camera...";
  try {
    const payload = await request("/emotion/check", { method: "POST" }, 30000);
    const reply = payload.message || "Mood check complete.";
    appendMessage("assistant", reply, {
      source: "text",
      intent: "emotion_check",
      detail: payload.ok ? "emotion:ok" : `emotion:error:${payload.error_code || "unknown"}`,
    });
    await refreshStatus();
  } catch (error) {
    appendMessage("system", `Mood check failed: ${String(error)}`, { source: "text" });
  } finally {
    state.isSending = false;
    state.assistantPhase = "idle";
    renderChat();
    sendBtn.disabled = !state.online;
    moodCheckBtn.disabled = !state.online;
    composerHint.textContent = "Type and press Enter to send. Shift+Enter for a new line.";
  }
}

function autoResizeComposerInput() {
  messageInput.style.height = "auto";
  const height = Math.max(22, Math.min(messageInput.scrollHeight, 120));
  messageInput.style.height = `${height}px`;
}

async function queryPermissionStatus(name) {
  if (!navigator.permissions || !navigator.permissions.query) {
    return "unknown";
  }
  try {
    const status = await navigator.permissions.query({ name });
    return status.state || "unknown";
  } catch {
    return "unknown";
  }
}

function streamActive(stream) {
  if (!stream) {
    return false;
  }
  return stream.getTracks().some((track) => track.readyState === "live");
}

function updateDeviceStatusBadges() {
  const micOn = streamActive(state.micMonitorStream);
  const cameraOn = streamActive(state.cameraMonitorStream);

  micStatusBadge.textContent = micOn ? "on" : "off";
  micStatusBadge.className = `badge ${micOn ? "ok" : "bad"}`;
  toggleMicMonitorBtn.textContent = micOn ? "Disable" : "Enable";

  cameraStatusBadge.textContent = cameraOn ? "on" : "off";
  cameraStatusBadge.className = `badge ${cameraOn ? "ok" : "bad"}`;
  toggleCameraMonitorBtn.textContent = cameraOn ? "Disable" : "Enable";

  deviceHint.textContent = `Mic permission: ${state.micPermission} | Camera permission: ${state.cameraPermission}`;
}

async function refreshDevicePermissions() {
  state.micPermission = await queryPermissionStatus("microphone");
  state.cameraPermission = await queryPermissionStatus("camera");
  updateDeviceStatusBadges();
}

function stopStream(stream) {
  if (!stream) {
    return;
  }
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

async function toggleMicMonitor() {
  if (streamActive(state.micMonitorStream)) {
    stopStream(state.micMonitorStream);
    state.micMonitorStream = null;
    await refreshDevicePermissions();
    return;
  }
  try {
    state.micMonitorStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
  } catch (error) {
    deviceHint.textContent = `Mic access failed: ${String(error)}`;
  }
  await refreshDevicePermissions();
}

async function toggleCameraMonitor() {
  if (streamActive(state.cameraMonitorStream)) {
    stopStream(state.cameraMonitorStream);
    state.cameraMonitorStream = null;
    await refreshDevicePermissions();
    return;
  }
  try {
    state.cameraMonitorStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  } catch (error) {
    deviceHint.textContent = `Camera access failed: ${String(error)}`;
  }
  await refreshDevicePermissions();
}

function renderModal(visible) {
  settingsModal.classList.toggle("hidden", !visible);
  settingsModal.setAttribute("aria-hidden", visible ? "false" : "true");
}

function renderAlarmsModal(visible) {
  alarmsModal.classList.toggle("hidden", !visible);
  alarmsModal.setAttribute("aria-hidden", visible ? "false" : "true");
}

async function refreshAllSettings() {
  await refreshStatus();
  if (state.online) {
    await Promise.all([
      refreshShortcuts(),
      refreshMemory(),
      refreshPreferences(),
      refreshEmailSettings(),
      refreshEmailContacts(),
      refreshTodos(),
      refreshRemindersTable(),
    ]);
  }
  await refreshDevicePermissions();
}

function wireEvents() {
  newChatBtn.addEventListener("click", () => createSession("New chat"));

  sendBtn.addEventListener("click", async () => {
    await sendFromInput();
  });

  moodCheckBtn.addEventListener("click", async () => {
    await checkMoodFromButton();
  });

  messageInput.addEventListener("keydown", async (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      await sendFromInput();
    }
  });

  messageInput.addEventListener("input", () => {
    autoResizeComposerInput();
  });

  settingsBtn.addEventListener("click", async () => {
    renderAlarmsModal(false);
    renderModal(true);
    await refreshAllSettings();
  });

  alarmsBtn.addEventListener("click", async () => {
    renderModal(false);
    renderAlarmsModal(true);
    setAlarmsMessage("");
    await refreshAlarms();
  });

  closeSettingsBtn.addEventListener("click", () => {
    renderModal(false);
  });

  closeAlarmsBtn.addEventListener("click", () => {
    renderAlarmsModal(false);
  });

  settingsModal.addEventListener("click", (event) => {
    if (event.target === settingsModal) {
      renderModal(false);
    }
  });

  alarmsModal.addEventListener("click", (event) => {
    if (event.target === alarmsModal) {
      renderAlarmsModal(false);
    }
  });

  refreshAlarmsBtn.addEventListener("click", async () => {
    await refreshAlarms();
  });

  stopAlarmBtn.addEventListener("click", async () => {
    stopAlarmBtn.disabled = true;
    try {
      const payload = await request("/alarms/stop", { method: "POST" });
      setAlarmsMessage(payload.message || "Alarm stopped.");
    } catch (error) {
      setAlarmsMessage(`Stop failed: ${String(error)}`, true);
    } finally {
      stopAlarmBtn.disabled = false;
      await refreshAlarms();
      await refreshStatus();
    }
  });

  toggleDryRunBtn.addEventListener("click", async () => {
    toggleDryRunBtn.disabled = true;
    try {
      const payload = await request("/settings/actions", {
        method: "PUT",
        body: JSON.stringify({ dry_run: !state.currentDryRun }),
      });
      setActionMode(payload.dry_run);
      setSettingsMessage(payload.message || "Action mode updated.");
      await refreshStatus();
    } catch (error) {
      setSettingsMessage(`Could not update action mode: ${String(error)}`, true);
    } finally {
      toggleDryRunBtn.disabled = false;
    }
  });

  toggleMicMonitorBtn.addEventListener("click", async () => {
    await toggleMicMonitor();
  });

  toggleCameraMonitorBtn.addEventListener("click", async () => {
    await toggleCameraMonitor();
  });

  shortcutForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = shortcutName.value.trim().toLowerCase();
    const path = shortcutPath.value.trim();
    const args = shortcutArgs.value
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    if (!name || !path) {
      setSettingsMessage("Shortcut name and path are required.", true);
      return;
    }
    try {
      await request("/settings/apps", {
        method: "PUT",
        body: JSON.stringify({ name, path, args }),
      });
      shortcutName.value = "";
      shortcutPath.value = "";
      shortcutArgs.value = "";
      setSettingsMessage(`Saved shortcut: ${name}`);
      await refreshShortcuts();
    } catch (error) {
      setSettingsMessage(`Save failed: ${String(error)}`, true);
    }
  });

  memoryImportForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = memoryParagraph.value.trim();
    if (!text) {
      setMemoryMessage("Paste your profile paragraph first.", true);
      return;
    }
    try {
      const payload = await request("/settings/memory/import", {
        method: "POST",
        body: JSON.stringify({ text }),
      });
      setMemoryMessage(payload.message || "Memory imported.");
      await refreshMemory();
      await refreshStatus();
    } catch (error) {
      setMemoryMessage(`Import failed: ${String(error)}`, true);
    }
  });

  refreshMemoryBtn.addEventListener("click", async () => {
    await refreshMemory();
  });

  replyStyleForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      const payload = await request("/preferences/reply-style", {
        method: "PUT",
        body: JSON.stringify({ style: replyStyleSelect.value }),
      });
      renderCorrections(payload.input_corrections || {});
      setPrefsMessage(`Reply style set to ${payload.reply_style}.`);
    } catch (error) {
      setPrefsMessage(`Could not save reply style: ${String(error)}`, true);
    }
  });

  correctionForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const wrong = correctionWrong.value.trim();
    const right = correctionRight.value.trim();
    if (!wrong || !right) {
      setPrefsMessage("Both correction fields are required.", true);
      return;
    }
    try {
      const payload = await request("/preferences/corrections", {
        method: "POST",
        body: JSON.stringify({ wrong, right }),
      });
      correctionWrong.value = "";
      correctionRight.value = "";
      renderCorrections(payload.input_corrections || {});
      setPrefsMessage("Correction added.");
    } catch (error) {
      setPrefsMessage(`Could not add correction: ${String(error)}`, true);
    }
  });

  emailSettingsForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await request("/email/settings", {
        method: "PUT",
        body: JSON.stringify({
          smtp_host: smtpHost.value.trim(),
          smtp_port: Number(smtpPort.value || 587),
          username: smtpUsername.value.trim(),
          password: smtpPassword.value,
          from_email: smtpFromEmail.value.trim(),
          use_tls: Boolean(smtpUseTls.checked),
        }),
      });
      setEmailMessage("Email settings saved.");
      smtpPassword.value = "";
      await refreshEmailSettings();
    } catch (error) {
      setEmailMessage(`Could not save email settings: ${String(error)}`, true);
    }
  });

  emailSendForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      const payload = await request("/email/send", {
        method: "POST",
        body: JSON.stringify({
          to_email: emailTo.value.trim(),
          subject: emailSubject.value.trim(),
          body: emailBody.value.trim(),
        }),
      });
      setEmailMessage(payload.message || "Email processed.", !payload.ok);
    } catch (error) {
      setEmailMessage(`Email send failed: ${String(error)}`, true);
    }
  });

  emailContactForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = emailContactName.value.trim().toLowerCase();
    const email = emailContactAddress.value.trim();
    if (!name || !email) {
      setEmailMessage("Contact name and email are required.", true);
      return;
    }
    try {
      await request("/email/contacts", {
        method: "PUT",
        body: JSON.stringify({ name, email }),
      });
      emailContactName.value = "";
      emailContactAddress.value = "";
      setEmailMessage(`Contact saved: ${name}`);
      await refreshEmailContacts();
    } catch (error) {
      setEmailMessage(`Could not save contact: ${String(error)}`, true);
    }
  });

  todoForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = todoInput.value.trim();
    if (!text) {
      setTodoMessage("Task text is required.", true);
      return;
    }
    try {
      await request("/todos", {
        method: "POST",
        body: JSON.stringify({ text }),
      });
      todoInput.value = "";
      setTodoMessage("Task added.");
      await refreshTodos();
    } catch (error) {
      setTodoMessage(`Could not add task: ${String(error)}`, true);
    }
  });

  todoRefreshBtn.addEventListener("click", async () => {
    await refreshTodos();
  });

  todoClearDoneBtn.addEventListener("click", async () => {
    try {
      const payload = await request("/todos/clear-completed", { method: "POST" });
      setTodoMessage(payload.message || "Completed tasks cleared.");
      await refreshTodos();
    } catch (error) {
      setTodoMessage(`Clear failed: ${String(error)}`, true);
    }
  });

  reminderForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = reminderMessageInput.value.trim();
    const when = reminderWhenInput.value.trim();
    if (!message || !when) {
      setRemindersMessage("Reminder message and time are required.", true);
      return;
    }
    try {
      const payload = await request("/reminders", {
        method: "POST",
        body: JSON.stringify({ message, when }),
      });
      setRemindersMessage(payload.message || "Reminder set.");
      reminderMessageInput.value = "";
      reminderWhenInput.value = "";
      await refreshRemindersTable();
    } catch (error) {
      setRemindersMessage(`Could not set reminder: ${String(error)}`, true);
    }
  });

  reminderRefreshBtn.addEventListener("click", async () => {
    await refreshRemindersTable();
  });

  reminderCancelNextBtn.addEventListener("click", async () => {
    try {
      const payload = await request("/reminders/cancel-next", { method: "POST" });
      setRemindersMessage(payload.message || "Next reminder cancelled.", !payload.ok);
      await refreshRemindersTable();
    } catch (error) {
      setRemindersMessage(`Cancel failed: ${String(error)}`, true);
    }
  });
}

async function boot() {
  loadSessionState();
  renderSessionList();
  renderChat();
  wireEvents();
  autoResizeComposerInput();

  state.apiBase = await detectApiBase();
  localStorage.setItem(STORAGE_API_BASE, state.apiBase);

  await refreshAllSettings();
  setInterval(refreshStatus, 5000);
}

boot();

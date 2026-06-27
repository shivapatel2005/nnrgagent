/**
 * script.js
 * ---------
 * NNRG AI Assistant chat widget logic.
 *
 * Features:
 *  - Floating widget toggle (open/minimize/close)
 *  - Dark/Light mode toggle (persisted to localStorage)
 *  - Markdown rendering via marked.js + DOMPurify sanitization
 *  - PDF upload with progress feedback
 *  - Suggestion chips
 *  - Session history (client-side, sent with every /chat request)
 *  - Copy answer button
 *  - 👍/👎 feedback buttons
 *  - Typing animation
 *  - Auto-scroll
 *  - Export conversation as CSV
 *  - Auto-resize textarea
 *  - Toast notifications
 */

/* ─── Config ─────────────────────────────────────────────────────────────────── */
const API_BASE = "";          // Same origin; change to https://your-backend.onrender.com in prod
const CHAT_ENDPOINT   = `${API_BASE}/chat`;
const UPLOAD_ENDPOINT = `${API_BASE}/upload`;

/* ─── State ──────────────────────────────────────────────────────────────────── */
let sessionHistory = [];      // [{role: "user"|"assistant", content: string}]
let isWaiting = false;
let uploadedPdfName = null;

/* ─── DOM refs ───────────────────────────────────────────────────────────────── */
const chatWidget       = document.getElementById("chat-widget");
const toggleBtn        = document.getElementById("chat-toggle-btn");
const openIcon         = document.querySelector(".open-icon");
const closeIcon        = document.querySelector(".close-icon");
const messagesEl       = document.getElementById("messages");
const questionInput    = document.getElementById("question-input");
const sendBtn          = document.getElementById("send-btn");
const pdfUpload        = document.getElementById("pdf-upload");
const uploadStatus     = document.getElementById("upload-status");
const uploadLabelText  = document.getElementById("upload-label-text");
const pdfBadge         = document.getElementById("pdf-badge");
const themeToggle      = document.getElementById("theme-toggle");
const themeIconLight   = document.getElementById("theme-icon-light");
const themeIconDark    = document.getElementById("theme-icon-dark");
const exportBtn        = document.getElementById("export-btn");
const clearBtn         = document.getElementById("clear-btn");
const minimizeBtn      = document.getElementById("minimize-btn");
const suggestionsWrap  = document.getElementById("suggestions-wrap");

/* ─── Initialize ─────────────────────────────────────────────────────────────── */
function init() {
  // Load saved theme
  const savedTheme = localStorage.getItem("nnrg-theme") || "light";
  document.documentElement.setAttribute("data-theme", savedTheme);
  updateThemeIcon(savedTheme);

  // Show welcome message
  showWelcome();

  // Event listeners
  toggleBtn.addEventListener("click", toggleWidget);
  minimizeBtn.addEventListener("click", minimizeWidget);
  sendBtn.addEventListener("click", handleSend);
  themeToggle.addEventListener("click", toggleTheme);
  exportBtn.addEventListener("click", exportCSV);
  clearBtn.addEventListener("click", clearChat);
  pdfUpload.addEventListener("change", handlePdfUpload);

  questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });

  questionInput.addEventListener("input", () => {
    autoResizeTextarea();
  });

  // Suggestion chips
  document.querySelectorAll(".suggestion-chip").forEach(chip => {
    chip.addEventListener("click", () => {
      const q = chip.dataset.q;
      if (q) {
        questionInput.value = q;
        hideSuggestions();
        handleSend();
      }
    });
  });
}

/* ─── Widget open/close/minimize ─────────────────────────────────────────────── */
function toggleWidget() {
  const isHidden = chatWidget.classList.contains("hidden");
  if (isHidden) {
    chatWidget.classList.remove("hidden", "minimized");
    openIcon.classList.add("hidden");
    closeIcon.classList.remove("hidden");
    scrollToBottom();
  } else {
    chatWidget.classList.add("hidden");
    openIcon.classList.remove("hidden");
    closeIcon.classList.add("hidden");
  }
}

function minimizeWidget() {
  chatWidget.classList.toggle("minimized");
}

/* ─── Theme ───────────────────────────────────────────────────────────────────── */
function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme");
  const next = current === "light" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("nnrg-theme", next);
  updateThemeIcon(next);
}

function updateThemeIcon(theme) {
  if (theme === "dark") {
    themeIconLight.classList.add("hidden");
    themeIconDark.classList.remove("hidden");
  } else {
    themeIconLight.classList.remove("hidden");
    themeIconDark.classList.add("hidden");
  }
}

/* ─── Welcome message ─────────────────────────────────────────────────────────── */
function showWelcome() {
  const div = document.createElement("div");
  div.className = "welcome-message";
  div.innerHTML = `
    <div class="welcome-icon">🎓</div>
    <h2>Welcome to NNRG AI Assistant!</h2>
    <p>I can answer questions about <strong>NNRG College</strong> — admissions, courses, departments, placements, hostels, and more.<br><br>
    You can also <strong>upload a PDF</strong> (brochure, syllabus, calendar) and ask questions from it.</p>
  `;
  messagesEl.appendChild(div);
}

/* ─── Send message ────────────────────────────────────────────────────────────── */
async function handleSend() {
  const question = questionInput.value.trim();
  if (!question || isWaiting) return;

  hideSuggestions();

  // Add user message to UI
  addMessage("user", question);
  sessionHistory.push({ role: "user", content: question });

  questionInput.value = "";
  autoResizeTextarea();
  setWaiting(true);

  // Show typing indicator
  const typingEl = addTypingIndicator();
  scrollToBottom();

  try {
    const res = await fetch(CHAT_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        session_history: sessionHistory.slice(-12), // last 6 turns
      }),
    });

    typingEl.remove();

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Server error (${res.status})`);
    }

    const data = await res.json();
    const answer = data.answer || "Sorry, I couldn't generate an answer.";

    addBotMessage(answer, data.source, data.website_sources || [], data.pdf_sources || []);
    sessionHistory.push({ role: "assistant", content: answer });

  } catch (err) {
    typingEl.remove();
    addMessage("error", `⚠️ ${err.message || "Something went wrong. Please try again."}`);
  } finally {
    setWaiting(false);
  }
}

/* ─── Message rendering ───────────────────────────────────────────────────────── */
function addMessage(type, content) {
  const wrap = document.createElement("div");
  wrap.className = `message ${type}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (type === "bot") {
    // Render markdown safely
    const raw = marked.parse(content || "");
    bubble.innerHTML = DOMPurify.sanitize(raw);
  } else {
    bubble.textContent = content;
  }

  const timeEl = document.createElement("div");
  timeEl.className = "msg-time";
  timeEl.textContent = formatTime(new Date());

  wrap.appendChild(bubble);
  wrap.appendChild(timeEl);

  if (type === "bot") {
    const actions = buildMessageActions(content);
    wrap.appendChild(actions);
  }

  messagesEl.appendChild(wrap);
  scrollToBottom();
  return wrap;
}

function addBotMessage(content, source, webSources, pdfSources) {
  const wrap = document.createElement("div");
  wrap.className = "message bot";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const raw = marked.parse(content || "");
  bubble.innerHTML = DOMPurify.sanitize(raw);

  // Source tags
  const tags = buildSourceTags(source, webSources, pdfSources);
  bubble.appendChild(tags);

  const timeEl = document.createElement("div");
  timeEl.className = "msg-time";
  timeEl.textContent = formatTime(new Date());

  const actions = buildMessageActions(content);

  wrap.appendChild(bubble);
  wrap.appendChild(timeEl);
  wrap.appendChild(actions);

  messagesEl.appendChild(wrap);
  scrollToBottom();
  return wrap;
}

function buildSourceTags(source, webSources, pdfSources) {
  const container = document.createElement("div");

  if (!source || source === "none") return container;

  const tagsRow = document.createElement("div");
  tagsRow.className = "source-tags";

  if (source === "website" || source === "both") {
    const tag = document.createElement("span");
    tag.className = "source-tag web";
    tag.textContent = "🌐 Website";
    tagsRow.appendChild(tag);
  }
  if (source === "pdf" || source === "both") {
    const tag = document.createElement("span");
    tag.className = "source-tag pdf";
    tag.textContent = "📄 Uploaded PDF";
    tagsRow.appendChild(tag);
  }

  container.appendChild(tagsRow);

  // Show web source URLs (collapsed)
  if (webSources && webSources.length > 0) {
    const linksDiv = document.createElement("div");
    linksDiv.className = "source-links";
    webSources.slice(0, 3).forEach(s => {
      const a = document.createElement("a");
      a.href = s.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      const display = s.url.replace("https://", "").replace("http://", "");
      a.textContent = "↗ " + (display.length > 55 ? display.slice(0, 55) + "…" : display);
      linksDiv.appendChild(a);
    });
    container.appendChild(linksDiv);
  }

  return container;
}

function buildMessageActions(content) {
  const actions = document.createElement("div");
  actions.className = "message-actions";

  // Copy button
  const copyBtn = document.createElement("button");
  copyBtn.className = "action-btn";
  copyBtn.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> Copy`;
  copyBtn.addEventListener("click", () => {
    navigator.clipboard.writeText(content).then(() => {
      copyBtn.textContent = "✓ Copied";
      setTimeout(() => {
        copyBtn.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> Copy`;
      }, 1800);
    });
  });
  actions.appendChild(copyBtn);

  // Feedback buttons
  const thumbUp = document.createElement("button");
  thumbUp.className = "action-btn feedback-btn";
  thumbUp.textContent = "👍";
  thumbUp.title = "Helpful";
  thumbUp.addEventListener("click", () => {
    thumbUp.classList.toggle("active");
    thumbDown.classList.remove("active");
  });
  actions.appendChild(thumbUp);

  const thumbDown = document.createElement("button");
  thumbDown.className = "action-btn feedback-btn";
  thumbDown.textContent = "👎";
  thumbDown.title = "Not helpful";
  thumbDown.addEventListener("click", () => {
    thumbDown.classList.toggle("active");
    thumbUp.classList.remove("active");
  });
  actions.appendChild(thumbDown);

  return actions;
}

function addTypingIndicator() {
  const wrap = document.createElement("div");
  wrap.className = "message bot";
  const indicator = document.createElement("div");
  indicator.className = "typing-indicator";
  indicator.innerHTML = `<div class="dot"></div><div class="dot"></div><div class="dot"></div>`;
  wrap.appendChild(indicator);
  messagesEl.appendChild(wrap);
  return wrap;
}

/* ─── PDF Upload ─────────────────────────────────────────────────────────────── */
async function handlePdfUpload(e) {
  const file = e.target.files[0];
  if (!file) return;

  if (!file.name.toLowerCase().endsWith(".pdf")) {
    setUploadStatus("error", "⚠️ Only PDF files are supported.");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    setUploadStatus("error", "⚠️ File too large (max 20 MB).");
    return;
  }

  setUploadStatus("loading", `⏳ Indexing "${file.name}"…`);
  uploadLabelText.textContent = "📎 Uploading…";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(UPLOAD_ENDPOINT, {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || "Upload failed.");
    }

    uploadedPdfName = data.filename;
    setUploadStatus("success", `✅ "${data.filename}" — ${data.num_chunks} chunks indexed`);
    uploadLabelText.textContent = "📎 Change PDF";
    pdfBadge.textContent = `📄 ${truncate(data.filename, 18)}`;
    pdfBadge.classList.add("active");

    // Add system message in chat
    const noticeWrap = document.createElement("div");
    noticeWrap.className = "message bot";
    const noticeBubble = document.createElement("div");
    noticeBubble.className = "bubble";
    noticeBubble.innerHTML = `✅ PDF <strong>"${escHtml(data.filename)}"</strong> has been indexed (${data.num_pages} pages, ${data.num_chunks} chunks). You can now ask questions from this document!`;
    noticeWrap.appendChild(noticeBubble);
    messagesEl.appendChild(noticeWrap);
    scrollToBottom();

    showToast("PDF indexed successfully!");

  } catch (err) {
    setUploadStatus("error", `⚠️ ${err.message}`);
    uploadLabelText.textContent = "📎 Upload PDF";
  }

  // Reset file input so same file can be re-uploaded
  pdfUpload.value = "";
}

function setUploadStatus(type, msg) {
  uploadStatus.textContent = msg;
  uploadStatus.className = `upload-status ${type}`;
}

/* ─── Utilities ───────────────────────────────────────────────────────────────── */
function setWaiting(val) {
  isWaiting = val;
  sendBtn.disabled = val;
  questionInput.disabled = val;
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  });
}

function autoResizeTextarea() {
  questionInput.style.height = "auto";
  const maxH = 100;
  questionInput.style.height = Math.min(questionInput.scrollHeight, maxH) + "px";
}

function hideSuggestions() {
  if (suggestionsWrap) {
    suggestionsWrap.style.display = "none";
  }
}

function formatTime(date) {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function escHtml(str) {
  const d = document.createElement("div");
  d.textContent = str;
  return d.innerHTML;
}

function truncate(str, max) {
  return str.length > max ? str.slice(0, max) + "…" : str;
}

function showToast(msg) {
  let toast = document.querySelector(".toast");
  if (!toast) {
    toast = document.createElement("div");
    toast.className = "toast";
    document.body.appendChild(toast);
  }
  toast.textContent = msg;
  toast.classList.add("show");
  setTimeout(() => toast.classList.remove("show"), 3000);
}

/* ─── Clear chat ─────────────────────────────────────────────────────────────── */
function clearChat() {
  messagesEl.innerHTML = "";
  sessionHistory = [];
  showWelcome();
  suggestionsWrap.style.display = "";
  showToast("Chat cleared!");
}

/* ─── Export as CSV ───────────────────────────────────────────────────────────── */
function exportCSV() {
  if (sessionHistory.length === 0) {
    showToast("No messages to export yet.");
    return;
  }

  const rows = [["Role", "Message", "Timestamp"]];
  const now = new Date();

  sessionHistory.forEach((msg, i) => {
    rows.push([
      msg.role,
      msg.content.replace(/"/g, '""'),
      now.toISOString(),
    ]);
  });

  const csv = rows.map(r => r.map(cell => `"${cell}"`).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `nnrg-chat-${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast("Chat exported as CSV!");
}

/* ─── Boot ────────────────────────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", init);

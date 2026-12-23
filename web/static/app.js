/* maxwell-llm v2.1 – Local Chat SPA (100% offline, vanilla JS) */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const el = {
    app: $("app"),
    sidebar: $("sidebar"),
    sidebarBackdrop: $("sidebar-backdrop"),
    sidebarToggle: $("sidebar-toggle"),
    newChatBtn: $("new-chat-btn"),
    chatList: $("chat-list"),
    chatTitle: $("chat-title"),
    themeToggle: $("theme-toggle"),
    themeLabel: $("theme-label"),
    themeMoon: $("theme-icon-moon"),
    themeSun: $("theme-icon-sun"),
    statusDot: $("status-dot"),
    statusModel: $("status-model"),
    statusState: $("status-state"),
    statusCtx: $("status-ctx"),
    ctxFill: $("ctx-fill"),
    statusVram: $("status-vram"),
    messagesScroll: $("messages-scroll"),
    emptyState: $("empty-state"),
    messagesList: $("messages-list"),
    scrollBottomBtn: $("scroll-bottom-btn"),
    promptInput: $("prompt-input"),
    toggleThink: $("toggle-think"),
    toggleWeb: $("toggle-web"),
    paramsBtn: $("params-btn"),
    paramsSummary: $("params-summary"),
    paramsPopover: $("params-popover"),
    paramTemp: $("param-temp"),
    paramTempVal: $("param-temp-val"),
    paramMaxTokens: $("param-max-tokens"),
    sendBtn: $("send-btn"),
    sendIcon: $("send-icon"),
    stopIcon: $("stop-icon"),
    toastContainer: $("toast-container"),
    modalOverlay: $("modal-overlay"),
    modalTitle: $("modal-title"),
    modalDesc: $("modal-desc"),
    modalInput: $("modal-input"),
    modalCancel: $("modal-cancel"),
    modalConfirm: $("modal-confirm"),
  };

  const state = {
    chats: [],
    activeChatId: null,
    generating: false,
    thinkEnabled: true,
    webSearchEnabled: true,
    temp: 0.2,
    maxTokens: 1024,
    autoScroll: true,
    statusTimer: null,
  };

  // --- Utilities ---
  function showToast(message, kind) {
    const node = document.createElement("div");
    node.className = "toast" + (kind ? " " + kind : "");
    node.textContent = message;
    el.toastContainer.appendChild(node);
    setTimeout(() => {
      node.remove();
    }, 4200);
  }

  async function copyToClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_err) {
        // Fallback below for LAN HTTP contexts.
      }
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_err) {
      ok = false;
    }
    ta.remove();
    return ok;
  }

  function extractDomain(rawUrl) {
    try {
      const u = new URL(rawUrl);
      return u.hostname.replace(/^www\./, "");
    } catch (_err) {
      return rawUrl || "link";
    }
  }

  function formatDurationSec(ms) {
    const sec = Math.max(0.1, ms / 1000);
    return sec.toFixed(1).replace(".", ",") + "s";
  }

  function formatTelemetry(stats) {
    if (!stats || typeof stats !== "object") return "";
    const parts = [];
    if (stats.decode_tps > 0) {
      parts.push(Number(stats.decode_tps).toFixed(1) + " tok/s");
    }
    if (stats.decode_tok > 0) {
      parts.push(stats.decode_tok + " tok");
    }
    if (stats.prefill_tok > 0 && stats.prefill_tps > 0) {
      const prefillSec = stats.prefill_tok / stats.prefill_tps;
      parts.push("Prefill " + prefillSec.toFixed(1) + "s");
    }
    if (stats.finish_reason === "aborted") {
      parts.push("Abgebrochen");
    }
    return parts.join(" · ");
  }

  function isMobile() {
    return window.innerWidth <= 860;
  }

  // --- Theme ---
  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    try {
      localStorage.setItem("mxw_theme", t);
    } catch (_err) {}
    if (t === "light") {
      el.themeLabel.textContent = "Dunkel-Modus";
      el.themeMoon.hidden = false;
      el.themeSun.hidden = true;
    } else {
      el.themeLabel.textContent = "Hell-Modus";
      el.themeMoon.hidden = true;
      el.themeSun.hidden = false;
    }
  }

  // --- Scroll management ---
  function isNearBottom() {
    const sc = el.messagesScroll;
    return sc.scrollHeight - sc.scrollTop - sc.clientHeight < 64;
  }

  function scrollToBottom(force) {
    if (force || state.autoScroll) {
      el.messagesScroll.scrollTop = el.messagesScroll.scrollHeight;
      el.scrollBottomBtn.hidden = true;
    }
  }

  el.messagesScroll.addEventListener("scroll", () => {
    const near = isNearBottom();
    state.autoScroll = near;
    el.scrollBottomBtn.hidden = near;
  });

  el.scrollBottomBtn.addEventListener("click", () => {
    state.autoScroll = true;
    scrollToBottom(true);
  });

  // --- Modal helper ---
  function openModal({ title, desc, inputValue, confirmText, danger }) {
    return new Promise((resolve) => {
      el.modalTitle.textContent = title;
      if (desc) {
        el.modalDesc.textContent = desc;
        el.modalDesc.hidden = false;
      } else {
        el.modalDesc.hidden = true;
      }
      const hasInput = typeof inputValue === "string";
      if (hasInput) {
        el.modalInput.value = inputValue;
        el.modalInput.hidden = false;
      } else {
        el.modalInput.hidden = true;
      }
      el.modalConfirm.textContent = confirmText || "OK";
      el.modalConfirm.className = "modal-btn " + (danger ? "danger" : "primary");
      el.modalOverlay.hidden = false;

      if (hasInput) {
        el.modalInput.focus();
        el.modalInput.select();
      } else {
        el.modalConfirm.focus();
      }

      function cleanup(result) {
        el.modalOverlay.hidden = true;
        el.modalCancel.removeEventListener("click", onCancel);
        el.modalConfirm.removeEventListener("click", onConfirm);
        el.modalOverlay.removeEventListener("click", onBackdrop);
        document.removeEventListener("keydown", onKey);
        resolve(result);
      }

      function onCancel() {
        cleanup(null);
      }
      function onConfirm() {
        cleanup(hasInput ? el.modalInput.value.trim() : true);
      }
      function onBackdrop(ev) {
        if (ev.target === el.modalOverlay) cleanup(null);
      }
      function onKey(ev) {
        if (ev.key === "Escape") cleanup(null);
        if (ev.key === "Enter" && hasInput) {
          ev.preventDefault();
          onConfirm();
        }
      }

      el.modalCancel.addEventListener("click", onCancel);
      el.modalConfirm.addEventListener("click", onConfirm);
      el.modalOverlay.addEventListener("click", onBackdrop);
      document.addEventListener("keydown", onKey);
    });
  }

  // --- API helpers ---
  async function apiJson(url, options) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
      let detail = resp.statusText;
      try {
        const body = await resp.json();
        if (body && body.detail) detail = body.detail;
      } catch (_err) {}
      const err = new Error(detail);
      err.status = resp.status;
      throw err;
    }
    return resp.json();
  }

  function updateStatusUI(s) {
    if (!s) {
      el.statusDot.className = "status-dot error";
      el.statusState.textContent = "Offline";
      return;
    }
    const busy = Boolean(s.busy || state.generating);
    el.statusDot.className = "status-dot " + (!s.ready ? "error" : busy ? "busy" : "ready");
    el.statusModel.textContent = s.arch || "LFM3";
    el.statusState.textContent = !s.ready ? "Offline" : busy ? "Generating" : "Ready";
    const ctx = Number(s.ctx || 0);
    const maxSeq = Number(s.max_seq || 16384);
    el.statusCtx.textContent = ctx + " / " + maxSeq;
    const pct = maxSeq > 0 ? Math.min(100, (ctx / maxSeq) * 100) : 0;
    el.ctxFill.style.width = pct.toFixed(1) + "%";
    el.ctxFill.className = "ctx-fill" + (pct >= 88 ? " danger" : pct >= 70 ? " warn" : "");
    if (s.arena_mib > 0) {
      el.statusVram.textContent = Math.round(s.arena_mib) + " MiB";
    }
  }

  async function refreshStatus() {
    try {
      const s = await apiJson("/api/status");
      updateStatusUI(s);
    } catch (_err) {
      updateStatusUI(null);
    }
  }

  // --- Sidebar & Chats ---
  function renderChatList() {
    el.chatList.innerHTML = "";
    if (!state.chats.length) {
      const empty = document.createElement("div");
      empty.className = "chat-list-empty";
      empty.textContent = "Noch keine Chats";
      el.chatList.appendChild(empty);
      return;
    }

    for (const chat of state.chats) {
      const item = document.createElement("div");
      item.className = "chat-item" + (chat.id === state.activeChatId ? " active" : "");
      item.setAttribute("role", "listitem");

      const titleSpan = document.createElement("span");
      titleSpan.className = "chat-item-title";
      titleSpan.textContent = chat.title || "Neuer Chat";
      titleSpan.title = chat.title || "Neuer Chat";
      item.appendChild(titleSpan);

      const actions = document.createElement("div");
      actions.className = "chat-item-actions";

      const renameBtn = document.createElement("button");
      renameBtn.type = "button";
      renameBtn.className = "chat-action-btn";
      renameBtn.title = "Umbenennen";
      renameBtn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"></path><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path></svg>';
      renameBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        handleRenameChat(chat);
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "chat-action-btn danger";
      delBtn.title = "Löschen";
      delBtn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path><path d="M10 11v6"></path><path d="M14 11v6"></path></svg>';
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        handleDeleteChat(chat);
      });

      actions.appendChild(renameBtn);
      actions.appendChild(delBtn);
      item.appendChild(actions);

      item.addEventListener("click", () => {
        if (state.generating) {
          showToast("Bitte warte oder stoppe zuerst die laufende Antwort.", "warn");
          return;
        }
        selectChat(chat.id);
        if (isMobile()) closeMobileSidebar();
      });

      el.chatList.appendChild(item);
    }
  }

  async function refreshChats() {
    try {
      const data = await apiJson("/api/chats");
      state.chats = data.chats || [];
      renderChatList();
    } catch (err) {
      showToast("Chats konnten nicht geladen werden: " + err.message, "error");
    }
  }

  async function handleRenameChat(chat) {
    const newTitle = await openModal({
      title: "Chat umbenennen",
      inputValue: chat.title || "",
      confirmText: "Speichern",
    });
    if (!newTitle || newTitle === chat.title) return;
    try {
      await apiJson("/api/chats/" + encodeURIComponent(chat.id), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: newTitle }),
      });
      await refreshChats();
      if (state.activeChatId === chat.id) {
        el.chatTitle.textContent = newTitle;
      }
    } catch (err) {
      showToast("Umbenennen fehlgeschlagen: " + err.message, "error");
    }
  }

  async function handleDeleteChat(chat) {
    const ok = await openModal({
      title: "Chat löschen?",
      desc: '„' + (chat.title || "Neuer Chat") + '“ wird dauerhaft aus SQLite entfernt.',
      confirmText: "Löschen",
      danger: true,
    });
    if (!ok) return;
    try {
      await apiJson("/api/chats/" + encodeURIComponent(chat.id), { method: "DELETE" });
      if (state.activeChatId === chat.id) {
        state.activeChatId = null;
        showEmptyState();
      }
      await refreshChats();
      await refreshStatus();
    } catch (err) {
      showToast("Löschen fehlgeschlagen: " + err.message, "error");
    }
  }

  function showEmptyState() {
    el.chatTitle.textContent = "Neuer Chat";
    el.messagesList.innerHTML = "";
    el.emptyState.hidden = false;
    el.scrollBottomBtn.hidden = true;
    renderChatList();
  }

  async function selectChat(chatId) {
    try {
      const chat = await apiJson("/api/chats/" + encodeURIComponent(chatId));
      state.activeChatId = chat.id;
      el.chatTitle.textContent = chat.title || "Neuer Chat";
      el.messagesList.innerHTML = "";

      const msgs = chat.messages || [];
      el.emptyState.hidden = msgs.length > 0;
      for (const msg of msgs) {
        if (msg.role === "user") {
          el.messagesList.appendChild(createUserMessageEl(msg.content));
        } else if (msg.role === "assistant") {
          const ctrl = createAssistantMessageController();
          if (msg.thinking) {
            ctrl.setThinking(msg.thinking, false);
          }
          if (Array.isArray(msg.tool_events) && msg.tool_events.length) {
            for (const te of msg.tool_events) {
              ctrl.addToolEvent(te.name, te.arguments || {}, false, te.ok !== false);
            }
          }
          if (Array.isArray(msg.sources) && msg.sources.length) {
            ctrl.setSources(msg.sources);
          }
          ctrl.setContent(msg.content || "");
          ctrl.setStats(msg.stats || {});
          el.messagesList.appendChild(ctrl.root);
        }
      }
      renderChatList();
      state.autoScroll = true;
      scrollToBottom(true);
    } catch (err) {
      showToast("Chat konnte nicht geladen werden: " + err.message, "error");
    }
  }

  // --- Message DOM builders (shared between live streaming & SQLite reload) ---
  function createUserMessageEl(text) {
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    return row;
  }

  function createAssistantMessageController() {
    const root = document.createElement("div");
    root.className = "msg-row assistant";

    const body = document.createElement("div");
    body.className = "assistant-body";
    root.appendChild(body);

    // 1. Thinking accordion
    const thinkBox = document.createElement("details");
    thinkBox.className = "think-box";
    thinkBox.hidden = true;

    const thinkSummary = document.createElement("summary");
    const chevron = document.createElement("span");
    chevron.className = "think-chevron";
    chevron.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>';
    const thinkPulse = document.createElement("span");
    thinkPulse.className = "think-pulse";
    thinkPulse.hidden = true;
    const thinkLabel = document.createElement("span");
    thinkLabel.textContent = "Gedankengang";
    thinkSummary.appendChild(chevron);
    thinkSummary.appendChild(thinkPulse);
    thinkSummary.appendChild(thinkLabel);
    thinkBox.appendChild(thinkSummary);

    const thinkContent = document.createElement("div");
    thinkContent.className = "think-content";
    thinkBox.appendChild(thinkContent);
    body.appendChild(thinkBox);

    // 2. Tool activity chips
    const toolActivity = document.createElement("div");
    toolActivity.className = "tool-activity";
    toolActivity.hidden = true;
    body.appendChild(toolActivity);

    // 3. Sources pills
    const sourcesRow = document.createElement("div");
    sourcesRow.className = "sources-row";
    sourcesRow.hidden = true;
    body.appendChild(sourcesRow);

    // 4. Markdown content
    const contentEl = document.createElement("div");
    contentEl.className = "assistant-content";
    body.appendChild(contentEl);

    // 5. Telemetry & copy footer
    const footer = document.createElement("div");
    footer.className = "msg-footer";
    footer.hidden = true;
    const telemetryEl = document.createElement("span");
    telemetryEl.className = "msg-telemetry";
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-msg-btn";
    copyBtn.innerHTML =
      '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg><span>Kopieren</span>';
    footer.appendChild(telemetryEl);
    footer.appendChild(copyBtn);
    body.appendChild(footer);

    let rawThink = "";
    let rawContent = "";
    let thinkStartTs = 0;
    let thinkTimer = null;
    let thinkFinished = false;
    let thinkRoundBreakPending = false;
    const seenUrls = new Set();

    copyBtn.addEventListener("click", async () => {
      const ok = await copyToClipboard(rawContent);
      if (ok) {
        const span = copyBtn.querySelector("span");
        if (span) {
          span.textContent = "Kopiert!";
          setTimeout(() => {
            span.textContent = "Kopieren";
          }, 1500);
        }
      }
    });

    function startThinkTimer() {
      if (!thinkStartTs) {
        thinkStartTs = performance.now();
      }
      thinkPulse.hidden = false;
      thinkLabel.textContent = "Denkt nach… (" + formatDurationSec(performance.now() - thinkStartTs) + ")";
      if (!thinkTimer) {
        thinkTimer = setInterval(() => {
          if (thinkFinished) return;
          thinkLabel.textContent = "Denkt nach… (" + formatDurationSec(performance.now() - thinkStartTs) + ")";
        }, 100);
      }
    }

    function finishThinking() {
      if (thinkFinished) return;
      thinkFinished = true;
      if (thinkTimer) {
        clearInterval(thinkTimer);
        thinkTimer = null;
      }
      thinkPulse.hidden = true;
      if (thinkStartTs > 0) {
        thinkLabel.textContent = "Gedankengang · " + formatDurationSec(performance.now() - thinkStartTs);
      } else {
        thinkLabel.textContent = "Gedankengang";
      }
    }

    function appendThink(chunk) {
      if (!chunk) return;
      thinkBox.hidden = false;
      if (thinkRoundBreakPending) {
        thinkRoundBreakPending = false;
        thinkFinished = false;
        if (rawThink && !rawThink.endsWith("\n\n") && !chunk.startsWith("\n")) {
          rawThink += rawThink.endsWith("\n") ? "\n" : "\n\n";
        }
      }
      if (!thinkFinished) startThinkTimer();
      rawThink += chunk;
      thinkContent.textContent = rawThink;
      scrollToBottom(false);
    }

    function setThinking(fullText, isLive) {
      rawThink = fullText || "";
      if (!rawThink) return;
      thinkBox.hidden = false;
      thinkContent.textContent = rawThink;
      if (!isLive) {
        thinkFinished = true;
        thinkPulse.hidden = true;
        thinkLabel.textContent = "Gedankengang";
      }
    }

    function addToolEvent(name, args, running, ok = true) {
      finishThinking();
      thinkRoundBreakPending = true;
      toolActivity.hidden = false;
      const failed = !running && ok === false;
      const chip = document.createElement("div");
      chip.className = "tool-chip" + (running ? " running" : "") + (failed ? " error" : "");

      if (running) {
        const sp = document.createElement("span");
        sp.className = "spinner";
        chip.appendChild(sp);
      } else {
        const icon = document.createElement("span");
        icon.textContent = failed ? "✗" : "✓";
        icon.style.color = failed ? "var(--danger)" : "var(--ok)";
        chip.appendChild(icon);
      }

      const txt = document.createElement("span");
      const em = document.createElement("em");
      if (name === "web_search") {
        txt.textContent = running ? "Sucht im Web:" : (failed ? "Suche fehlgeschlagen:" : "Gesucht:");
        em.textContent = (args && args.query) || "";
      } else if (name === "fetch_page") {
        txt.textContent = running ? "Liest Seite:" : (failed ? "Nicht gelesen:" : "Gelesen:");
        em.textContent = extractDomain((args && args.url) || "");
      } else {
        txt.textContent = name + ":";
        em.textContent = JSON.stringify(args || {});
      }
      chip.appendChild(txt);
      chip.appendChild(em);
      toolActivity.appendChild(chip);
      scrollToBottom(false);
      return chip;
    }

    function markLastToolDone(chip, ok = true) {
      if (!chip) return;
      const failed = ok === false;
      chip.classList.remove("running");
      if (failed) {
        chip.classList.add("error");
      }
      const sp = chip.querySelector(".spinner");
      if (sp) {
        const icon = document.createElement("span");
        icon.textContent = failed ? "✗" : "✓";
        icon.style.color = failed ? "var(--danger)" : "var(--ok)";
        sp.replaceWith(icon);
      }
      const firstSpan = chip.querySelector("span:nth-child(2)");
      if (firstSpan) {
        if (firstSpan.textContent === "Sucht im Web:") {
          firstSpan.textContent = failed ? "Suche fehlgeschlagen:" : "Gesucht:";
        }
        if (firstSpan.textContent === "Liest Seite:") {
          firstSpan.textContent = failed ? "Nicht gelesen:" : "Gelesen:";
        }
      }
    }

    function setSources(sources) {
      if (!Array.isArray(sources) || !sources.length) return;
      for (const src of sources) {
        const url = src && src.url ? String(src.url).trim() : "";
        if (!url || !window.MxwMarkdown.isSafeHttpUrl(url) || seenUrls.has(url)) continue;
        seenUrls.add(url);
        sourcesRow.hidden = false;

        const a = document.createElement("a");
        a.className = "source-card";
        a.href = url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.title = (src.title || url) + "\n" + url;

        const dom = document.createElement("span");
        dom.className = "source-domain";
        dom.textContent = extractDomain(url);

        const title = document.createElement("span");
        title.className = "source-title";
        title.textContent = src.title || url;

        a.appendChild(dom);
        a.appendChild(title);
        sourcesRow.appendChild(a);
      }
      scrollToBottom(false);
    }

    function renderMarkdownContent() {
      contentEl.innerHTML = window.MxwMarkdown.render(rawContent);
      scrollToBottom(false);
    }

    function appendContent(chunk) {
      if (!chunk) return;
      finishThinking();
      rawContent += chunk;
      renderMarkdownContent();
    }

    function setContent(fullText) {
      rawContent = fullText || "";
      renderMarkdownContent();
    }

    function setStats(stats) {
      finishThinking();
      const line = formatTelemetry(stats);
      telemetryEl.textContent = line;
      footer.hidden = !rawContent && !line;
    }

    return {
      root,
      appendThink,
      setThinking,
      finishThinking,
      addToolEvent,
      markLastToolDone,
      setSources,
      appendContent,
      setContent,
      setStats,
      getRawContent: () => rawContent,
    };
  }

  // Delegated Copy-Button handler for Markdown code blocks
  el.messagesList.addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".md-copy-code-btn");
    if (!btn) return;
    const block = btn.closest(".md-code-block");
    const codeEl = block && block.querySelector("pre code");
    if (!codeEl) return;
    const ok = await copyToClipboard(codeEl.textContent || "");
    if (ok) {
      btn.textContent = "Kopiert!";
      setTimeout(() => {
        btn.textContent = "Kopieren";
      }, 1500);
    }
  });

  // --- Send / Stream / Abort ---
  function setGeneratingUI(active) {
    state.generating = active;
    el.sendBtn.classList.toggle("stop-mode", active);
    el.sendBtn.title = active ? "Generation stoppen" : "Senden";
    el.sendBtn.setAttribute("aria-label", active ? "Generation stoppen" : "Senden");
    el.sendIcon.hidden = active;
    el.stopIcon.hidden = !active;
    if (active) {
      el.statusDot.className = "status-dot busy";
      el.statusState.textContent = "Generating";
    }
  }

  async function sendMessage(overrideText) {
    if (state.generating) {
      await abortGeneration();
      return;
    }

    const text = (overrideText != null ? overrideText : el.promptInput.value).trim();
    if (!text) return;

    // Auto-create chat if none selected
    if (!state.activeChatId) {
      try {
        const created = await apiJson("/api/chats", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: "New Chat" }),
        });
        state.activeChatId = created.id;
        await refreshChats();
      } catch (err) {
        showToast("Chat konnte nicht erstellt werden: " + err.message, "error");
        return;
      }
    }

    el.promptInput.value = "";
    resizeTextarea();
    el.emptyState.hidden = true;

    const userEl = createUserMessageEl(text);
    const asst = createAssistantMessageController();
    el.messagesList.appendChild(userEl);
    el.messagesList.appendChild(asst.root);
    state.autoScroll = true;
    scrollToBottom(true);

    setGeneratingUI(true);

    try {
      const resp = await fetch(
        "/api/chats/" + encodeURIComponent(state.activeChatId) + "/messages",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: text,
            think: state.thinkEnabled,
            web_search: state.webSearchEnabled,
            temp: state.temp,
            max_tokens: state.maxTokens,
          }),
        }
      );

      if (resp.status === 409) {
        userEl.remove();
        asst.root.remove();
        el.promptInput.value = text;
        resizeTextarea();
        showToast(
          "Die GPU (K620) generiert bereits eine Antwort in einem anderen Tab. Bitte kurz warten.",
          "warn"
        );
        return;
      }

      if (!resp.ok || !resp.body) {
        let msg = resp.statusText;
        try {
          const j = await resp.json();
          if (j && j.detail) msg = j.detail;
        } catch (_err) {}
        throw new Error(msg || "HTTP " + resp.status);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let currentToolChip = null;

      function handleSseBlock(block) {
        if (!block.trim()) return;
        let evName = "message";
        const dataLines = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) {
            evName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (!dataLines.length) return;
        let data;
        try {
          data = JSON.parse(dataLines.join("\n"));
        } catch (_err) {
          return;
        }

        if (evName === "status") {
          if (typeof data.ctx === "number" && typeof data.max_seq === "number") {
            el.statusCtx.textContent = data.ctx + " / " + data.max_seq;
            const pct = data.max_seq > 0 ? Math.min(100, (data.ctx / data.max_seq) * 100) : 0;
            el.ctxFill.style.width = pct.toFixed(1) + "%";
          }
        } else if (evName === "think") {
          asst.appendThink(data.text || "");
        } else if (evName === "tool_call") {
          currentToolChip = asst.addToolEvent(data.name, data.arguments || {}, true);
        } else if (evName === "tool_result") {
          asst.markLastToolDone(currentToolChip, data.ok !== false);
          currentToolChip = null;
          if (Array.isArray(data.sources)) {
            asst.setSources(data.sources);
          }
        } else if (evName === "content") {
          asst.appendContent(data.text || "");
        } else if (evName === "done") {
          if (currentToolChip) asst.markLastToolDone(currentToolChip);
          if (Array.isArray(data.sources)) asst.setSources(data.sources);
          if (!asst.getRawContent() && data.finish_reason === "aborted") {
            asst.setContent("*[Abgebrochen]*");
          }
          asst.setStats(data.stats || { finish_reason: data.finish_reason });
          if (data.title) {
            el.chatTitle.textContent = data.title;
          }
        } else if (evName === "error") {
          asst.finishThinking();
          showToast("Engine-Fehler: " + (data.message || "Unbekannter Fehler"), "error");
        }
      }

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let sepIdx;
        while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, sepIdx);
          buffer = buffer.slice(sepIdx + 2);
          handleSseBlock(block);
        }
      }
      if (buffer.trim()) {
        handleSseBlock(buffer);
      }
    } catch (err) {
      asst.finishThinking();
      showToast("Fehler beim Senden: " + err.message, "error");
    } finally {
      setGeneratingUI(false);
      await Promise.all([refreshChats(), refreshStatus()]);
      el.promptInput.focus();
    }
  }

  async function abortGeneration() {
    try {
      await apiJson("/api/abort", { method: "POST" });
      showToast("Stopp-Signal gesendet…", "warn");
    } catch (err) {
      showToast("Abbruch fehlgeschlagen: " + err.message, "error");
    }
  }

  // --- Composer & Controls ---
  function resizeTextarea() {
    el.promptInput.style.height = "auto";
    el.promptInput.style.height = Math.min(180, el.promptInput.scrollHeight) + "px";
  }

  function updateParamsSummary() {
    el.paramTempVal.textContent = state.temp.toFixed(2).replace(/0$/, "");
    el.paramsSummary.textContent = "T " + el.paramTempVal.textContent + " · " + state.maxTokens;
  }

  function closeMobileSidebar() {
    el.app.classList.remove("mobile-sidebar-open");
    el.sidebarBackdrop.hidden = true;
  }

  el.sidebarToggle.addEventListener("click", () => {
    if (isMobile()) {
      const opening = !el.app.classList.contains("mobile-sidebar-open");
      el.app.classList.toggle("mobile-sidebar-open", opening);
      el.sidebarBackdrop.hidden = !opening;
    } else {
      el.app.classList.toggle("sidebar-collapsed");
    }
  });

  el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

  el.newChatBtn.addEventListener("click", () => {
    if (state.generating) {
      showToast("Bitte warte oder stoppe zuerst die laufende Antwort.", "warn");
      return;
    }
    state.activeChatId = null;
    showEmptyState();
    if (isMobile()) closeMobileSidebar();
    el.promptInput.focus();
  });

  el.themeToggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  el.toggleThink.addEventListener("click", () => {
    state.thinkEnabled = !state.thinkEnabled;
    el.toggleThink.classList.toggle("active", state.thinkEnabled);
    el.toggleThink.setAttribute("aria-pressed", String(state.thinkEnabled));
  });

  el.toggleWeb.addEventListener("click", () => {
    state.webSearchEnabled = !state.webSearchEnabled;
    el.toggleWeb.classList.toggle("active", state.webSearchEnabled);
    el.toggleWeb.setAttribute("aria-pressed", String(state.webSearchEnabled));
  });

  el.paramsBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const willOpen = el.paramsPopover.hidden;
    el.paramsPopover.hidden = !willOpen;
    el.paramsBtn.setAttribute("aria-expanded", String(willOpen));
  });

  document.addEventListener("click", (ev) => {
    if (!el.paramsPopover.hidden && !ev.target.closest(".params-anchor")) {
      el.paramsPopover.hidden = true;
      el.paramsBtn.setAttribute("aria-expanded", "false");
    }
  });

  el.paramTemp.addEventListener("input", () => {
    state.temp = Math.max(0, Math.min(2, parseFloat(el.paramTemp.value) || 0));
    updateParamsSummary();
  });

  el.paramMaxTokens.addEventListener("change", () => {
    const v = parseInt(el.paramMaxTokens.value, 10);
    state.maxTokens = Number.isFinite(v) ? Math.max(64, Math.min(4096, v)) : 1024;
    el.paramMaxTokens.value = String(state.maxTokens);
    updateParamsSummary();
  });

  el.promptInput.addEventListener("input", resizeTextarea);
  el.promptInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      if (!state.generating) sendMessage();
    }
  });

  el.sendBtn.addEventListener("click", () => sendMessage());

  // Example prompt cards
  document.querySelectorAll(".prompt-card").forEach((card) => {
    card.addEventListener("click", () => {
      const prompt = card.getAttribute("data-prompt") || "";
      const wantWeb = card.getAttribute("data-web") === "true";
      state.webSearchEnabled = wantWeb;
      el.toggleWeb.classList.toggle("active", wantWeb);
      el.toggleWeb.setAttribute("aria-pressed", String(wantWeb));
      sendMessage(prompt);
    });
  });

  // --- Init ---
  async function init() {
    let savedTheme = "dark";
    try {
      savedTheme = localStorage.getItem("mxw_theme") || "dark";
    } catch (_err) {}
    applyTheme(savedTheme);
    updateParamsSummary();
    await Promise.all([refreshStatus(), refreshChats()]);
    state.statusTimer = setInterval(() => {
      if (!state.generating) refreshStatus();
    }, 10000);
    el.promptInput.focus();
  }

  init();
})();

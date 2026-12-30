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
    newFolderBtn: $("new-folder-btn"),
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
    thinkEffort: $("think-effort"),
    toggleWeb: $("toggle-web"),
    paramsBtn: $("params-btn"),
    paramsSummary: $("params-summary"),
    paramsPopover: $("params-popover"),
    paramTemp: $("param-temp"),
    paramTempVal: $("param-temp-val"),
    paramMaxTokens: $("param-max-tokens"),
    paramTopK: $("param-top-k"),
    paramRepPenalty: $("param-rep-penalty"),
    paramRepPenaltyVal: $("param-rep-penalty-val"),
    paramPresPenalty: $("param-pres-penalty"),
    paramPresPenaltyVal: $("param-pres-penalty-val"),
    sendBtn: $("send-btn"),
    sendIcon: $("send-icon"),
    stopIcon: $("stop-icon"),
    toastContainer: $("toast-container"),
    modalOverlay: $("modal-overlay"),
    modalTitle: $("modal-title"),
    modalDesc: $("modal-desc"),
    modalInput: $("modal-input"),
    modalSelect: $("modal-select"),
    modalCancel: $("modal-cancel"),
    modalConfirm: $("modal-confirm"),
  };

  const VALID_THINK_EFFORTS = new Set(["fast", "standard", "long", "very_long"]);
  const MAX_FOLDER_NAME_LEN = 60;

  const state = {
    folders: [],
    collapsedFolders: {},
    chats: [],
    activeChatId: null,
    pendingFolderId: null,
    dragChatId: null,
    generating: false,
    thinkEnabled: true,
    thinkEffort: "standard",
    webSearchEnabled: true,
    temp: 0.2,
    maxTokens: 1024,
    topK: 40,
    repetitionPenalty: 1.0,
    presencePenalty: 0.0,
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
    if (stats.cached_tok > 0) {
      parts.push("Cache " + stats.cached_tok + " tok");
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
  function openModal({ title, desc, inputValue, inputMaxLength, selectOptions, selectValue, confirmText, danger }) {
    return new Promise((resolve) => {
      el.modalTitle.textContent = title;
      if (desc) {
        el.modalDesc.textContent = desc;
        el.modalDesc.hidden = false;
      } else {
        el.modalDesc.hidden = true;
      }
      const hasInput = typeof inputValue === "string";
      const hasSelect = Array.isArray(selectOptions);
      if (hasInput) {
        el.modalInput.maxLength = inputMaxLength || 200;
        el.modalInput.value = inputValue;
        el.modalInput.hidden = false;
      } else {
        el.modalInput.hidden = true;
      }
      if (hasSelect) {
        el.modalSelect.innerHTML = "";
        for (const opt of selectOptions) {
          const o = document.createElement("option");
          o.value = opt.value;
          o.textContent = opt.label;
          if (opt.value === (selectValue ?? "")) {
            o.selected = true;
          }
          el.modalSelect.appendChild(o);
        }
        el.modalSelect.hidden = false;
      } else {
        el.modalSelect.hidden = true;
      }
      el.modalConfirm.textContent = confirmText || "OK";
      el.modalConfirm.className = "modal-btn " + (danger ? "danger" : "primary");
      el.modalOverlay.hidden = false;

      if (hasInput) {
        el.modalInput.focus();
        el.modalInput.select();
      } else if (hasSelect) {
        el.modalSelect.focus();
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
        if (hasInput) {
          cleanup(el.modalInput.value.trim());
        } else if (hasSelect) {
          cleanup(el.modalSelect.value);
        } else {
          cleanup(true);
        }
      }
      function onBackdrop(ev) {
        if (ev.target === el.modalOverlay) cleanup(null);
      }
      function onKey(ev) {
        if (ev.key === "Escape") cleanup(null);
        if (ev.key === "Enter" && (hasInput || hasSelect)) {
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
    el.statusModel.textContent = s.arch || "Qwen3.5-4B";
    el.statusState.textContent = !s.ready ? "Offline" : busy ? "Generating" : "Ready";
    const ctx = Number(s.ctx || 0);
    const maxSeq = Number(s.max_seq || 12288);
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

  // --- Sidebar, Folders & Chats ---
  function loadCollapsedFolders() {
    try {
      const raw = localStorage.getItem("mxw_collapsed_folders");
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_err) {
      return {};
    }
  }

  function saveCollapsedFolders() {
    try {
      localStorage.setItem("mxw_collapsed_folders", JSON.stringify(state.collapsedFolders));
    } catch (_err) {}
  }

  function getFolderById(folderId) {
    if (!folderId) return null;
    return state.folders.find((f) => f.id === folderId) || null;
  }

  async function moveChatToFolder(chatId, targetFolderId) {
    if (state.generating) {
      showToast("Bitte warte oder stoppe zuerst die laufende Antwort.", "warn");
      return;
    }
    const chat = state.chats.find((c) => c.id === chatId);
    const normalizedTarget = targetFolderId || null;
    if (chat && (chat.folder_id || null) === normalizedTarget) return;
    try {
      await apiJson("/api/chats/" + encodeURIComponent(chatId), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder_id: normalizedTarget }),
      });
      if (normalizedTarget && state.collapsedFolders[normalizedTarget]) {
        delete state.collapsedFolders[normalizedTarget];
        saveCollapsedFolders();
      }
      await refreshChats();
    } catch (err) {
      showToast("Verschieben fehlgeschlagen: " + err.message, "error");
    }
  }

  async function handleMoveChat(chat) {
    const options = [{ value: "", label: "Kein Ordner (Hauptliste)" }];
    for (const folder of state.folders) {
      options.push({ value: folder.id, label: folder.name });
    }
    const chosen = await openModal({
      title: "In Ordner verschieben",
      desc: 'Zielordner für „' + (chat.title || "Neuer Chat") + '“ wählen:',
      selectOptions: options,
      selectValue: chat.folder_id || "",
      confirmText: "Verschieben",
    });
    if (chosen === null) return;
    await moveChatToFolder(chat.id, chosen || null);
  }

  async function handleCreateFolder() {
    const name = await openModal({
      title: "Neuer Ordner",
      desc: "Ordnername (max. 60 Zeichen):",
      inputValue: "",
      inputMaxLength: MAX_FOLDER_NAME_LEN,
      confirmText: "Erstellen",
    });
    if (name === null) return;
    const clean = name.replace(/\s+/g, " ").trim();
    if (!clean) {
      showToast("Bitte gib einen Ordnernamen ein.", "warn");
      return;
    }
    if (clean.length > MAX_FOLDER_NAME_LEN) {
      showToast("Ordnername darf maximal 60 Zeichen lang sein.", "warn");
      return;
    }
    try {
      await apiJson("/api/folders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: clean }),
      });
      await refreshChats();
    } catch (err) {
      showToast("Ordner konnte nicht erstellt werden: " + err.message, "error");
    }
  }

  async function handleRenameFolder(folder) {
    const newName = await openModal({
      title: "Ordner umbenennen",
      inputValue: folder.name || "",
      inputMaxLength: MAX_FOLDER_NAME_LEN,
      confirmText: "Speichern",
    });
    if (newName === null) return;
    const clean = newName.replace(/\s+/g, " ").trim();
    if (!clean || clean === folder.name) return;
    if (clean.length > MAX_FOLDER_NAME_LEN) {
      showToast("Ordnername darf maximal 60 Zeichen lang sein.", "warn");
      return;
    }
    try {
      await apiJson("/api/folders/" + encodeURIComponent(folder.id), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: clean }),
      });
      await refreshChats();
      if (!state.activeChatId && state.pendingFolderId === folder.id) {
        el.chatTitle.textContent = "Neuer Chat · " + clean;
      }
    } catch (err) {
      showToast("Ordner umbenennen fehlgeschlagen: " + err.message, "error");
    }
  }

  async function handleDeleteFolder(folder) {
    const ok = await openModal({
      title: "Ordner löschen?",
      desc:
        'Ordner „' +
        folder.name +
        '“ entfernen? Enthaltene Chats werden nicht gelöscht, sondern in die Hauptliste verschoben.',
      confirmText: "Ordner löschen",
      danger: true,
    });
    if (!ok) return;
    try {
      await apiJson("/api/folders/" + encodeURIComponent(folder.id), { method: "DELETE" });
      delete state.collapsedFolders[folder.id];
      saveCollapsedFolders();
      if (state.pendingFolderId === folder.id) {
        state.pendingFolderId = null;
        if (!state.activeChatId) el.chatTitle.textContent = "Neuer Chat";
      }
      await refreshChats();
    } catch (err) {
      showToast("Ordner löschen fehlgeschlagen: " + err.message, "error");
    }
  }

  function createChatItemEl(chat) {
    const item = document.createElement("div");
    item.className = "chat-item" + (chat.id === state.activeChatId ? " active" : "");
    item.setAttribute("role", "listitem");
    item.draggable = true;

    item.addEventListener("dragstart", (ev) => {
      if (state.generating) {
        ev.preventDefault();
        return;
      }
      state.dragChatId = chat.id;
      item.classList.add("dragging");
      if (ev.dataTransfer) {
        ev.dataTransfer.effectAllowed = "move";
        ev.dataTransfer.setData("text/plain", chat.id);
      }
    });

    item.addEventListener("dragend", () => {
      state.dragChatId = null;
      item.classList.remove("dragging");
      document.querySelectorAll(".drag-over").forEach((n) => n.classList.remove("drag-over"));
    });

    const titleSpan = document.createElement("span");
    titleSpan.className = "chat-item-title";
    titleSpan.textContent = chat.title || "Neuer Chat";
    titleSpan.title = chat.title || "Neuer Chat";
    item.appendChild(titleSpan);

    const actions = document.createElement("div");
    actions.className = "chat-item-actions";

    if (state.folders.length > 0 || chat.folder_id) {
      const moveBtn = document.createElement("button");
      moveBtn.type = "button";
      moveBtn.className = "chat-action-btn";
      moveBtn.title = "In Ordner verschieben";
      moveBtn.setAttribute("aria-label", "In Ordner verschieben");
      moveBtn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path><polyline points="12 11 15 14 12 17"></polyline><line x1="9" y1="14" x2="15" y2="14"></line></svg>';
      moveBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        handleMoveChat(chat);
      });
      actions.appendChild(moveBtn);
    }

    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "chat-action-btn";
    renameBtn.title = "Umbenennen";
    renameBtn.setAttribute("aria-label", "Umbenennen");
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
    delBtn.setAttribute("aria-label", "Löschen");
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

    return item;
  }

  function attachDropHandlers(targetEl, targetFolderId) {
    targetEl.addEventListener("dragover", (ev) => {
      if (!state.dragChatId) return;
      ev.preventDefault();
      if (ev.dataTransfer) ev.dataTransfer.dropEffect = "move";
      targetEl.classList.add("drag-over");
    });
    targetEl.addEventListener("dragleave", (ev) => {
      if (!targetEl.contains(ev.relatedTarget)) {
        targetEl.classList.remove("drag-over");
      }
    });
    targetEl.addEventListener("drop", (ev) => {
      ev.preventDefault();
      targetEl.classList.remove("drag-over");
      const chatId = state.dragChatId || (ev.dataTransfer && ev.dataTransfer.getData("text/plain"));
      state.dragChatId = null;
      if (chatId) {
        moveChatToFolder(chatId, targetFolderId);
      }
    });
  }

  function renderChatList() {
    el.chatList.innerHTML = "";
    if (!state.chats.length && !state.folders.length) {
      const empty = document.createElement("div");
      empty.className = "chat-list-empty";
      empty.textContent = "Noch keine Chats";
      el.chatList.appendChild(empty);
      return;
    }

    const folderIds = new Set(state.folders.map((f) => f.id));
    const chatsByFolder = new Map();
    const rootChats = [];
    for (const chat of state.chats) {
      if (chat.folder_id && folderIds.has(chat.folder_id)) {
        if (!chatsByFolder.has(chat.folder_id)) chatsByFolder.set(chat.folder_id, []);
        chatsByFolder.get(chat.folder_id).push(chat);
      } else {
        rootChats.push(chat);
      }
    }

    for (const folder of state.folders) {
      const folderChats = chatsByFolder.get(folder.id) || [];
      const isCollapsed = Boolean(state.collapsedFolders[folder.id]);

      const group = document.createElement("div");
      group.className = "folder-group" + (isCollapsed ? "" : " open");
      attachDropHandlers(group, folder.id);

      const header = document.createElement("div");
      header.className = "folder-header";
      header.setAttribute("role", "button");
      header.setAttribute("aria-expanded", String(!isCollapsed));
      header.tabIndex = 0;

      const chev = document.createElement("span");
      chev.className = "folder-chevron";
      chev.innerHTML =
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>';

      const icon = document.createElement("span");
      icon.className = "folder-icon";
      icon.innerHTML =
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path></svg>';

      const nameSpan = document.createElement("span");
      nameSpan.className = "folder-name";
      nameSpan.textContent = folder.name;
      nameSpan.title = folder.name;

      const countSpan = document.createElement("span");
      countSpan.className = "folder-count";
      countSpan.textContent = String(folderChats.length);

      const fActions = document.createElement("div");
      fActions.className = "folder-actions";

      const addChatBtn = document.createElement("button");
      addChatBtn.type = "button";
      addChatBtn.className = "chat-action-btn";
      addChatBtn.title = "Neuer Chat in diesem Ordner";
      addChatBtn.setAttribute("aria-label", "Neuer Chat in diesem Ordner");
      addChatBtn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>';
      addChatBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (state.generating) {
          showToast("Bitte warte oder stoppe zuerst die laufende Antwort.", "warn");
          return;
        }
        state.activeChatId = null;
        state.pendingFolderId = folder.id;
        delete state.collapsedFolders[folder.id];
        saveCollapsedFolders();
        showEmptyState();
        if (isMobile()) closeMobileSidebar();
        el.promptInput.focus();
      });

      const fRenameBtn = document.createElement("button");
      fRenameBtn.type = "button";
      fRenameBtn.className = "chat-action-btn";
      fRenameBtn.title = "Ordner umbenennen";
      fRenameBtn.setAttribute("aria-label", "Ordner umbenennen");
      fRenameBtn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"></path><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"></path></svg>';
      fRenameBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        handleRenameFolder(folder);
      });

      const fDelBtn = document.createElement("button");
      fDelBtn.type = "button";
      fDelBtn.className = "chat-action-btn danger";
      fDelBtn.title = "Ordner löschen";
      fDelBtn.setAttribute("aria-label", "Ordner löschen");
      fDelBtn.innerHTML =
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path><path d="M10 11v6"></path><path d="M14 11v6"></path></svg>';
      fDelBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        handleDeleteFolder(folder);
      });

      fActions.appendChild(addChatBtn);
      fActions.appendChild(fRenameBtn);
      fActions.appendChild(fDelBtn);

      header.appendChild(chev);
      header.appendChild(icon);
      header.appendChild(nameSpan);
      header.appendChild(countSpan);
      header.appendChild(fActions);

      const toggleFolder = () => {
        if (state.collapsedFolders[folder.id]) {
          delete state.collapsedFolders[folder.id];
        } else {
          state.collapsedFolders[folder.id] = true;
        }
        saveCollapsedFolders();
        renderChatList();
      };

      header.addEventListener("click", toggleFolder);
      header.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          toggleFolder();
        }
      });

      const chatsWrap = document.createElement("div");
      chatsWrap.className = "folder-chats";
      chatsWrap.hidden = isCollapsed;

      if (!folderChats.length) {
        const fEmpty = document.createElement("div");
        fEmpty.className = "folder-empty";
        fEmpty.textContent = "Leer";
        chatsWrap.appendChild(fEmpty);
      } else {
        for (const chat of folderChats) {
          chatsWrap.appendChild(createChatItemEl(chat));
        }
      }

      group.appendChild(header);
      group.appendChild(chatsWrap);
      el.chatList.appendChild(group);
    }

    const rootZone = document.createElement("div");
    rootZone.className = "root-drop-zone";
    attachDropHandlers(rootZone, null);

    if (state.folders.length > 0) {
      const rootLabel = document.createElement("div");
      rootLabel.className = "root-section-label";
      rootLabel.textContent = "Hauptliste";
      rootZone.appendChild(rootLabel);
    }

    if (!rootChats.length && state.folders.length > 0) {
      const rootEmpty = document.createElement("div");
      rootEmpty.className = "folder-empty";
      rootEmpty.textContent = "Keine Chats in der Hauptliste";
      rootZone.appendChild(rootEmpty);
    } else {
      for (const chat of rootChats) {
        rootZone.appendChild(createChatItemEl(chat));
      }
    }

    el.chatList.appendChild(rootZone);
  }

  async function refreshChats() {
    try {
      const [chatsData, foldersData] = await Promise.all([
        apiJson("/api/chats"),
        apiJson("/api/folders"),
      ]);
      state.chats = chatsData.chats || [];
      state.folders = foldersData.folders || [];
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
    const pendingFolder = getFolderById(state.pendingFolderId);
    el.chatTitle.textContent = pendingFolder ? "Neuer Chat · " + pendingFolder.name : "Neuer Chat";
    el.messagesList.innerHTML = "";
    el.emptyState.hidden = false;
    el.scrollBottomBtn.hidden = true;
    renderChatList();
  }

  async function selectChat(chatId) {
    try {
      const chat = await apiJson("/api/chats/" + encodeURIComponent(chatId));
      state.activeChatId = chat.id;
      state.pendingFolderId = null;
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

    let thinkRaf = null;
    let thinkDirty = false;

    function flushThinkRender() {
      if (thinkRaf !== null) {
        cancelAnimationFrame(thinkRaf);
        thinkRaf = null;
      }
      if (thinkDirty) {
        thinkDirty = false;
        thinkContent.textContent = rawThink;
        scrollToBottom(false);
      }
    }

    function finishThinking() {
      flushThinkRender();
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
      thinkDirty = true;
      if (thinkRaf === null) {
        thinkRaf = requestAnimationFrame(() => {
          thinkRaf = null;
          flushThinkRender();
        });
      }
    }

    function setThinking(fullText, isLive) {
      if (thinkRaf !== null) {
        cancelAnimationFrame(thinkRaf);
        thinkRaf = null;
      }
      thinkDirty = false;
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

    const RENDER_INTERVAL_MS = 160;
    let renderTimer = null;
    let renderRaf = null;
    let lastRenderTs = 0;
    let renderDirty = false;

    function renderMarkdownContent() {
      contentEl.innerHTML = window.MxwMarkdown.render(rawContent);
      scrollToBottom(false);
    }

    function flushMarkdownRender() {
      if (renderTimer !== null) {
        clearTimeout(renderTimer);
        renderTimer = null;
      }
      if (renderRaf !== null) {
        cancelAnimationFrame(renderRaf);
        renderRaf = null;
      }
      renderDirty = false;
      lastRenderTs = performance.now();
      renderMarkdownContent();
    }

    function scheduleMarkdownRender() {
      renderDirty = true;
      if (renderTimer !== null || renderRaf !== null) {
        return;
      }
      const elapsed = performance.now() - lastRenderTs;
      if (elapsed >= RENDER_INTERVAL_MS) {
        renderRaf = requestAnimationFrame(() => {
          renderRaf = null;
          if (renderDirty) flushMarkdownRender();
        });
      } else {
        renderTimer = setTimeout(() => {
          renderTimer = null;
          renderRaf = requestAnimationFrame(() => {
            renderRaf = null;
            if (renderDirty) flushMarkdownRender();
          });
        }, Math.max(0, RENDER_INTERVAL_MS - elapsed));
      }
    }

    function appendContent(chunk) {
      if (!chunk) return;
      finishThinking();
      rawContent += chunk;
      scheduleMarkdownRender();
    }

    function setContent(fullText) {
      rawContent = fullText || "";
      flushMarkdownRender();
    }

    function flushContent() {
      if (renderDirty) {
        flushMarkdownRender();
      }
    }

    function setStats(stats) {
      finishThinking();
      flushContent();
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
      flushContent,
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
        const createBody = { title: "New Chat" };
        if (state.pendingFolderId) {
          createBody.folder_id = state.pendingFolderId;
        }
        const created = await apiJson("/api/chats", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(createBody),
        });
        state.activeChatId = created.id;
        state.pendingFolderId = null;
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
            think_effort: state.thinkEffort,
            web_search: state.webSearchEnabled,
            temp: state.temp,
            max_tokens: state.maxTokens,
            top_k: state.topK,
            repetition_penalty: state.repetitionPenalty,
            presence_penalty: state.presencePenalty,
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
          asst.flushContent();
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
          asst.flushContent();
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
      asst.flushContent();
    } catch (err) {
      asst.flushContent();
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
    el.paramTemp.value = String(state.temp);
    el.paramTempVal.textContent = state.temp.toFixed(2).replace(/0$/, "");
    el.paramMaxTokens.value = String(state.maxTokens);
    el.paramTopK.value = String(state.topK);
    el.paramRepPenalty.value = String(state.repetitionPenalty);
    el.paramRepPenaltyVal.textContent = state.repetitionPenalty.toFixed(2);
    el.paramPresPenalty.value = String(state.presencePenalty);
    el.paramPresPenaltyVal.textContent = state.presencePenalty.toFixed(2);
    el.paramsSummary.textContent = "T " + el.paramTempVal.textContent + " · " + state.maxTokens;
  }

  function saveSamplingParams() {
    try {
      localStorage.setItem("mxw_temp", String(state.temp));
      localStorage.setItem("mxw_max_tokens", String(state.maxTokens));
      localStorage.setItem("mxw_top_k", String(state.topK));
      localStorage.setItem("mxw_repetition_penalty", String(state.repetitionPenalty));
      localStorage.setItem("mxw_presence_penalty", String(state.presencePenalty));
    } catch (_err) {}
  }

  function loadSamplingParams() {
    try {
      const savedTemp = parseFloat(localStorage.getItem("mxw_temp"));
      if (Number.isFinite(savedTemp)) {
        state.temp = Math.max(0, Math.min(2, savedTemp));
      }
      const savedMax = parseInt(localStorage.getItem("mxw_max_tokens"), 10);
      if (Number.isFinite(savedMax)) {
        state.maxTokens = Math.max(64, Math.min(4096, savedMax));
      }
      const savedTopK = parseInt(localStorage.getItem("mxw_top_k"), 10);
      if (Number.isFinite(savedTopK)) {
        state.topK = Math.max(0, Math.min(500, savedTopK));
      }
      const savedRep = parseFloat(localStorage.getItem("mxw_repetition_penalty"));
      if (Number.isFinite(savedRep)) {
        state.repetitionPenalty = Math.max(1.0, Math.min(2.0, savedRep));
      }
      const savedPres = parseFloat(localStorage.getItem("mxw_presence_penalty"));
      if (Number.isFinite(savedPres)) {
        state.presencePenalty = Math.max(0.0, Math.min(2.0, savedPres));
      }
    } catch (_err) {}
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
    state.pendingFolderId = null;
    showEmptyState();
    if (isMobile()) closeMobileSidebar();
    el.promptInput.focus();
  });

  el.newFolderBtn.addEventListener("click", () => {
    handleCreateFolder();
  });

  el.themeToggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  function syncThinkEffortUI() {
    el.thinkEffort.hidden = !state.thinkEnabled;
    el.thinkEffort.value = state.thinkEffort;
  }

  el.toggleThink.addEventListener("click", () => {
    state.thinkEnabled = !state.thinkEnabled;
    el.toggleThink.classList.toggle("active", state.thinkEnabled);
    el.toggleThink.setAttribute("aria-pressed", String(state.thinkEnabled));
    syncThinkEffortUI();
  });

  el.thinkEffort.addEventListener("change", () => {
    const val = el.thinkEffort.value;
    state.thinkEffort = VALID_THINK_EFFORTS.has(val) ? val : "standard";
    try {
      localStorage.setItem("mxw_think_effort", state.thinkEffort);
    } catch (_err) {}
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
    saveSamplingParams();
  });

  el.paramMaxTokens.addEventListener("change", () => {
    const v = parseInt(el.paramMaxTokens.value, 10);
    state.maxTokens = Number.isFinite(v) ? Math.max(64, Math.min(4096, v)) : 1024;
    updateParamsSummary();
    saveSamplingParams();
  });

  el.paramTopK.addEventListener("change", () => {
    const v = parseInt(el.paramTopK.value, 10);
    state.topK = Number.isFinite(v) ? Math.max(0, Math.min(500, v)) : 40;
    updateParamsSummary();
    saveSamplingParams();
  });

  el.paramRepPenalty.addEventListener("input", () => {
    const v = parseFloat(el.paramRepPenalty.value);
    state.repetitionPenalty = Number.isFinite(v) ? Math.max(1.0, Math.min(2.0, v)) : 1.0;
    updateParamsSummary();
    saveSamplingParams();
  });

  el.paramPresPenalty.addEventListener("input", () => {
    const v = parseFloat(el.paramPresPenalty.value);
    state.presencePenalty = Number.isFinite(v) ? Math.max(0.0, Math.min(2.0, v)) : 0.0;
    updateParamsSummary();
    saveSamplingParams();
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
    let savedEffort = "standard";
    try {
      savedTheme = localStorage.getItem("mxw_theme") || "dark";
      savedEffort = localStorage.getItem("mxw_think_effort") || "standard";
    } catch (_err) {}
    state.thinkEffort = VALID_THINK_EFFORTS.has(savedEffort) ? savedEffort : "standard";
    state.collapsedFolders = loadCollapsedFolders();
    loadSamplingParams();
    applyTheme(savedTheme);
    syncThinkEffortUI();
    updateParamsSummary();
    await Promise.all([refreshStatus(), refreshChats()]);
    state.statusTimer = setInterval(() => {
      if (!state.generating) refreshStatus();
    }, 10000);
    el.promptInput.focus();
  }

  init();
})();

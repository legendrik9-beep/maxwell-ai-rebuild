/* Strictly XSS-safe Markdown renderer for maxwell-llm (100% offline, zero dependencies). */
(function (global) {
  "use strict";

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isSafeHttpUrl(rawUrl) {
    if (!rawUrl) return false;
    var trimmed = String(rawUrl).trim();
    return /^https?:\/\/[^\s<>"'`]+$/i.test(trimmed);
  }

  function decodeEscapedUrl(url) {
    return String(url || "")
      .replace(/&amp;/g, "&")
      .replace(/&#39;/g, "'");
  }

  function trimBalancedUrl(rawUrl) {
    var cleanUrl = rawUrl;
    var trailing = "";
    while (cleanUrl.length > 0) {
      var last = cleanUrl.slice(-1);
      if (/[.,;:!?]/.test(last)) {
        trailing = last + trailing;
        cleanUrl = cleanUrl.slice(0, -1);
      } else if (last === ")") {
        var opens = (cleanUrl.match(/\(/g) || []).length;
        var closes = (cleanUrl.match(/\)/g) || []).length;
        if (closes > opens) {
          trailing = last + trailing;
          cleanUrl = cleanUrl.slice(0, -1);
        } else {
          break;
        }
      } else {
        break;
      }
    }
    return { url: cleanUrl, trailing: trailing };
  }

  function renderInline(escapedText) {
    // Protect inline code spans first.
    var codeSpans = [];
    var links = [];
    var s = escapedText.replace(/`([^`\n]+)`/g, function (_m, code) {
      var idx = codeSpans.length;
      codeSpans.push('<code class="md-inline-code">' + code + "</code>");
      return "\u0000IC" + idx + "\u0000";
    });

    // Safe Markdown links: [label](url) with balanced parentheses support (e.g. Wikipedia URLs)
    // Immediately protect rendered <a> tags with \u0000LK<idx>\u0000 before autolinking & emphasis.
    s = s.replace(
      /\[([^\]]+)\]\(((?:[^\s()]+|\([^\s()]*\))+)\)/g,
      function (_m, label, url) {
        var decodedUrl = decodeEscapedUrl(url);
        if (!isSafeHttpUrl(decodedUrl)) {
          return label + " (" + url + ")";
        }
        var safeHref = escapeHtml(decodedUrl);
        var idx = links.length;
        links.push(
          '<a href="' +
            safeHref +
            '" target="_blank" rel="noopener noreferrer">' +
            label +
            "</a>"
        );
        return "\u0000LK" + idx + "\u0000";
      }
    );

    // Auto-link bare http(s) URLs not already inside an anchor tag (with balanced parens).
    s = s.replace(
      /(^|[\s(>])(https?:\/\/[^\s<>"']+)/g,
      function (match, prefix, rawUrl) {
        var trimmed = trimBalancedUrl(rawUrl);
        var cleanUrl = trimmed.url;
        var trailing = trimmed.trailing;
        var decodedUrl = decodeEscapedUrl(cleanUrl);
        if (!isSafeHttpUrl(decodedUrl)) return match;
        var safeHref = escapeHtml(decodedUrl);
        var idx = links.length;
        links.push(
          '<a href="' +
            safeHref +
            '" target="_blank" rel="noopener noreferrer">' +
            cleanUrl +
            "</a>"
        );
        return prefix + "\u0000LK" + idx + "\u0000" + trailing;
      }
    );

    // Bold (**text** or __text__)
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");

    // Strikethrough (~~text~~)
    s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");

    // Italic (*text* or _text_)
    s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    s = s.replace(/(^|[^_\w])_([^_\n]+)_(?![_\w])/g, "$1<em>$2</em>");

    // Restore protected links and inline code spans.
    s = s.replace(/\u0000LK(\d+)\u0000/g, function (_m, idx) {
      return links[Number(idx)] || "";
    });
    s = s.replace(/\u0000IC(\d+)\u0000/g, function (_m, idx) {
      return codeSpans[Number(idx)] || "";
    });

    return s;
  }

  function splitTableRow(line) {
    var trimmed = line.trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    return trimmed.split("|").map(function (cell) {
      return cell.trim();
    });
  }

  function isTableSeparator(line) {
    var trimmed = line.trim();
    if (!trimmed.includes("-")) return false;
    return /^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$/.test(trimmed);
  }

  function renderCodeBlock(lang, rawCode) {
    var safeLang = escapeHtml((lang || "").trim().slice(0, 32));
    var label = safeLang || "text";
    var escapedCode = escapeHtml(rawCode);
    return (
      '<div class="md-code-block">' +
      '<div class="md-code-header">' +
      '<span class="md-code-lang">' +
      label +
      "</span>" +
      '<button type="button" class="md-copy-code-btn" data-copy-code="1">Kopieren</button>' +
      "</div>" +
      "<pre><code>" +
      escapedCode +
      "</code></pre>" +
      "</div>"
    );
  }

  function render(markdownText) {
    var raw = String(markdownText == null ? "" : markdownText)
      .replace(/\u0000/g, "")
      .replace(/\r\n?/g, "\n");
    if (!raw.trim()) return "";

    // Step 1: Extract fenced code blocks first so their contents are never parsed as Markdown.
    // Also handles an unclosed fence at EOF cleanly during live streaming.
    var codeBlocks = [];
    var lines = raw.split("\n");
    var processedLines = [];
    var inFence = false;
    var fenceLang = "";
    var fenceBuf = [];

    for (var i = 0; i < lines.length; i++) {
      var ln = lines[i];
      if (!inFence) {
        var openMatch = ln.match(/^\s*```([^\s`]*)\s*$/);
        if (openMatch) {
          inFence = true;
          fenceLang = openMatch[1] || "";
          fenceBuf = [];
          continue;
        }
        processedLines.push(ln);
      } else {
        if (/^\s*```\s*$/.test(ln)) {
          var idx = codeBlocks.length;
          codeBlocks.push(renderCodeBlock(fenceLang, fenceBuf.join("\n")));
          processedLines.push("\u0000CB" + idx + "\u0000");
          inFence = false;
          fenceLang = "";
          fenceBuf = [];
        } else {
          fenceBuf.push(ln);
        }
      }
    }
    if (inFence) {
      var unclosedIdx = codeBlocks.length;
      codeBlocks.push(renderCodeBlock(fenceLang, fenceBuf.join("\n")));
      processedLines.push("\u0000CB" + unclosedIdx + "\u0000");
    }

    // Step 2: Escape ALL remaining text before applying Markdown block/inline rules (strict XSS safety).
    var escapedLines = processedLines.map(function (line) {
      if (/^\u0000CB\d+\u0000$/.test(line)) return line;
      return escapeHtml(line);
    });

    // Step 3: Block-level parsing.
    var out = [];
    var idxLine = 0;
    var n = escapedLines.length;

    while (idxLine < n) {
      var line = escapedLines[idxLine];

      // Code block placeholder
      var cbMatch = line.match(/^\u0000CB(\d+)\u0000$/);
      if (cbMatch) {
        out.push(codeBlocks[Number(cbMatch[1])]);
        idxLine++;
        continue;
      }

      // Blank line
      if (!line.trim()) {
        idxLine++;
        continue;
      }

      // Headings (# to ####)
      var hMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        var level = hMatch[1].length;
        out.push("<h" + level + ">" + renderInline(hMatch[2].trim()) + "</h" + level + ">");
        idxLine++;
        continue;
      }

      // Horizontal rule
      if (/^\s*(?:---+|___+|\*\*\*+)\s*$/.test(line)) {
        out.push("<hr />");
        idxLine++;
        continue;
      }

      // Blockquote (escaped '>' is '&gt;')
      if (/^\s*&gt;\s?/.test(line)) {
        var bqLines = [];
        while (idxLine < n && /^\s*&gt;\s?/.test(escapedLines[idxLine])) {
          bqLines.push(escapedLines[idxLine].replace(/^\s*&gt;\s?/, ""));
          idxLine++;
        }
        out.push("<blockquote>" + bqLines.map(renderInline).join("<br />") + "</blockquote>");
        continue;
      }

      // GFM Table
      if (
        line.includes("|") &&
        idxLine + 1 < n &&
        isTableSeparator(escapedLines[idxLine + 1])
      ) {
        var headers = splitTableRow(line);
        idxLine += 2;
        var rows = [];
        while (
          idxLine < n &&
          escapedLines[idxLine].trim() &&
          escapedLines[idxLine].includes("|") &&
          !/^\u0000CB\d+\u0000$/.test(escapedLines[idxLine])
        ) {
          rows.push(splitTableRow(escapedLines[idxLine]));
          idxLine++;
        }
        var tbl = '<div class="md-table-wrap"><table><thead><tr>';
        for (var h = 0; h < headers.length; h++) {
          tbl += "<th>" + renderInline(headers[h]) + "</th>";
        }
        tbl += "</tr></thead><tbody>";
        for (var r = 0; r < rows.length; r++) {
          tbl += "<tr>";
          for (var c = 0; c < headers.length; c++) {
            tbl += "<td>" + renderInline(rows[r][c] || "") + "</td>";
          }
          tbl += "</tr>";
        }
        tbl += "</tbody></table></div>";
        out.push(tbl);
        continue;
      }

      // Unordered list
      if (/^\s*[-*+]\s+/.test(line)) {
        var ulItems = [];
        while (idxLine < n && /^\s*[-*+]\s+/.test(escapedLines[idxLine])) {
          ulItems.push(escapedLines[idxLine].replace(/^\s*[-*+]\s+/, ""));
          idxLine++;
        }
        out.push(
          "<ul>" +
            ulItems
              .map(function (it) {
                return "<li>" + renderInline(it) + "</li>";
              })
              .join("") +
            "</ul>"
        );
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        var olItems = [];
        while (idxLine < n && /^\s*\d+\.\s+/.test(escapedLines[idxLine])) {
          olItems.push(escapedLines[idxLine].replace(/^\s*\d+\.\s+/, ""));
          idxLine++;
        }
        out.push(
          "<ol>" +
            olItems
              .map(function (it) {
                return "<li>" + renderInline(it) + "</li>";
              })
              .join("") +
            "</ol>"
        );
        continue;
      }

      // Paragraph
      var pLines = [];
      while (
        idxLine < n &&
        escapedLines[idxLine].trim() &&
        !/^\u0000CB\d+\u0000$/.test(escapedLines[idxLine]) &&
        !/^(#{1,4})\s+/.test(escapedLines[idxLine]) &&
        !/^\s*(?:---+|___+|\*\*\*+)\s*$/.test(escapedLines[idxLine]) &&
        !/^\s*&gt;\s?/.test(escapedLines[idxLine]) &&
        !/^\s*[-*+]\s+/.test(escapedLines[idxLine]) &&
        !/^\s*\d+\.\s+/.test(escapedLines[idxLine]) &&
        !(
          escapedLines[idxLine].includes("|") &&
          idxLine + 1 < n &&
          isTableSeparator(escapedLines[idxLine + 1])
        )
      ) {
        pLines.push(escapedLines[idxLine]);
        idxLine++;
      }
      out.push("<p>" + pLines.map(renderInline).join("<br />") + "</p>");
    }

    return out.join("\n");
  }

  global.MxwMarkdown = {
    render: render,
    escapeHtml: escapeHtml,
    isSafeHttpUrl: isSafeHttpUrl,
  };
})(window);

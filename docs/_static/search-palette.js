(function () {
  "use strict";

  var isMac = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
  var shortcutLabel = isMac ? "⌘K" : "Ctrl K";

  function getUrlRoot() {
    if (window.DOCUMENTATION_OPTIONS && typeof window.DOCUMENTATION_OPTIONS.URL_ROOT === "string") {
      return window.DOCUMENTATION_OPTIONS.URL_ROOT;
    }
    var meta = document.querySelector("[data-ft-root]");
    return meta ? meta.getAttribute("data-ft-root") : "./";
  }

  var root = getUrlRoot();
  if (root && root[root.length - 1] !== "/") {
    root += "/";
  }

  function joinRoot(rel) {
    if (!root || root === "./") return rel;
    return root + rel;
  }

  function categoryFor(docname) {
    if (docname.indexOf("api/") === 0) return "API";
    if (docname.indexOf("recipes/") === 0 || docname === "start" || docname === "cookbook") return "Cookbook";
    if (docname.indexOf("methodology") === 0) return "Methodology";
    if (docname === "glossary") return "Glossary";
    return "Docs";
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function highlight(text, query) {
    var safe = escapeHtml(text);
    if (!query) return safe;
    var tokens = query.trim().split(/\s+/).filter(Boolean);
    if (!tokens.length) return safe;
    var pattern = tokens
      .map(function (t) { return t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); })
      .join("|");
    return safe.replace(new RegExp("(" + pattern + ")", "gi"), "<mark>$1</mark>");
  }

  // Lazy-load Sphinx's searchindex.js without disturbing Sphinx's Search global if present
  var indexPromise = null;
  var parsedEntries = null;
  var rawIndex = null;

  function buildEntries(idx) {
    rawIndex = idx;
    var entries = [];
    var docnames = idx.docnames || [];
    var titles = idx.titles || [];
    var seen = Object.create(null);

    function add(title, sub, url, cat, priority) {
      var key = url + "|" + title;
      if (seen[key]) return;
      seen[key] = true;
      entries.push({
        title: title,
        titleLower: title.toLowerCase(),
        sub: sub,
        subLower: sub.toLowerCase(),
        url: url,
        cat: cat,
        priority: priority,
      });
    }

    // 1. Top-level pages
    for (var i = 0; i < docnames.length; i++) {
      var doc = docnames[i];
      if (doc === "index") continue;
      add(titles[i] || doc, doc.replace(/\//g, " / "), joinRoot(doc + ".html"), categoryFor(doc), 3);
    }

    // 2. Python API symbols (classes, functions, methods)
    var objects = idx.objects || {};
    var objtypes = idx.objtypes || {};
    Object.keys(objects).forEach(function (mod) {
      var list = objects[mod] || [];
      for (var j = 0; j < list.length; j++) {
        var o = list[j];
        var docIdx = o[0];
        var typeId = o[1];
        var shortAnchor = o[3];
        var name = o[4];
        var doc = docnames[docIdx];
        if (!doc) continue;
        var fullName = mod ? mod + "." + name : name;
        var anchor = shortAnchor === "-" ? fullName : (shortAnchor || fullName);
        var kind = (objtypes[typeId] && objtypes[typeId][1]) || "symbol";
        var isMethod = kind === "method" || kind === "attribute" || kind === "property";
        add(
          name,
          (mod || titles[docIdx] || doc) + " · " + kind,
          joinRoot(doc + ".html#" + anchor),
          "API",
          isMethod ? 1 : 4
        );
      }
    });

    // 3. Section headings
    var alltitles = idx.alltitles || {};
    Object.keys(alltitles).forEach(function (heading) {
      var refs = alltitles[heading] || [];
      for (var k = 0; k < refs.length; k++) {
        var ref = refs[k];
        var doc = docnames[ref[0]];
        var anchor = ref[1];
        if (!doc || !anchor) continue;
        add(
          heading,
          titles[ref[0]] || doc,
          joinRoot(doc + ".html#" + anchor),
          categoryFor(doc),
          2
        );
      }
    });

    return entries;
  }

  function loadIndex() {
    if (parsedEntries) return Promise.resolve(parsedEntries);
    if (indexPromise) return indexPromise;

    indexPromise = fetch(joinRoot("searchindex.js"))
      .then(function (resp) {
        if (!resp.ok) throw new Error("Failed to load searchindex.js");
        return resp.text();
      })
      .then(function (text) {
        var start = text.indexOf("{");
        var end = text.lastIndexOf("}");
        if (start === -1 || end === -1) throw new Error("Unexpected searchindex format");
        var idx = JSON.parse(text.slice(start, end + 1));
        parsedEntries = buildEntries(idx);
        return parsedEntries;
      })
      .catch(function () {
        parsedEntries = [];
        return parsedEntries;
      });

    return indexPromise;
  }

  var quickJumps = [
    { title: "Your first valuation", sub: "Price a Chilean Treasury bond (BTP) end to end", url: joinRoot("start.html"), cat: "Cookbook" },
    { title: "Stochastic models, Monte Carlo and xVA", sub: "Calibrate HW1F/G2++, simulate Q paths and compute CVA/FVA/KVA", url: joinRoot("recipes/simulation_xva.html"), cat: "Cookbook" },
    { title: "Curves, swaps and FX", sub: "Bootstrap ICP, SOFR and USD discounting under CSA", url: joinRoot("recipes/market.html"), cat: "Cookbook" },
    { title: "Stochastic models and calibration", sub: "Short-rate, FX, inflation, SABR and hybrid calibration", url: joinRoot("methodology/stochastic-models.html"), cat: "Methodology" },
    { title: "Monte Carlo simulation, exposure and xVA", sub: "Simulation grids, netting, CSA, MPOR and bilateral xVA", url: joinRoot("methodology/simulation-xva.html"), cat: "Methodology" },
    { title: "Python API reference", sub: "All modules, classes and function signatures", url: joinRoot("api/index.html"), cat: "API" },
  ];

  function searchEntries(query, entries) {
    var q = query.trim().toLowerCase();
    if (!q) return [];
    var tokens = q.split(/\s+/).filter(Boolean);
    var scored = [];

    for (var i = 0; i < entries.length; i++) {
      var e = entries[i];
      var match = true;
      var score = e.priority * 4;

      if (e.titleLower === q) {
        score += 120;
      } else if (e.titleLower.indexOf(q) === 0) {
        score += 80;
      } else if (e.titleLower.indexOf(q) !== -1) {
        score += 45;
      }

      for (var t = 0; t < tokens.length; t++) {
        var tok = tokens[t];
        var inTitle = e.titleLower.indexOf(tok);
        var inSub = e.subLower.indexOf(tok);
        if (inTitle === -1 && inSub === -1) {
          match = false;
          break;
        }
        if (inTitle === 0) score += 26;
        else if (inTitle !== -1) score += 16;
        if (inSub !== -1) score += 6;
      }

      if (match) {
        scored.push({ entry: e, score: score });
      }
    }

    // Fallback to Sphinx inverted full-text terms when title/symbol matches are sparse
    if (scored.length < 5 && rawIndex && rawIndex.terms) {
      var docnames = rawIndex.docnames || [];
      var titles = rawIndex.titles || [];
      var termHits = Object.create(null);
      for (var k = 0; k < tokens.length; k++) {
        var docs = rawIndex.terms[tokens[k]];
        if (docs === undefined) continue;
        var arr = Array.isArray(docs) ? docs : [docs];
        for (var d = 0; d < arr.length; d++) {
          termHits[arr[d]] = (termHits[arr[d]] || 0) + 1;
        }
      }
      var existingUrls = Object.create(null);
      for (var s = 0; s < scored.length; s++) existingUrls[scored[s].entry.url] = true;

      Object.keys(termHits).forEach(function (docIdxStr) {
        var docIdx = Number(docIdxStr);
        var doc = docnames[docIdx];
        if (!doc || doc === "index") return;
        var url = joinRoot(doc + ".html");
        if (existingUrls[url]) return;
        scored.push({
          entry: {
            title: titles[docIdx] || doc,
            sub: "Full-text match · " + doc.replace(/\//g, " / "),
            url: url + "?highlight=" + encodeURIComponent(query.trim()),
            cat: categoryFor(doc),
          },
          score: termHits[docIdxStr] * 10,
        });
      });
    }

    scored.sort(function (a, b) {
      return b.score - a.score || a.entry.title.localeCompare(b.entry.title);
    });

    return scored.slice(0, 10).map(function (x) { return x.entry; });
  }

  // Build DOM once
  var backdrop = null;
  var inputEl = null;
  var bodyEl = null;
  var fullLinkEl = null;
  var activeIndex = 0;
  var currentItems = [];
  var previousFocus = null;

  function ensurePalette() {
    if (backdrop) return;

    backdrop = document.createElement("div");
    backdrop.className = "ft-palette-backdrop";
    backdrop.setAttribute("role", "dialog");
    backdrop.setAttribute("aria-modal", "true");
    backdrop.setAttribute("aria-label", "Search documentation");

    backdrop.innerHTML =
      '<div class="ft-palette">' +
        '<div class="ft-palette-head">' +
          '<svg class="ft-palette-icon" viewBox="0 0 24 24" aria-hidden="true">' +
            '<circle cx="10.5" cy="10.5" r="7"></circle>' +
            '<path d="m15.8 15.8 5.2 5.2"></path>' +
          "</svg>" +
          '<input class="ft-palette-input" type="search" autocomplete="off" spellcheck="false" placeholder="Search docs, classes, methods, formulas…">' +
          '<button class="ft-palette-close" type="button" aria-label="Close search">ESC</button>' +
        "</div>" +
        '<div class="ft-palette-body"></div>' +
        '<div class="ft-palette-foot">' +
          '<div class="ft-palette-hints">' +
            '<span><kbd class="ft-kbd">↑↓</kbd> navigate</span>' +
            '<span><kbd class="ft-kbd">↵</kbd> open</span>' +
            '<span><kbd class="ft-kbd">esc</kbd> close</span>' +
          "</div>" +
          '<a class="ft-palette-full" href="' + joinRoot("search.html") + '">Full search →</a>' +
        "</div>" +
      "</div>";

    document.body.appendChild(backdrop);

    inputEl = backdrop.querySelector(".ft-palette-input");
    bodyEl = backdrop.querySelector(".ft-palette-body");
    fullLinkEl = backdrop.querySelector(".ft-palette-full");

    backdrop.addEventListener("click", function (e) {
      if (e.target === backdrop) closePalette();
    });

    backdrop.querySelector(".ft-palette-close").addEventListener("click", closePalette);

    inputEl.addEventListener("input", function () {
      render(inputEl.value);
    });

    inputEl.addEventListener("keydown", function (e) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (currentItems.length) setActive((activeIndex + 1) % currentItems.length);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (currentItems.length) setActive((activeIndex - 1 + currentItems.length) % currentItems.length);
      } else if (e.key === "Enter") {
        e.preventDefault();
        if (currentItems[activeIndex]) {
          window.location.href = currentItems[activeIndex].url;
        } else if (inputEl.value.trim()) {
          window.location.href = joinRoot("search.html?q=" + encodeURIComponent(inputEl.value.trim()));
        }
      } else if (e.key === "Escape") {
        e.preventDefault();
        closePalette();
      }
    });
  }

  function setActive(idx) {
    activeIndex = idx;
    var rows = bodyEl.querySelectorAll(".ft-palette-item");
    for (var i = 0; i < rows.length; i++) {
      rows[i].classList.toggle("is-active", i === activeIndex);
      if (i === activeIndex && rows[i].scrollIntoView) {
        rows[i].scrollIntoView({ block: "nearest" });
      }
    }
  }

  function renderList(label, items, query) {
    currentItems = items;
    activeIndex = 0;

    if (!items.length) {
      bodyEl.innerHTML =
        '<div class="ft-palette-empty">No instant matches for <strong>' +
        escapeHtml(query) +
        "</strong>. Press <strong>Enter</strong> for full-text search.</div>";
      return;
    }

    var html = '<div class="ft-palette-group">' + escapeHtml(label) + '</div><ul class="ft-palette-list">';
    for (var i = 0; i < items.length; i++) {
      var item = items[i];
      html +=
        '<li class="ft-palette-item' + (i === 0 ? " is-active" : "") + '" data-idx="' + i + '">' +
          '<a href="' + escapeHtml(item.url) + '">' +
            '<div class="ft-palette-main">' +
              '<span class="ft-palette-title">' + highlight(item.title, query) + "</span>" +
              '<span class="ft-palette-sub">' + highlight(item.sub, query) + "</span>" +
            "</div>" +
            '<span class="ft-palette-badge">' + escapeHtml(item.cat) + "</span>" +
          "</a>" +
        "</li>";
    }
    html += "</ul>";
    bodyEl.innerHTML = html;

    var rows = bodyEl.querySelectorAll(".ft-palette-item");
    for (var r = 0; r < rows.length; r++) {
      rows[r].addEventListener("mouseenter", function () {
        setActive(Number(this.getAttribute("data-idx")));
      });
    }
  }

  function render(query) {
    var trimmed = query.trim();
    fullLinkEl.href = trimmed
      ? joinRoot("search.html?q=" + encodeURIComponent(trimmed))
      : joinRoot("search.html");

    if (!trimmed) {
      renderList("Quick jump", quickJumps, "");
      return;
    }

    if (!parsedEntries) {
      bodyEl.innerHTML = '<div class="ft-palette-empty">Loading search index…</div>';
      loadIndex().then(function (entries) {
        if (inputEl && inputEl.value.trim() === trimmed) {
          renderList("Results", searchEntries(trimmed, entries), trimmed);
        }
      });
      return;
    }

    var results = searchEntries(trimmed, parsedEntries);
    if (results.length) {
      results.push({
        title: 'Search all pages for "' + trimmed + '"',
        sub: "Open full Sphinx search results",
        url: joinRoot("search.html?q=" + encodeURIComponent(trimmed)),
        cat: "Search",
      });
    }
    renderList("Results", results, trimmed);
  }

  function openPalette(initialQuery) {
    ensurePalette();
    previousFocus = document.activeElement;
    backdrop.classList.add("is-open");
    document.body.style.overflow = "hidden";
    loadIndex();
    if (typeof initialQuery === "string") {
      inputEl.value = initialQuery;
    }
    render(inputEl.value);
    requestAnimationFrame(function () {
      inputEl.focus();
      inputEl.select();
    });
  }

  function closePalette() {
    if (!backdrop || !backdrop.classList.contains("is-open")) return;
    backdrop.classList.remove("is-open");
    document.body.style.overflow = "";
    if (previousFocus && typeof previousFocus.focus === "function") {
      previousFocus.focus();
    }
  }

  // Global keyboard shortcut: Ctrl+K / Cmd+K (and "/" when outside inputs)
  document.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (backdrop && backdrop.classList.contains("is-open")) {
        closePalette();
      } else {
        openPalette();
      }
      return;
    }
    if (
      e.key === "/" &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      !(document.activeElement && /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName))
    ) {
      e.preventDefault();
      openPalette();
    }
  });

  // Wire up header search bar on home page & sidebar search hint on Furo pages
  function wireSearchTriggers() {
    var kbdBadges = document.querySelectorAll("[data-ft-shortcut]");
    for (var i = 0; i < kbdBadges.length; i++) {
      kbdBadges[i].textContent = shortcutLabel;
    }

    var trigger = document.querySelector("[data-ft-search-trigger]");
    if (trigger) {
      trigger.addEventListener("click", function (e) {
        e.preventDefault();
        openPalette();
      });
      var homeInput = trigger.querySelector('input[type="search"]');
      if (homeInput) {
        homeInput.addEventListener("focus", function (e) {
          e.preventDefault();
          homeInput.blur();
          openPalette();
        });
      }
    }

    // Add subtle Ctrl+K badge inside Furo sidebar search container
    var sidebarSearch = document.querySelector(".sidebar-search-container");
    if (sidebarSearch && !sidebarSearch.querySelector(".ft-sidebar-kbd")) {
      var badge = document.createElement("kbd");
      badge.className = "ft-kbd ft-sidebar-kbd";
      badge.textContent = shortcutLabel;
      badge.setAttribute("aria-hidden", "true");
      sidebarSearch.appendChild(badge);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", wireSearchTriggers);
  } else {
    wireSearchTriggers();
  }
})();

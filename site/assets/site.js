/* MuJoCo From Scratch — shared page behaviour.
   Needs window.COURSE (from toc.js). Each lesson page sets <body data-lesson="2.3">.
   The script injects: top bar, sidebar, lesson title, breadcrumb, prev/next links,
   code-block headers with copy buttons, and syntax highlighting. */
(function () {
  "use strict";
  var C = window.COURSE || { chapters: [] };
  var body = document.body;
  var isLesson = !!body.dataset.lesson;
  var root = body.dataset.root || (isLesson ? "../" : "");

  function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } }

  // ----- code font (chosen by --font-code in style.css) -----
  // 1) http(s): style.css's @font-face fetches assets/fonts/*.woff2.
  // 2) file:// : browsers block font files there, so add fonts-embedded.css (data URIs).
  // 3) still not available (e.g. assets copied without the fonts): load it from Google Fonts.
  (function codeFont() {
    function addCss(href) { var l = document.createElement("link"); l.rel = "stylesheet"; l.href = href; document.head.appendChild(l); }
    if (location.protocol === "file:") addCss(root + "assets/fonts-embedded.css");
    if (!document.fonts || !document.fonts.load) return;
    var GOOGLE = {
      "Noto Sans Mono": "Noto+Sans+Mono:wght@100..900",
      "Cousine": "Cousine:ital,wght@0,400;0,700;1,400",
      "Literata": "Literata:ital,opsz,wght@0,7..72,400..700;1,7..72,400..700"
    };
    ["--font-code", "--font-body"].forEach(function (v) {
      var fam = (getComputedStyle(document.documentElement).getPropertyValue(v).split(",")[0] || "").trim().replace(/^["']|["']$/g, "");
      if (!GOOGLE[fam]) return;
      var google = function () { addCss("https://fonts.googleapis.com/css2?family=" + GOOGLE[fam] + "&display=swap"); };
      setTimeout(function () {   // give the local/embedded font a moment, then check
        document.fonts.load('1em "' + fam + '"').then(function (faces) { if (!faces.length) google(); }, google);
      }, 300);
    });
  })();

  // ----- theme -----
  var saved = store("mfs-theme");
  if (saved === "light" || saved === "dark") document.documentElement.setAttribute("data-theme", saved);
  function toggleTheme() {
    var cur = document.documentElement.getAttribute("data-theme");
    if (!cur) cur = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    var nxt = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", nxt);
    store("mfs-theme", nxt);
  }

  // ----- flat lesson list -----
  var flat = [];
  C.chapters.forEach(function (ch) {
    ch.lessons.forEach(function (l) { flat.push({ ch: ch, l: l }); });
  });
  function href(l) { return root + "lessons/" + l.file; }
  var idx = -1;
  if (isLesson) for (var i = 0; i < flat.length; i++) if (flat[i].l.id === body.dataset.lesson) idx = i;
  var cur = idx >= 0 ? flat[idx] : null;

  // ----- wrap existing content in layout -----
  var content = Array.prototype.slice.call(body.childNodes);
  var top = document.createElement("header");
  top.className = "topbar";
  top.innerHTML =
    '<button type="button" id="sb-toggle" title="Show/hide contents">&#9776; Contents</button>' +
    '<a class="brand" href="' + root + 'index.html">MuJoCo <span>From Scratch</span></a>' +
    '<span class="spacer"></span>' +
    '<button type="button" id="width-toggle" title="Reading width: comfortable or wide">&#8596; Width</button>' +
    '<button type="button" id="theme-toggle" title="Toggle light/dark">&#9680; Theme</button>';
  var layout = document.createElement("div"); layout.className = "layout";
  var side = document.createElement("nav"); side.className = "sidebar"; side.setAttribute("aria-label", "Course contents");
  var main = document.createElement("main");
  content.forEach(function (n) { if (!(n.tagName === "SCRIPT")) main.appendChild(n); });
  layout.appendChild(side); layout.appendChild(main);
  body.insertBefore(layout, body.firstChild);
  body.insertBefore(top, layout);

  // ----- sidebar -----
  var sb = "";
  C.chapters.forEach(function (ch) {
    var open = cur && cur.ch === ch ? " open" : "";
    sb += "<details" + open + "><summary>" + ch.num + ". " + ch.title + "</summary><ol>";
    ch.lessons.forEach(function (l) {
      var c = cur && cur.l === l ? ' class="current"' : "";
      sb += '<li><a' + c + ' href="' + href(l) + '"><span class="num">' + l.id + "</span>" + l.title + "</a></li>";
    });
    sb += "</ol></details>";
  });
  side.innerHTML = '<p style="margin:.2rem .3rem .6rem"><a href="' + root + 'index.html">&larr; Course home</a></p>' + sb;
  if (store("mfs-sidebar") === "hidden" && window.innerWidth > 900) body.classList.add("sidebar-hidden");
  document.getElementById("sb-toggle").onclick = function () {
    if (window.innerWidth <= 900) { body.classList.toggle("sidebar-open"); return; }
    body.classList.toggle("sidebar-hidden");
    store("mfs-sidebar", body.classList.contains("sidebar-hidden") ? "hidden" : "shown");
  };
  document.getElementById("theme-toggle").onclick = toggleTheme;
  // ----- reading width: comfortable (default) or wide (learncpp-style), remembered -----
  if (store("mfs-width") === "wide") body.classList.add("wide");
  document.getElementById("width-toggle").onclick = function () {
    body.classList.toggle("wide");
    store("mfs-width", body.classList.contains("wide") ? "wide" : "normal");
  };
  var curLink = side.querySelector("a.current");
  if (curLink) curLink.scrollIntoView({ block: "center" });

  // ----- lesson header + prev/next -----
  function navHtml() {
    var h = '<nav class="lesson-nav">';
    if (idx > 0) { var p = flat[idx - 1].l; h += '<a class="prev" href="' + href(p) + '"><small>&larr; Previous</small>' + p.id + " — " + p.title + "</a>"; }
    if (idx >= 0 && idx < flat.length - 1) { var n = flat[idx + 1].l; h += '<a class="next" href="' + href(n) + '"><small>Next &rarr;</small>' + n.id + " — " + n.title + "</a>"; }
    return h + "</nav>";
  }
  if (cur) {
    document.title = cur.l.id + " — " + cur.l.title + " | MuJoCo From Scratch";
    var art = main.querySelector("article") || main;
    var head = document.createElement("div");
    head.innerHTML =
      '<div class="breadcrumb"><a href="' + root + 'index.html">Home</a> &rsaquo; Chapter ' + cur.ch.num + ": " + cur.ch.title + "</div>" +
      '<h1><span class="lesson-num">' + cur.l.id + "</span> — " + cur.l.title + "</h1>" + navHtml();
    art.insertBefore(head, art.firstChild);
    var foot = document.createElement("div"); foot.innerHTML = "<hr>" + navHtml();
    art.appendChild(foot);
  }

  // ----- code blocks: header with filename/lang + copy button -----
  Array.prototype.forEach.call(main.querySelectorAll("pre"), function (pre) {
    if (pre.parentNode.classList.contains("codeblock")) return;
    var code = pre.querySelector("code");
    var label = pre.dataset.file || pre.dataset.label || "";
    if (!label && code) { var m = /language-(\w+)/.exec(code.className); if (m) label = m[1]; }
    if (pre.classList.contains("output") && !label) label = "Output";
    var wrap = document.createElement("div"); wrap.className = "codeblock";
    pre.parentNode.insertBefore(wrap, pre);
    var headEl = document.createElement("div"); headEl.className = "codehead";
    headEl.innerHTML = '<span class="fname"></span>';
    headEl.firstChild.textContent = label;
    if (!pre.classList.contains("output")) {
      var b = document.createElement("button"); b.type = "button"; b.className = "copy"; b.textContent = "Copy";
      b.onclick = function () {
        var t = (code || pre).innerText;
        var done = function () { b.textContent = "Copied!"; setTimeout(function () { b.textContent = "Copy"; }, 1400); };
        if (navigator.clipboard) navigator.clipboard.writeText(t).then(done, function () {}); else done();
      };
      headEl.appendChild(b);
    }
    wrap.appendChild(headEl); wrap.appendChild(pre);
  });

  // ----- tables: wrap so wide ones scroll inside, not the page -----
  Array.prototype.forEach.call(main.querySelectorAll("table"), function (t) {
    if (t.parentNode.classList.contains("table-wrap")) return;
    var w = document.createElement("div"); w.className = "table-wrap";
    t.parentNode.insertBefore(w, t); w.appendChild(t);
  });

  // ----- syntax highlighting (optional; page stays readable offline) -----
  var s = document.createElement("script");
  s.src = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js";
  s.onload = function () {
    var extra = ["powershell", "bash", "xml", "python", "yaml", "cmake"];
    var pending = extra.length;
    extra.forEach(function (lang) {
      var e = document.createElement("script");
      e.src = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/languages/" + lang + ".min.js";
      e.onload = e.onerror = function () { if (--pending === 0) run(); };
      document.head.appendChild(e);
    });
    function run() {
      Array.prototype.forEach.call(main.querySelectorAll("pre code[class*='language-']"), function (c) {
        try { window.hljs.highlightElement(c); } catch (err) {}
      });
    }
  };
  document.head.appendChild(s);

  // ----- index page: render chapter cards + search -----
  var toc = document.getElementById("course-toc");
  if (toc) {
    var h = "";
    C.chapters.forEach(function (ch) {
      h += '<section class="chapter-card" id="ch-' + ch.num + '"><h2>Chapter ' + ch.num + ": " + ch.title +
        (ch.track ? '<span class="track-tag">' + ch.track + "</span>" : "") + "</h2>";
      if (ch.blurb) h += '<p class="blurb">' + ch.blurb + "</p>";
      h += "<ol>";
      ch.lessons.forEach(function (l) {
        h += '<li><a href="' + href(l) + '"><span class="num">' + l.id + "</span>" + l.title + "</a></li>";
      });
      h += "</ol></section>";
    });
    toc.innerHTML = h;
    var q = document.getElementById("search"), out = document.getElementById("search-results");
    if (q && out) q.oninput = function () {
      var v = q.value.trim().toLowerCase();
      if (!v) { out.innerHTML = ""; return; }
      var hits = flat.filter(function (x) { return (x.l.id + " " + x.l.title + " " + (x.l.tags || "")).toLowerCase().indexOf(v) >= 0; }).slice(0, 25);
      out.innerHTML = hits.map(function (x) { return '<a href="' + href(x.l) + '">' + x.l.id + " — " + x.l.title + "</a>"; }).join("") || "<p>No matching lessons.</p>";
    };
  }
})();

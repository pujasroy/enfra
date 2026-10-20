// Internal link refresh - front end. Talks only to this app's own server;
// the API keys live on the server, never in the browser.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = { needsPassword: false, timer: null, jobId: null, cleanHtml: "", shownBefore: false };

  // How the posts are drawn inside the panes (sandboxed: no scripts run, links open in a new tab)
  const ARTICLE_CSS = `
    body { font-family: "Source Serif 4", Georgia, serif; color: #1C2B45; line-height: 1.72;
           font-size: 17px; max-width: 70ch; margin: 0 auto; padding: 28px 30px 60px; background: #fff; }
    h1, h2, h3, h4 { font-family: "Schibsted Grotesk", system-ui, sans-serif; line-height: 1.25; margin: 1.6em 0 .5em; }
    h1 { font-size: 30px; } h2 { font-size: 24px; } h3 { font-size: 19px; }
    p, ul, ol { margin: 0 0 1em; }
    a { color: #2D5BD8; }
    img, video { max-width: 100%; height: auto; }
    table { border-collapse: collapse; width: 100%; font-size: 15px; margin: 1.2em 0; }
    th, td { border: 1px solid #D9DFE8; padding: 7px 9px; text-align: left; vertical-align: top; }
    blockquote { border-left: 3px solid #D9DFE8; margin: 1.2em 0; padding: .1em 1em; color: #55627A; }
    pre, code { font-size: 14px; background: #EEF1F5; border-radius: 4px; }
    pre { padding: 12px; overflow: auto; }`;

  function frameDoc(body) {
    return `<!doctype html><html><head><meta charset="utf-8"><base target="_blank">
      <link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap" rel="stylesheet">
      <style>${ARTICLE_CSS}</style></head><body>${body}</body></html>`;
  }

  function headers() {
    const h = { "Content-Type": "application/json" };
    if (state.needsPassword) h["X-App-Password"] = $("password").value;
    return h;
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, { ...opts, headers: headers() });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `The server answered ${res.status}.`);
    return data;
  }

  // ---------------------------------------------------------------- start
  api("/api/config").then((cfg) => {
    state.needsPassword = cfg.needs_password;
    $("pw-field").hidden = !cfg.needs_password;
    $("mock-note").hidden = !cfg.mock;
    try { const saved = sessionStorage.getItem("ilr-pw"); if (saved) $("password").value = saved; } catch (_) {}
  }).catch(() => {});

  $("form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const html = $("html").value.trim();
    const err = $("form-error");
    err.hidden = true;
    if (!html) { err.textContent = "Paste the page's HTML first."; err.hidden = false; $("html").focus(); return; }
    $("go").disabled = true;
    try {
      if (state.needsPassword) { try { sessionStorage.setItem("ilr-pw", $("password").value); } catch (_) {} }
      const job = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({ html, page_url: $("page_url").value, sitemap_url: $("sitemap_url").value }),
      });
      state.jobId = job.id;
      showCompare();
      poll();
    } catch (e) {
      err.textContent = e.message;
      err.hidden = false;
    } finally {
      $("go").disabled = false;
    }
  });

  $("restart").addEventListener("click", () => {
    clearTimeout(state.timer);
    state.jobId = null;
    $("screen-compare").hidden = true;
    $("screen-input").hidden = false;
    window.scrollTo(0, 0);
  });

  $("copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(state.cleanHtml);
      $("copy").textContent = "Copied";
      setTimeout(() => ($("copy").textContent = "Copy refreshed HTML"), 1800);
    } catch (_) {
      $("copy").textContent = "Copy failed - select and copy from the After pane";
    }
  });

  // ---------------------------------------------------------------- screen 2
  function showCompare() {
    $("screen-input").hidden = true;
    $("screen-compare").hidden = false;
    state.shownBefore = false;
    $("post-title").textContent = "Reading your post…";
    $("post-url").textContent = "";
    $("before-sub").textContent = "Finding the article…";
    $("before-wait").hidden = false;
    $("before-frame").hidden = true;
    $("after-sub").textContent = "Refreshing internal links, please wait";
    $("progress").hidden = false;
    $("error-box").hidden = true;
    $("after-frame").hidden = true;
    $("after-frame").classList.remove("reveal");
    $("results").hidden = true;
    $("copy").hidden = true;
    $("sync-wrap").hidden = true;
    $("log").textContent = "";
    setSteps(null);
  }

  const ORDER = ["content", "sitemap", "titles", "linking"];
  function setSteps(active, allDone) {
    const i = ORDER.indexOf(active);
    document.querySelectorAll("#steps li").forEach((li) => {
      const j = ORDER.indexOf(li.dataset.step);
      li.classList.toggle("done", allDone || (i >= 0 && j < i));
      li.classList.toggle("active", !allDone && j === i);
    });
  }

  function stepOf(job) {
    if (job.status === "queued") return null;
    const s = (job.stage || "").toLowerCase();
    if (job.status === "preparing") return s.includes("sitemap") ? "sitemap" : "content";
    if (job.status === "before_ready") return "titles";
    if (job.status === "linking") return s.includes("titles") ? "titles" : "linking";
    return "linking";
  }

  async function poll() {
    if (!state.jobId) return;
    let job;
    try {
      job = await api(`/api/jobs/${state.jobId}`);
    } catch (e) {
      return showError("Lost contact with the server", e.message);
    }
    render(job);
    if (job.status !== "done" && job.status !== "error") state.timer = setTimeout(poll, 1500);
  }

  function render(job) {
    $("stage").textContent = job.stage || "";
    $("log").textContent = (job.log || []).join("\n");

    if (job.post) {
      $("post-title").textContent = job.post.title;
      $("post-url").textContent = job.post.url;
      $("post-url").href = job.post.url;
    }
    if (job.before_html !== undefined && !state.shownBefore) {
      state.shownBefore = true;
      $("before-wait").hidden = true;
      $("before-frame").srcdoc = frameDoc(job.before_html);
      $("before-frame").hidden = false;
      const n = (job.original_links || []).length;
      $("before-sub").textContent = n
        ? `The article with its ${n} internal link${n === 1 ? "" : "s"} removed`
        : "The article (it had no internal links to remove)";
    }

    if (job.status === "error") return showError("The refresh stopped", job.error);
    setSteps(stepOf(job), job.status === "done");
    if (job.status === "done") showAfter(job);
  }

  function showError(title, msg) {
    $("progress").hidden = true;
    const box = $("error-box");
    box.innerHTML = "";
    const t = document.createElement("strong");
    t.textContent = title;
    const m = document.createElement("span");
    m.textContent = msg || "Something went wrong.";
    box.append(t, m);
    box.hidden = false;
    $("after-sub").textContent = "No changes were made";
  }

  // ---- the two panes scroll together (same position, as a share of each post's height)
  let syncing = false;
  function linkScroll(from, to) {
    const src = from.contentWindow, dst = to.contentWindow;
    if (!src || !dst) return;
    src.addEventListener("scroll", () => {
      if (!$("sync").checked || syncing) return;
      syncing = true;
      const a = src.document.documentElement, b = dst.document.documentElement;
      const share = a.scrollTop / Math.max(1, a.scrollHeight - a.clientHeight);
      dst.scrollTo(0, share * (b.scrollHeight - b.clientHeight));
      requestAnimationFrame(() => (syncing = false));
    });
  }
  function onBothLoaded() {
    const bf = $("before-frame"), af = $("after-frame");
    linkScroll(bf, af);
    linkScroll(af, bf);
    $("sync-wrap").hidden = false;
  }

  // ---- click a link in the list -> show it in the After pane
  function revealLink(e) {
    const doc = $("after-frame").contentDocument;
    if (!doc) return;
    const target = Array.from(doc.querySelectorAll("a[title='Added by the refresh']"))
      .find((a) => a.textContent.trim() === (e.anchor || "").trim() && (!e.url || a.getAttribute("href") === e.url));
    if (!target) return;
    target.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
    target.style.outline = "3px solid #2D5BD8";
    target.style.outlineOffset = "2px";
    setTimeout(() => { target.style.outline = ""; }, 1600);
    if (window.innerWidth <= 860) $("after-frame").scrollIntoView({ behavior: "smooth" });
  }

  function showAfter(job) {
    state.cleanHtml = job.after_html_clean || "";
    $("progress").hidden = true;
    const f = $("after-frame");
    f.onload = onBothLoaded;
    f.srcdoc = frameDoc(job.after_html);
    f.hidden = false;
    f.classList.add("reveal");
    const s = job.summary || {};
    $("after-sub").textContent = `The article with ${s.links_added} new internal link${s.links_added === 1 ? "" : "s"}, highlighted in green`;
    $("copy").hidden = false;
    renderSummary(job);
    renderEdits(job.edits || []);
    $("results").hidden = false;
  }

  function stat(value, label, cls) {
    const d = document.createElement("div");
    d.className = "stat" + (cls ? " " + cls : "");
    const b = document.createElement("b");
    b.textContent = value;
    const sp = document.createElement("span");
    sp.textContent = label;
    d.append(b, sp);
    return d;
  }

  function renderSummary(job) {
    const s = job.summary || {};
    const box = $("summary");
    box.innerHTML = "";
    const review = (job.edits || []).filter((e) => e.needs_review).length;
    box.append(
      stat(s.links_added, "links added"),
      stat(`${s.same_pages_relinked} of ${s.original_pages}`, "pages the original post linked, linked again"),
      stat(s.new_pages, "other pages linked"),
    );
    if (review) box.append(stat(review, "reworded links to review", "review"));
    box.append(
      stat(`${(job.inventory_size || 0).toLocaleString()}`, "pages on the site considered"),
      stat(s.mock ? "demo" : `$${Number(s.jev_cost).toFixed(3)}`, s.mock ? "no charge" : "Jev cost"),
      stat(`${s.seconds}s`, "time taken"),
    );
  }

  function renderEdits(edits) {
    $("edits-summary").textContent = `Every link that was added (${edits.length})`;
    const ol = $("edits-list");
    ol.innerHTML = "";
    for (const e of edits) {
      const li = document.createElement("li");
      li.tabIndex = 0;
      li.addEventListener("click", (ev) => { if (ev.target.tagName !== "A") revealLink(e); });
      li.addEventListener("keydown", (ev) => { if (ev.key === "Enter") revealLink(e); });
      const a = document.createElement("span");
      a.className = "edit-anchor";
      a.textContent = e.anchor;
      li.append(a);
      if (e.needs_review) {
        const t = document.createElement("span");
        t.className = "tag tag-review";
        t.textContent = "reworded, review";
        li.append(t);
      }
      if (e.page_type && e.page_type !== "blog") {
        const t = document.createElement("span");
        t.className = "tag tag-type";
        t.textContent = e.page_type.replace("_", " ");
        li.append(t);
      }
      const to = document.createElement("div");
      to.className = "edit-to";
      to.append("links to ");
      const link = document.createElement("a");
      link.href = e.url;
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = e.page_title || e.url;
      to.append(link);
      if (e.was) to.append(` (was the plain text "${e.was}")`);
      li.append(to);
      if (e.reason) {
        const why = document.createElement("div");
        why.className = "edit-why";
        why.textContent = e.reason;
        li.append(why);
      }
      ol.append(li);
    }
  }
})();

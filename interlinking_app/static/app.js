// Internal link refresh - front end. Talks only to this app's own server;
// the API keys live on the server, never in the browser.
//
// Screen 2, top to bottom:
//   1  the site's topical map now, and with the post placed in it, plus the post's cluster
//      (hub + spokes) and what happened to each page
//   2  the post before (no internal links) and after, links coloured by route:
//      blue = cluster link, green = paragraph match (keyword or intent)
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const state = { input: null, needsPassword: false, timer: null, jobId: null, cleanHtml: "", shownBefore: false,
                  drawnBefore: false, drawnAfter: false, zoomed: true, before: null, after: null };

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

  // Lazy-loading plugins (WP Rocket, Elementor, a3, ...) leave a blank placeholder in src and keep the
  // real picture in data-lazy-src / data-src (and the noscript copy is stripped with the page's chrome),
  // so the panes showed empty boxes. Only the preview is fixed: the HTML you copy stays as it was.
  const LAZY = [["data-lazy-src", "src"], ["data-src", "src"], ["data-original", "src"],
                ["data-lazy-srcset", "srcset"], ["data-srcset", "srcset"],
                ["data-lazy-sizes", "sizes"], ["data-sizes", "sizes"]];
  function showImages(body) {
    try {
      const doc = new DOMParser().parseFromString(`<body>${body}</body>`, "text/html");
      doc.querySelectorAll("img, source").forEach((im) => {
        for (const [from, to] of LAZY) {
          const v = im.getAttribute(from);
          if (v && !(to === "sizes" && v === "auto")) im.setAttribute(to, v);
        }
        const src = im.getAttribute("src") || "";
        if (src.startsWith("data:image/svg") && !im.getAttribute("srcset")) im.removeAttribute("src");
        im.removeAttribute("loading");
      });
      return doc.body.innerHTML;
    } catch (_) {
      return body;
    }
  }

  function frameDoc(body, pageUrl) {
    let base = "";
    try { base = pageUrl ? new URL(pageUrl).href : ""; } catch (_) { base = ""; }
    body = showImages(body || "");
    return `<!doctype html><html><head><meta charset="utf-8"><base target="_blank"${base ? ` href="${base.replace(/"/g, "&quot;")}"` : ""}>
      <link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap" rel="stylesheet">
      <style>${ARTICLE_CSS}</style></head><body>${body}</body></html>`;
  }

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function headers() {
    const h = { "Content-Type": "application/json" };
    if (state.needsPassword) h["X-App-Password"] = $("password").value;
    return h;
  }

  // The server may be on Render's free plan: it falls asleep when idle (requests fail for up
  // to a minute while it wakes) and restarts now and then. Requests that fail because the
  // server is unreachable or busy are retried for a while; onWait says so on the screen.
  const TRANSIENT = new Set([0, 408, 425, 429, 500, 502, 503, 504]);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function api(path, opts = {}, { retryFor = 120000, onWait = null } = {}) {
    const start = Date.now();
    let wait = 1500;
    for (;;) {
      let res = null, data = {};
      try {
        res = await fetch(path, { ...opts, headers: headers() });
        data = await res.json().catch(() => ({}));
      } catch (_) { res = null; }
      if (res && res.ok) { if (onWait) onWait(false); return data; }
      const status = res ? res.status : 0;
      if (!TRANSIENT.has(status) || Date.now() - start > retryFor) {
        if (onWait) onWait(false);
        const err = new Error(status === 0 ? "Can't reach the server - check your connection and try again."
          : TRANSIENT.has(status) ? "The server isn't answering right now - try again in a minute."
          : data.detail || `The server answered ${status}.`);
        err.status = status;
        throw err;
      }
      if (onWait) onWait(true);
      await sleep(wait);
      wait = Math.min(wait * 1.5, 8000);
    }
  }
  const wakeNote = (on) => { $("wake-note").hidden = !on; };
  const newId = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random()).replace(/-/g, "").slice(0, 24);

  const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------------------------------------------------------------- start
  api("/api/config", {}, { onWait: wakeNote }).then((cfg) => {
    state.needsPassword = cfg.needs_password;
    $("pw-field").hidden = !cfg.needs_password;
    $("mock-note").hidden = !cfg.mock;
    try {
      const saved = sessionStorage.getItem("ilr-pw"); if (saved) $("password").value = saved;
      const dom = sessionStorage.getItem("ilr-domain"); if (dom) $("domain").value = dom;
    } catch (_) {}
  }).catch(() => {});

  $("form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const html = $("html").value.trim();
    const domain = $("domain").value.trim();
    const err = $("form-error");
    err.hidden = true;
    const fail = (msg, field) => { err.textContent = msg; err.hidden = false; $(field).focus(); };
    if (!html) return fail("Paste the post's HTML first.", "html");
    if (!domain) return fail("Enter the domain of the site the post is published on, like example.com.", "domain");
    $("go").disabled = true;
    try {
      try {
        if (state.needsPassword) sessionStorage.setItem("ilr-pw", $("password").value);
        sessionStorage.setItem("ilr-domain", domain);
      } catch (_) {}
      // client_id: if the request is retried after a dropped connection, the server returns
      // the job it already started instead of starting a second one
      state.input = { html, domain, page_url: $("page_url").value, sitemap_url: $("sitemap_url").value };
      await submit();
    } catch (e) {
      err.textContent = e.message;
      err.hidden = false;
    } finally {
      $("go").disabled = false;
    }
  });

  async function submit() {
    const job = await api("/api/jobs", { method: "POST", body: JSON.stringify({ ...state.input, client_id: newId() }) },
                          { onWait: wakeNote });
    state.jobId = job.id;
    showCompare();
    poll();
  }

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

  $("zoom-toggle").addEventListener("click", () => {
    state.zoomed = !state.zoomed;
    if (state.after) zoomAfter(state.after);
  });

  // ---------------------------------------------------------------- screen 2
  function showCompare() {
    $("screen-input").hidden = true;
    $("screen-compare").hidden = false;
    Object.assign(state, { shownBefore: false, drawnBefore: false, drawnAfter: false, zoomed: true, before: null, after: null,
                           shownAfter: false, inboundShown: false });
    $("inbound").hidden = true;
    $("inbound-grid").hidden = true;
    $("inbound-more").hidden = true;
    $("inbound-detail").innerHTML = '<p class="hint">Pick a post on the left to see exactly where the new post\'s link goes in it.</p>';
    $("post-title").textContent = "Reading your post…";
    $("post-url").textContent = "";
    $("map-sub").textContent = "Reading the site…";
    $("progress").hidden = false;
    $("error-box").hidden = true;
    $("maps").hidden = true;
    $("map-after-wait").hidden = false;
    $("zoom-toggle").hidden = true;
    $("map-after-sub").textContent = "Placing the post…";
    $("cluster").hidden = true;
    $("scroll-cue").hidden = true;
    $("before-sub").textContent = "Finding the article…";
    $("before-wait").hidden = false;
    $("before-frame").hidden = true;
    $("after-sub").textContent = "Linking, please wait";
    $("after-wait").hidden = false;
    $("after-wait-text").textContent = "Waiting for the map";
    $("after-frame").hidden = true;
    $("after-frame").classList.remove("reveal");
    $("results").hidden = true;
    $("copy").hidden = true;
    $("sync-wrap").hidden = true;
    $("log").textContent = "";
    d3.select("#map-before").selectAll("*").remove();
    d3.select("#map-after").selectAll("*").remove();
    setSteps(null);
    window.scrollTo(0, 0);
  }

  const ORDER = ["content", "sitemap", "titles", "map", "linking"];
  function setSteps(active, allDone) {
    const i = ORDER.indexOf(active);
    document.querySelectorAll("#steps li").forEach((li) => {
      const j = ORDER.indexOf(li.dataset.step);
      li.classList.toggle("done", allDone || (i >= 0 && j < i));
      li.classList.toggle("active", !allDone && j === i);
    });
  }

  function stepOf(job) {
    const s = (job.stage || "").toLowerCase();
    switch (job.status) {
      case "queued": return null;
      case "preparing": return s.includes("sitemap") ? "sitemap" : "content";
      case "before_ready": return "titles";
      case "mapping": return "map";
      case "map_ready": return "linking";
      case "linking": return s.includes("titles") ? "titles" : "linking";
      default: return "linking";
    }
  }

  async function poll() {
    if (!state.jobId) return;
    const id = state.jobId;
    let job;
    try {
      job = await api(`/api/jobs/${id}`, {}, {
        retryFor: 180000,
        onWait: (on) => { if (on) $("stage").textContent = "Reconnecting to the server…"; },
      });
    } catch (e) {
      if (id !== state.jobId) return;
      if (e.status === 404) {
        return showError("The server restarted, so this refresh was lost",
          "The server restarted (an update, or it ran out of memory on a very big site). Your input is kept - press Try again.", true);
      }
      return showError("Lost contact with the server", e.message, true);
    }
    if (id !== state.jobId) return;
    render(job);
    const inboundBusy = job.inbound && job.inbound.status === "running";
    if ((job.status !== "done" && job.status !== "error") || inboundBusy) state.timer = setTimeout(poll, 1500);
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
      $("before-frame").srcdoc = frameDoc(job.before_html, job.post && job.post.url);
      $("before-frame").hidden = false;
      const n = (job.original_links || []).length;
      $("before-sub").textContent = job.editor_links_kept
        ? (n ? `The article as published, with the editor's ${n} internal link${n === 1 ? "" : "s"} (grey underline)`
             : "The article as published (it has no internal links yet)")
        : (n ? `The article with its ${n} internal link${n === 1 ? "" : "s"} removed`
             : "The article (it had no internal links to remove)");
    }
    if (job.map_before && !state.drawnBefore) {
      state.drawnBefore = true;
      $("maps").hidden = false;
      const mb = state.before = job.map_before;
      $("map-before-sub").textContent = `${mb.broad.length} broad topics · ${mb.topics.length} subtopics · ${mb.pages.toLocaleString()} pages`;
      $("map-sub").textContent = "The site's topics as they are now. Placing your post…";
      $("after-wait-text").textContent = "Linking the post to its cluster, then paragraph by paragraph";
      drawMap($("map-before"), mb, null);
    }
    if (job.map_after && !state.drawnAfter) {
      state.drawnAfter = true;
      state.after = job.map_after;
      $("map-after-wait").hidden = true;
      zoomAfter(job.map_after);
      describePlacement(job.map_after);
      if (job.cluster) renderCluster(job.cluster, job.map_after);
    }

    if (job.status === "error") return showError("The refresh stopped", job.error);
    setSteps(stepOf(job), job.status === "done");
    if (job.status === "done" && !state.shownAfter) {
      state.shownAfter = true;
      showAfter(job);
    }
    if (job.status === "done" && job.inbound) renderInbound(job.inbound);
  }

  // ---------------------------------------------------------------- part 3: inbound
  function renderInbound(ib) {
    $("inbound").hidden = false;
    const busy = ib.status === "running";
    $("inbound-wait").hidden = !busy;
    if (busy) { $("inbound-sub").textContent = ib.note || "Finding older posts that should link to this one…"; return; }
    if (state.inboundShown) return;
    state.inboundShown = true;
    const src = ib.sources || [];
    const linked = src.filter((s) => s.status === "linked").length;
    $("inbound-sub").textContent = ib.status !== "done" ? (ib.note || "")
      : src.length ? `${linked} of ${src.length} older posts now link to this one` +
        (ib.seconds ? ` (${ib.seconds}s` + (ib.jev_cost ? `, Jev $${Number(ib.jev_cost).toFixed(3)}` : "") + ")" : "") +
        `. ${ib.note || ""}`
      : `No older posts to suggest: ${ib.note || "none are closely related"}.`;
    $("inbound-grid").hidden = !src.length;
    const ul = $("inbound-list");
    ul.innerHTML = "";
    src.forEach((s, i) => {
      const li = el("li", s.status === "linked" ? "c-inlinked" : "c-missed");
      li.tabIndex = 0;
      const top = el("div", "c-top");
      top.append(el("span", "c-state", s.status === "linked" ? "Linked" : "Not linked"));
      top.append(el("span", "tag tag-type", `#${i + 1}`));
      top.append(el("span", "c-title", s.title || s.url), el("span", "c-fit", `related ${Math.round((s.fit || 0) * 100)}%`));
      li.append(top, el("div", "c-detail", s.status === "linked" ? `"${s.anchor}" - ${s.how}` : (s.why || "")));
      const pick = () => {
        showInbound(s, li);
        if (window.innerWidth < 960) $("inbound-detail").scrollIntoView({ behavior: "smooth", block: "start" });
      };
      li.addEventListener("click", pick);
      li.addEventListener("keydown", (ev) => { if (ev.key === "Enter") pick(); });
      ul.append(li);
      if (i === 0) showInbound(s, li);
    });
    const more = ib.considered || [];
    $("inbound-more").hidden = !more.length;
    $("inbound-more-summary").textContent = `${more.length} more related post${more.length === 1 ? "" : "s"}, not suggested`;
    const cu = $("inbound-considered");
    cu.innerHTML = "";
    for (const c of more) {
      const li = el("li", "c-skipped");
      const top = el("div", "c-top");
      const a = el("a", "c-title", c.title || c.url);
      a.href = c.url; a.target = "_blank"; a.rel = "noopener";
      top.append(el("span", "tag tag-type", c.kind), a, el("span", "c-fit", `related ${Math.round((c.fit || 0) * 100)}%`));
      li.append(top);
      cu.append(li);
    }
  }

  function showInbound(s, li) {
    document.querySelectorAll("#inbound-list li").forEach((x) => x.classList.remove("selected"));
    li.classList.add("selected");
    const box = $("inbound-detail");
    box.innerHTML = "";
    box.append(el("h3", "", s.title || s.url));
    const u = el("a", "d-url", s.url);
    u.href = s.url; u.target = "_blank"; u.rel = "noopener";
    box.append(u);
    if (s.status !== "linked") {
      box.append(el("p", "d-how", `Not linked: ${s.why || "no paragraph could carry the link"}.`));
      return;
    }
    const how = el("p", "d-how");
    how.append(el("strong", "", `"${s.anchor}"`), ` - ${s.how}.`);
    if (s.needs_review) how.append(el("span", "tag tag-review", "review"));
    box.append(how);
    if (s.paragraph_after) {
      const pair = el("div", "d-pair");
      const b = el("div"); b.append(el("b", "", "Before"), document.createTextNode(s.paragraph_before || ""));
      const a = el("div"); a.append(el("b", "", "After"));
      const span = el("span"); span.innerHTML = s.paragraph_after;     // our own highlighted HTML from the server
      span.querySelectorAll("a").forEach((x) => { x.target = "_blank"; x.rel = "noopener"; });
      a.append(span);
      pair.append(b, a);
      box.append(pair);
    }
    const act = el("div", "d-actions");
    const copy = el("button", "ghost", "Copy this post's updated HTML");
    copy.type = "button";
    copy.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(s.after_html_clean || ""); copy.textContent = "Copied"; }
      catch (_) { copy.textContent = "Copy failed - select it in the preview"; }
      setTimeout(() => (copy.textContent = "Copy this post's updated HTML"), 1800);
    });
    act.append(copy);
    box.append(act);
    const f = el("iframe");
    f.title = `${s.title} with the new link`;
    f.setAttribute("sandbox", "allow-same-origin allow-popups allow-popups-to-escape-sandbox");
    f.onload = () => {
      const a = f.contentDocument && f.contentDocument.querySelector('a[title="The new post\'s link"]');
      if (a) a.scrollIntoView({ block: "center" });
    };
    f.srcdoc = frameDoc(s.after_html || "", s.url);
    box.append(f);
  }

  function showError(title, msg, canRetry) {
    $("progress").hidden = true;
    const box = $("error-box");
    box.innerHTML = "";
    box.append(el("strong", "", title), el("span", "", msg || "Something went wrong."));
    if (canRetry && state.input) {
      const b = el("button", "primary retry", "Try again");
      b.type = "button";
      b.addEventListener("click", async () => {
        b.disabled = true;
        try { await submit(); } catch (e) { b.disabled = false; showError("Couldn't start it again", e.message, true); }
      });
      box.append(b);
    }
    box.hidden = false;
    $("after-sub").textContent = "No changes were made";
    $("after-wait").hidden = true;
  }

  // ---------------------------------------------------------------- the maps
  // broad topics get soft tints; the post's subtopic is solid blue, a new subtopic dashed amber
  const TINTS = ["#E7ECF7", "#E9F3EC", "#F6EEE2", "#EFE9F6", "#E5F1F4", "#F5E8EC", "#EEF0E2", "#E9E9EE"];
  const SUB_FILL = ["#C9D5F0", "#C6E2CF", "#EBD5B5", "#D7CBEA", "#BFDDE5", "#E9C8D2", "#D9DDB8", "#D2D3DD"];

  function packed(view, W, H, only) {
    const children = view.broad.map((b, bi) => ({
      name: b, bi,
      children: view.topics.map((t, i) => ({ t, i, value: Math.max(1, t.n) })).filter((x) => x.t.broad === bi)
        .concat(view.broad_only[bi] ? [{ unassigned: true, bi, value: view.broad_only[bi] }] : []),
    })).filter((b) => b.children.length && (only === undefined || only === null || b.bi === only));
    return d3.pack().size([W, H]).padding((d) => (d.depth === 0 ? 10 : 2.5))(
      d3.hierarchy({ children }).sum((d) => d.value || 0).sort((a, b) => b.value - a.value));
  }

  // focus: draw only that broad topic (the zoomed view keeps labels at a readable size)
  function drawMap(svgEl, view, post, focus) {
    const svg = d3.select(svgEl);
    svg.selectAll("*").remove();
    const box = svgEl.getBoundingClientRect();
    const W = Math.max(300, box.width), H = Math.max(300, box.height);
    svg.attr("viewBox", [0, 0, W, H]);
    const root = packed(view, W, H, focus);
    svgEl._root = root;
    svgEl._size = [W, H];
    const subs = new Set(post ? post.subs : []);
    const broads = new Set(post ? post.broads : []);
    const g = svg.append("g").attr("class", "zoomable");
    const bg = g.selectAll("g.broad").data(root.children).join("g").attr("class", "broad");
    bg.append("circle").attr("class", (d) => "broad-c" + (post && broads.has(d.data.bi) ? " home" : ""))
      .attr("cx", (d) => d.x).attr("cy", (d) => d.y).attr("r", (d) => d.r)
      .attr("fill", (d) => TINTS[d.data.bi % TINTS.length]);
    const sg = g.selectAll("g.sub").data(root.leaves()).join("g")
      .attr("class", (d) => "sub" + (post && !broads.has(d.parent.data.bi) ? " faded" : ""));
    sg.append("circle")
      .attr("class", (d) => "sub-c" + (d.data.unassigned ? " unassigned" : "") +
        (post && !d.data.unassigned && subs.has(d.data.i) ? " home" : "") +
        (!d.data.unassigned && d.data.t.new ? " new" : ""))
      .attr("cx", (d) => d.x).attr("cy", (d) => d.y).attr("r", (d) => d.r)
      .attr("fill", (d) => (d.data.unassigned ? "#fff" : SUB_FILL[d.data.t.broad % SUB_FILL.length]))
      .append("title").text((d) => d.data.unassigned
        ? `${view.broad[d.data.bi]}: ${d.data.value} pages with no subtopic`
        : `${d.data.t.name} - ${d.data.t.n} page${d.data.t.n === 1 ? "" : "s"}${d.data.t.about ? "\n" + d.data.t.about : ""}`);
    sg.append("text").attr("class", (d) => "sub-l" + (post && !d.data.unassigned && subs.has(d.data.i) ? " on-dark" : ""))
      .attr("text-anchor", "middle")
      .each(function (d) { wrapLabel(d3.select(this), d.data.unassigned ? "no subtopic" : (d.data.t.new ? "NEW · " : "") + d.data.t.name, d); });
    g.selectAll("text.broad-l").data(focus === undefined || focus === null ? root.children : []).join("text").attr("class", "broad-l")
      .attr("text-anchor", "middle").attr("x", (d) => d.x)
      .attr("y", (d) => d.y - d.r + Math.max(12, Math.min(20, d.r / 6)) + 3)
      .attr("font-size", (d) => Math.max(10, Math.min(18, d.r / 6)))
      .attr("fill", "#1C2B45").attr("stroke", (d) => TINTS[d.data.bi % TINTS.length])
      .text((d) => d.data.name);
    // the post itself: a marker in each of its subtopics (or its broad topic's "no subtopic" bubble)
    if (post && post.in_map) {
      const homes = root.leaves().filter((d) => (!d.data.unassigned && subs.has(d.data.i)) ||
        (d.data.unassigned && !post.subs.length && broads.has(d.data.bi)));
      const mk = g.selectAll("g.post-mk").data(homes).join("g").attr("class", "post-mk");
      mk.append("circle").attr("cx", (d) => d.x).attr("cy", (d) => d.y - d.r + Math.max(4, d.r * 0.16))
        .attr("r", (d) => Math.max(3.5, Math.min(8, d.r * 0.09)));
    }
  }

  function wrapLabel(text, label, d) {
    text.selectAll("*").remove();
    if (d.r < 15) return;
    const size = Math.max(7.5, Math.min(13, d.r / 4.2));
    const maxChars = Math.max(6, Math.floor((d.r * 1.7) / (size * 0.55)));
    const lines = [];
    let cur = "";
    for (const w of label.split(/\s+/)) {
      if ((cur + " " + w).trim().length > maxChars && cur) { lines.push(cur); cur = w; } else cur = (cur + " " + w).trim();
    }
    if (cur) lines.push(cur);
    const maxLines = Math.max(1, Math.floor((d.r * 1.4) / (size * 1.15)));
    const shown = lines.slice(0, maxLines);
    if (lines.length > maxLines) shown[shown.length - 1] = shown[shown.length - 1].replace(/.{0,2}$/, "…");
    text.attr("font-size", size);
    shown.forEach((ln, k) => text.append("tspan").attr("x", d.x)
      .attr("y", d.y + (k - (shown.length - 1) / 2) * size * 1.15 + size * 0.35).text(ln));
  }

  // the "with your post" map opens on the post's broad topic alone; the button shows the whole map
  function zoomAfter(view) {
    const post = view.post || {};
    const home = (post.broads || [])[0];
    const many = view.broad.length > 1;
    const focus = state.zoomed && home !== undefined && many ? home : null;
    drawMap($("map-after"), view, post, focus);
    $("zoom-toggle").hidden = home === undefined || !many;
    $("zoom-toggle").textContent = focus !== null ? "Show the whole map" : `Zoom to ${view.broad[home] || "your post"}`;
  }

  function describePlacement(view) {
    const p = view.post || {};
    const names = (p.subs || []).map((i) => view.topics[i].name);
    const broad = (p.broads || []).map((b) => view.broad[b]).join(", ");
    let txt;
    if (!p.in_map) txt = "Your post fits no topic on this site yet.";
    else if (!names.length) txt = `In ${broad}, but in no subtopic.`;
    else txt = `${broad} › ${names.join(", ")}`;
    $("map-after-sub").textContent = txt;
    const extra = p.new_subtopics && p.new_subtopics.length
      ? ` Nothing fitted it, so a new subtopic was made: ${p.new_subtopics.join(", ")}.` : "";
    $("map-sub").textContent = !p.in_map ? "Your post fits no topic on this site yet - only paragraph matches apply."
      : p.was_in_map ? `Your post is already in the map: ${txt}.${extra}`
      : `Your post was placed in the map: ${txt}.${extra}`;
  }

  // ---------------------------------------------------------------- the cluster
  function renderCluster(cl, view) {
    const pages = cl.pages || [];
    const subs = ((view.post || {}).subs || []).map((i) => view.topics[i].name);
    $("cluster").hidden = false;
    if (!pages.length) {
      $("cluster-h").textContent = "Your post's cluster";
      const note = cl.note || "the post's subtopic has no other pages yet";
      $("cluster-sub").textContent = "No cluster links: " + note.replace(/^the post/, "your post") + ".";
      $("cluster-list").innerHTML = "";
      $("cluster-more").hidden = true;
      return;
    }
    $("cluster-h").textContent = `Your post's cluster: ${subs.join(", ")}`;
    const hub = pages.find((p) => p.kind === "hub");
    const linked = pages.filter((p) => p.state === "linked").length;
    $("cluster-sub").textContent =
      (cl.role === "hub" ? "Your post is the hub of this cluster, so it links out to every page of its subtopic. "
        : hub ? `Your post is a spoke; the hub is "${hub.title}". ` : "Your post is a spoke; the cluster has no intro page. ") +
      `Aimed for: every page of the subtopic, then closely related pages of the broad topic. ` +
      `${pages.length} page${pages.length === 1 ? "" : "s"} listed, ${linked} now linked.`;
    const main = pages.filter((p) => p.state !== "skipped");
    const rest = pages.filter((p) => p.state === "skipped");
    const fill = (ul, list) => {
      ul.innerHTML = "";
      for (const p of list) {
        const li = el("li", "c-" + p.state);
        const top = el("div", "c-top");
        top.append(el("span", "c-state", { linked: "Linked", missed: "Not linked", skipped: "Skipped" }[p.state]));
        if (p.kind === "hub") top.append(el("span", "tag tag-hub", "hub"));
        if (p.kind === "broad") top.append(el("span", "tag tag-type", "other subtopic"));
        const a = el("a", "c-title", p.title || p.url);
        a.href = p.url; a.target = "_blank"; a.rel = "noopener";
        top.append(a, el("span", "c-fit", `related ${Math.round((p.fit || 0) * 100)}%`));
        li.append(top, el("div", "c-detail", p.detail));
        if (p.state === "linked") {
          li.tabIndex = 0;
          li.classList.add("clickable");
          const go = () => revealLink({ url: p.url });
          li.addEventListener("click", (ev) => { if (ev.target.tagName !== "A") go(); });
          li.addEventListener("keydown", (ev) => { if (ev.key === "Enter") go(); });
        }
        ul.append(li);
      }
    };
    fill($("cluster-list"), main);
    $("cluster-more").hidden = !rest.length;
    $("cluster-more-summary").textContent = `${rest.length} other page${rest.length === 1 ? "" : "s"} in the cluster, not linked`;
    fill($("cluster-skipped"), rest);
  }

  // ---------------------------------------------------------------- before / after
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
    linkScroll($("before-frame"), $("after-frame"));
    linkScroll($("after-frame"), $("before-frame"));
    $("sync-wrap").hidden = false;
  }

  // click a link in a list -> show it in the After pane
  function revealLink(e) {
    $("after-frame").scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: "start" });
    const doc = $("after-frame").contentDocument;
    if (!doc) return;
    const target = Array.from(doc.querySelectorAll("a[title]"))
      .find((a) => (!e.anchor || a.textContent.trim() === e.anchor.trim()) && (!e.url || a.getAttribute("href") === e.url));
    if (!target) return;
    target.scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: "center" });
    target.style.outline = "3px solid #2D5BD8";
    target.style.outlineOffset = "2px";
    setTimeout(() => { target.style.outline = ""; }, 1600);
  }

  function showAfter(job) {
    state.cleanHtml = job.after_html_clean || "";
    $("progress").hidden = true;
    $("after-wait").hidden = true;
    const f = $("after-frame");
    f.onload = onBothLoaded;
    f.srcdoc = frameDoc(job.after_html, job.post && job.post.url);
    f.hidden = false;
    f.classList.add("reveal");
    const s = job.summary || {};
    $("after-sub").textContent = `${s.cluster_links} cluster link${s.cluster_links === 1 ? "" : "s"} (blue) and ` +
      `${s.paragraph_links} paragraph match${s.paragraph_links === 1 ? "" : "es"} (green) added` +
      (job.editor_links_kept && s.original_links
        ? `, the editor's ${s.original_links - (s.editor_repointed || 0)} kept (grey)` +
          (s.editor_repointed ? `, ${s.editor_repointed} repointed (amber)` : "")
        : "");
    $("copy").hidden = false;
    $("scroll-cue").hidden = false;
    renderSummary(job);
    if ((job.notes || []).length) $("summary").append(el("p", "run-note", job.notes.join(" ")));
    const edits = job.edits || [];
    renderEdits($("edits-cluster"), $("edits-cluster-summary"), "Cluster links", edits.filter((e) => e.route === "cluster"));
    renderEdits($("edits-para"), $("edits-para-summary"), "Paragraph matches", edits.filter((e) => e.route === "paragraph"));
    const rep = edits.filter((e) => e.route === "repointed");
    $("edits-repoint-group").hidden = !rep.length;
    renderEdits($("edits-repoint"), $("edits-repoint-summary"), "Editor links repointed", rep);
    $("results").hidden = false;
  }

  function stat(value, label, cls) {
    const d = el("div", "stat" + (cls ? " " + cls : ""));
    d.append(el("b", "", String(value)), el("span", "", label));
    return d;
  }

  function renderSummary(job) {
    const s = job.summary || {};
    const box = $("summary");
    box.innerHTML = "";
    const review = (job.edits || []).filter((e) => e.needs_review).length;
    box.append(stat(s.cluster_links, "cluster links", "cl"), stat(s.paragraph_links, "paragraph matches", "pm"));
    if (review) box.append(stat(review, "reworded links to review", "review"));
    box.append(
      job.editor_links_kept
        ? stat(s.original_links || 0, "editor's links kept as published")
        : stat(`${s.same_pages_relinked} of ${s.original_pages}`, "pages the original post linked, linked again"),
      stat((job.inventory_size || 0).toLocaleString(), "pages on the site considered"),
      stat(s.mock ? "demo" : `$${Number(s.jev_cost).toFixed(3)}`, s.mock ? "no charge" : "Jev cost"),
      stat(`${s.seconds}s`, "time taken"),
    );
  }

  function renderEdits(ol, summary, label, edits) {
    const sw = summary.querySelector("i");
    summary.textContent = ` ${label} (${edits.length})`;
    if (sw) summary.prepend(sw);
    ol.innerHTML = "";
    if (!edits.length) {
      ol.append(el("li", "empty", "None in this run."));
      return;
    }
    for (const e of edits) {
      const li = el("li");
      li.tabIndex = 0;
      li.addEventListener("click", (ev) => { if (ev.target.tagName !== "A") revealLink(e); });
      li.addEventListener("keydown", (ev) => { if (ev.key === "Enter") revealLink(e); });
      li.append(el("span", "edit-anchor " + ({ cluster: "is-cluster", repointed: "is-repoint" }[e.route] || "is-para"), e.anchor));
      if (e.needs_review) li.append(el("span", "tag tag-review", e.route === "repointed" ? "review" : "reworded, review"));
      if (e.page_type && e.page_type !== "blog") li.append(el("span", "tag tag-type", e.page_type.replace("_", " ")));
      const to = el("div", "edit-to");
      to.append("links to ");
      const link = el("a", "", e.page_title || e.url);
      link.href = e.url; link.target = "_blank"; link.rel = "noopener";
      to.append(link);
      if (e.was) to.append(` (was the plain text "${e.was}")`);
      if (e.was_url) {
        to.append(" (the editor linked ");
        const w = el("a", "", e.was_url);
        w.href = e.was_url; w.target = "_blank"; w.rel = "noopener";
        to.append(w, ")");
      }
      li.append(to, el("div", "edit-how", e.how || ""));
      ol.append(li);
    }
  }

  // redraw the maps at the new size
  window.addEventListener("resize", debounce(() => {
    if (state.before) drawMap($("map-before"), state.before, null);
    if (state.after) zoomAfter(state.after);
  }, 300));
  function debounce(f, ms) { let t; return () => { clearTimeout(t); t = setTimeout(f, ms); }; }
})();

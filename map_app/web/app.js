// Topic map for any site. Talks only to /api/maps (proxied by Netlify to the Python server).
// Map page entry: [title, url, typeLabel, [broadIdx], [subIdx]].
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const COLORS = { post: "#2D5BD8", section: "#8A63D2", para: "#E08A1E", none: "#E3E8EF" };
  const S = {
    needsPassword: false, map: null, host: null, post: null, pageIdx: null,
    t: 1, levels: { post: true, section: true, paragraph: true }, lens: null, selected: null, q: "", tab: "summary",
    scored: new Set(), timers: {},
  };
  let siteIdx = null;
  let zoom, gRoot, svg, root;

  // ------------------------------------------------------------- api
  function headers() {
    const h = { "Content-Type": "application/json" };
    if (S.needsPassword) h["X-App-Password"] = $("password").value || sessionGet("tm-pw") || "";
    return h;
  }
  function sessionGet(k) { try { return sessionStorage.getItem(k); } catch (_) { return null; } }
  function sessionSet(k, v) { try { sessionStorage.setItem(k, v); } catch (_) {} }
  // The server is on Render's free plan: it falls asleep when idle (the first requests fail
  // for up to a minute while it wakes) and restarts now and then. So requests that fail
  // because the server is unreachable or busy are retried for a while instead of giving up.
  const TRANSIENT = new Set([0, 408, 425, 429, 500, 502, 503, 504]);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  function wakeNote(on) {
    const n = $("wake-note");
    if (n) n.hidden = !on;
  }
  async function api(path, opts = {}, retryFor = 120000) {
    const start = Date.now();
    let wait = 1500;
    for (;;) {
      let res = null, data = {};
      try {
        res = await fetch(path, { ...opts, headers: headers() });
        data = await res.json().catch(() => ({}));
      } catch (_) { res = null; }
      if (res && res.ok) { wakeNote(false); return data; }
      const status = res ? res.status : 0;
      if (!TRANSIENT.has(status) || Date.now() - start > retryFor) {
        wakeNote(false);
        const err = new Error(status === 0 ? "Can't reach the server - check your connection and try again."
          : TRANSIENT.has(status) ? "The server isn't answering right now - try again in a minute."
          : data.detail || `The server answered ${status}.`);
        err.status = status;
        throw err;
      }
      wakeNote(true);
      await sleep(wait);
      wait = Math.min(wait * 1.5, 8000);
    }
  }
  function poll(jobId, onUpdate) {
    return new Promise((resolve, reject) => {
      const tick = async () => {
        let job;
        try { job = await api(`/api/maps/jobs/${jobId}`); } catch (e) {
          if (e.status === 404) e.message = "The server restarted while working on this, so the job was lost " +
            "(the free server restarts when it's been idle or updated). Start it again - nothing else is needed.";
          return reject(e);
        }
        onUpdate(job);
        if (job.status === "done") return resolve(job);
        if (job.status === "error") return reject(new Error(job.error || "The job stopped."));
        S.timers[jobId] = setTimeout(tick, 1500);
      };
      tick();
    });
  }

  // ------------------------------------------------------------- screens
  function show(screen) {
    ["home", "build", "map"].forEach((s) => ($("screen-" + s).hidden = s !== screen));
    window.scrollTo(0, 0);
  }

  async function goHome() {
    show("home");
    if (location.hash) history.replaceState(null, "", location.pathname);
    try {
      const data = await api("/api/maps");
      $("mock-note").hidden = !data.mock;
      const ul = $("maps");
      ul.innerHTML = "";
      data.maps.forEach((m) => {
        const li = el("li");
        const a = el("a");
        a.href = "#" + m.host;
        const b = el("b", "", m.host);
        a.append(b, el("span", "muted", `${m.pages.toLocaleString()} pages · ${m.broad} topics, ${m.topics} subtopics · ${m.scored} pages scored · ${m.created}`));
        li.append(a);
        ul.append(li);
      });
      $("maps-section").hidden = !data.maps.length;
    } catch (e) {
      if (/password/i.test(e.message)) { $("pw-field").hidden = false; }
    }
  }

  $("form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const err = $("form-error");
    err.hidden = true;
    const site = $("site").value.trim();
    if (!site) { err.textContent = "Enter a website, like example.com."; err.hidden = false; return; }
    if (S.needsPassword) sessionSet("tm-pw", $("password").value);
    $("go").disabled = true;
    try {
      const r = await api("/api/maps", { method: "POST", body: JSON.stringify({ site, sitemap_url: $("sitemap").value.trim() }) });
      if (r.ready) { location.hash = r.host; return; }
      buildScreen(r.host, r.job);
    } catch (e) {
      err.textContent = e.message;
      err.hidden = false;
    } finally {
      $("go").disabled = false;
    }
  });
  $("build-back").addEventListener("click", goHome);
  $("home").addEventListener("click", () => { location.hash = ""; goHome(); });

  const STEPS = ["sitemap", "titles", "naming", "sorting"];
  function buildScreen(host, jobId) {
    show("build");
    $("build-title").textContent = `Mapping ${host}…`;
    $("build-error").hidden = true;
    $("log").textContent = "";
    setSteps(null);
    poll(jobId, (job) => {
      $("stage").textContent = job.stage || "";
      $("log").textContent = (job.log || []).join("\n");
      setSteps(job.status === "done" ? "done" : job.step);
    }).then(() => { location.hash = host; })
      .catch((e) => {
        const box = $("build-error");
        box.innerHTML = "";
        box.append(el("strong", "", "The map couldn't be built"), el("span", "", e.message));
        box.hidden = false;
      });
  }
  function setSteps(step) {
    const i = step === "done" ? STEPS.length : STEPS.indexOf(step);
    document.querySelectorAll("#steps li").forEach((li) => {
      const j = STEPS.indexOf(li.dataset.step);
      li.classList.toggle("done", i >= 0 && j < i);
      li.classList.toggle("active", j === i);
    });
  }

  // ------------------------------------------------------------- routing
  window.addEventListener("hashchange", route);
  async function route() {
    const h = decodeURIComponent(location.hash.slice(1));
    if (!h) return goHome();
    const [host, pid] = h.split("/");
    if (S.host !== host || !S.map) {
      try {
        S.map = await api(`/api/maps/${encodeURIComponent(host)}`);
      } catch (e) {
        if (/password/i.test(e.message)) { $("pw-field").hidden = false; }
        goHome();
        let msg = e.message;
        if (e.status === 404) {        // saved maps are wiped when the free server restarts
          $("site").value = host;
          msg = `There's no map for ${host} on the server right now - maps are cleared when the free server ` +
                "restarts. Press \"Build the map\" to make it again (a few minutes).";
        }
        $("form-error").textContent = msg;
        $("form-error").hidden = false;
        return;
      }
      S.host = host;
      openMap();
    }
    if (pid) {
      const idx = S.map.ids.indexOf(pid);
      if (idx >= 0 && idx !== S.pageIdx) selectPage(idx, false);
    } else if (S.pageIdx !== null) {
      S.pageIdx = null; S.post = null; S.lens = null; refresh(); renderPages();
    }
  }

  // ------------------------------------------------------------- map screen
  function openMap() {
    show("map");
    const m = S.map;
    S.scored = new Set(m.scored || []);
    S.post = null; S.pageIdx = null; S.lens = null; S.selected = null;
    $("site-name").textContent = m.host;
    const sorted = m.pages.filter((p) => p[4].length).length;
    $("site-sub").textContent = `${m.pages.length.toLocaleString()} pages · ${m.broad.length} broad topics, ${m.topics.length} subtopics · ` +
      `${sorted.toLocaleString()} pages in a subtopic · built ${m.created}` + (m.cost && m.cost.jev ? ` · Jev $${m.cost.jev.toFixed(2)}` : "");
    const subPages = m.topics.map(() => []);
    const broadOnly = m.broad.map(() => []);
    const noTopic = [];
    m.pages.forEach((p, i) => {
      p[4].forEach((s) => subPages[s] && subPages[s].push(i));
      if (!p[4].length) (p[3].length ? broadOnly[p[3][0]].push(i) : noTopic.push(i));
    });
    siteIdx = { subPages, broadOnly, noTopic };
    const types = [...new Set(m.pages.map((p) => p[2] || "blog post"))].sort();
    const sel = $("ptype");
    sel.innerHTML = "";
    [["", "All page types"], ...types.map((t) => [t, t])].forEach(([v, l]) => { const o = el("option", "", l); o.value = v; sel.append(o); });
    sel.value = types.includes("blog post") ? "blog post" : "";
    renderPages();
    drawMap();
    refresh();
  }

  $("pq").addEventListener("input", () => renderPages());
  $("ptype").addEventListener("change", () => renderPages());
  $("t").addEventListener("input", (e) => { S.t = Number(e.target.value); refresh(); });
  document.querySelectorAll("[data-level]").forEach((c) =>
    c.addEventListener("change", () => { S.levels[c.dataset.level] = c.checked; refresh(); }));
  $("q").addEventListener("input", (e) => { S.q = e.target.value.trim().toLowerCase(); paintMap(); });
  $("reset").addEventListener("click", () => zoomTo(root));
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  window.addEventListener("resize", debounce(() => { if (S.map && !$("screen-map").hidden) drawMap(); }, 200));
  function debounce(f, ms) { let t; return () => { clearTimeout(t); t = setTimeout(f, ms); }; }

  function setTab(tab) {
    S.tab = tab;
    document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
    ["summary", "topic", "paras"].forEach((t) => ($("tab-" + t).hidden = t !== tab));
  }

  // ---- left: every page on the site
  function renderPages(limit = 300) {
    const m = S.map;
    const q = $("pq").value.trim().toLowerCase();
    const type = $("ptype").value;
    const ids = [];
    m.pages.forEach((p, i) => {
      if (type && (p[2] || "blog post") !== type) return;
      if (q && !(p[0].toLowerCase().includes(q) || p[1].toLowerCase().includes(q))) return;
      ids.push(i);
    });
    ids.sort((a, b) => (S.scored.has(m.ids[b]) ? 1 : 0) - (S.scored.has(m.ids[a]) ? 1 : 0));
    $("pcount").textContent = `${ids.length.toLocaleString()} page${ids.length === 1 ? "" : "s"}` +
      (S.scored.size ? ` · ${S.scored.size} scored (green dot)` : "");
    const ul = $("plist");
    ul.innerHTML = "";
    ids.slice(0, limit).forEach((i) => {
      const p = m.pages[i];
      const li = el("li");
      li.tabIndex = 0;
      if (i === S.pageIdx) li.classList.add("active");
      if (S.scored.has(m.ids[i])) li.append(el("span", "scored"));
      li.append(p[0]);
      if (p[2]) li.append(el("span", "ptype", p[2]));
      li.title = p[1];
      li.addEventListener("click", () => { location.hash = `${S.host}/${m.ids[i]}`; });
      li.addEventListener("keydown", (ev) => { if (ev.key === "Enter") location.hash = `${S.host}/${m.ids[i]}`; });
      ul.append(li);
    });
    if (ids.length > limit) {
      const more = el("button", "more", `Show all ${ids.length.toLocaleString()}`);
      more.addEventListener("click", () => renderPages(ids.length));
      ul.append(more);
    }
  }

  async function selectPage(idx, push = true) {
    S.pageIdx = idx;
    S.post = null;
    S.lens = null;
    if (push) location.hash = `${S.host}/${S.map.ids[idx]}`;
    renderPages();
    setTab("summary");
    const pid = S.map.ids[idx];
    if (S.scored.has(pid)) {
      renderSummary();
      try {
        S.post = await api(`/api/maps/${encodeURIComponent(S.host)}/pages/${pid}`);
      } catch (e) { S.post = null; }
    }
    refresh();
  }

  async function scorePage(rescore) {
    const idx = S.pageIdx;
    const p = S.map.pages[idx];
    const box = $("score-progress");
    if (box) box.textContent = "Starting…";
    $("score-btn") && ($("score-btn").disabled = true);
    try {
      const r = await api(`/api/maps/${encodeURIComponent(S.host)}/pages`, { method: "POST", body: JSON.stringify({ url: p[1], rescore: !!rescore }) });
      if (!r.ready) {
        await poll(r.job, (job) => { const b = $("score-progress"); if (b && S.pageIdx === idx) b.textContent = job.stage; });
      }
      S.scored.add(r.page_id);
      if (S.pageIdx === idx) {
        S.post = await api(`/api/maps/${encodeURIComponent(S.host)}/pages/${r.page_id}`);
        renderPages();
        refresh();
      }
    } catch (e) {
      const b = $("score-progress");
      if (b) { b.textContent = e.message; b.style.color = "var(--bad)"; }
      $("score-btn") && ($("score-btn").disabled = false);
    }
  }

  // ------------------------------------------------------------- matching
  const over = (obj, t) => { const out = new Set(); for (const k in obj || {}) if (obj[k] >= t) out.add(Number(k)); return out; };
  function matches() {
    const p = S.post;
    if (!p) return null;
    return { postS: over(p.post.s, S.t), postB: over(p.post.b, S.t),
             secS: p.sections.map((s) => over(s.s, S.t)), paraS: p.paras.map((x) => over(x.s, S.t)) };
  }
  function levelOf(i, M) {
    if (!M) return "none";
    const L = S.levels;
    if (S.lens !== null) {
      const para = S.post.paras[S.lens];
      if (L.post && M.postS.has(i)) return "post";
      if (L.section && M.secS[para.sec] && M.secS[para.sec].has(i)) return "section";
      if (L.paragraph && M.paraS[S.lens].has(i)) return "para";
      return "none";
    }
    if (L.post && M.postS.has(i)) return "post";
    if (L.section && M.secS.some((s) => s.has(i))) return "section";
    if (L.paragraph && M.paraS.some((s) => s.has(i))) return "para";
    return "none";
  }
  function linkHits(link, M) {
    const pg = link.page === null || link.page === undefined ? null : S.map.pages[link.page];
    const subs = pg ? pg[4] : [], broads = pg ? pg[3] : [];
    const has = (set) => !!set && subs.some((s) => set.has(s));
    const h = {
      post: has(M.postS), post_broad: broads.some((b) => M.postB.has(b)),
      section: link.sec !== null && link.sec !== undefined && has(M.secS[link.sec]),
      paragraph: link.para !== null && link.para !== undefined && has(M.paraS[link.para]),
      no_topic: !subs.length && !broads.length,
    };
    const L = S.levels;
    h.any = (L.post && (h.post || h.post_broad)) || (L.section && h.section) || (L.paragraph && h.paragraph);
    h.narrow_only = (h.section || h.paragraph) && !h.post;
    return h;
  }

  // ------------------------------------------------------------- map drawing
  function drawMap() {
    const m = S.map;
    svg = d3.select("#map");
    svg.selectAll("*").remove();
    const box = $("map").getBoundingClientRect();
    const W = Math.max(320, box.width), H = Math.max(420, box.height);
    svg.attr("viewBox", [0, 0, W, H]);
    const children = m.broad.map((b, bi) => ({
      name: b, bi,
      children: m.topics.map((t, i) => ({ t, i, value: Math.max(1, siteIdx.subPages[i].length) }))
        .filter((x) => x.t.broad === bi)
        .concat(siteIdx.broadOnly[bi].length ? [{ unassigned: true, bi, value: siteIdx.broadOnly[bi].length,
                                                  name: `${siteIdx.broadOnly[bi].length} pages with no subtopic` }] : []),
    })).filter((b) => b.children.length);
    root = d3.pack().size([W, H]).padding((d) => (d.depth === 0 ? 14 : 3))(
      d3.hierarchy({ children }).sum((d) => d.value || 0).sort((a, b) => b.value - a.value));
    gRoot = svg.append("g");
    const broads = gRoot.selectAll("g.broad").data(root.children).join("g").attr("class", "broad");
    broads.append("circle").attr("class", "broad-c").attr("cx", (d) => d.x).attr("cy", (d) => d.y).attr("r", (d) => d.r)
      .on("click", (ev, d) => { ev.stopPropagation(); zoomTo(d); });
    const subs = gRoot.selectAll("g.sub").data(root.leaves()).join("g").attr("class", "sub");
    subs.append("circle").attr("class", (d) => "sub-c" + (d.data.unassigned ? " unassigned" : ""))
      .attr("cx", (d) => d.x).attr("cy", (d) => d.y).attr("r", (d) => d.r)
      .on("click", (ev, d) => { ev.stopPropagation(); if (!d.data.unassigned) selectTopic(d.data.i); else showUnassigned(d.data.bi); })
      .on("mousemove", (ev, d) => showTip(ev, d))
      .on("mouseleave", () => ($("tip").hidden = true));
    subs.append("text").attr("class", "sub-l").attr("text-anchor", "middle")
      .each(function (d) { wrapLabel(d3.select(this), d.data.unassigned ? "no subtopic" : d.data.t.name, d); });
    subs.append("g").attr("class", "mk");
    gRoot.selectAll("text.broad-l").data(root.children).join("text").attr("class", "broad-l")
      .attr("text-anchor", "middle").attr("x", (d) => d.x)
      .attr("y", (d) => d.y - d.r + Math.max(13, Math.min(22, d.r / 6)) + 4)
      .attr("font-size", (d) => Math.max(11, Math.min(20, d.r / 6)))
      .text((d) => d.data.name);
    zoom = d3.zoom().scaleExtent([0.6, 14]).on("zoom", (ev) => gRoot.attr("transform", ev.transform));
    svg.call(zoom).on("click", () => zoomTo(root));
    paintMap();
  }
  function wrapLabel(text, label, d) {
    text.selectAll("*").remove();
    if (d.r < 16) return;
    const size = Math.max(8, Math.min(13, d.r / 4.2));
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
  function zoomTo(d) {
    if (!svg || !d) return;
    const box = svg.attr("viewBox").split(",").map(Number);
    const W = box[2], H = box[3];
    const k = d === root ? 1 : Math.min(14, Math.min(W, H) / (d.r * 2.15));
    const t = d === root ? d3.zoomIdentity : d3.zoomIdentity.translate(W / 2 - d.x * k, H / 2 - d.y * k).scale(k);
    svg.transition().duration(550).call(zoom.transform, t);
  }
  function paintMap() {
    if (!gRoot) return;
    const m = S.map;
    const M = matches();
    const ed = S.post ? countLinks(S.post.links) : {};
    const q = S.q;
    const qHit = (i) => !q || (m.topics[i].name + " " + m.topics[i].about).toLowerCase().includes(q) ||
      siteIdx.subPages[i].some((p) => m.pages[p][0].toLowerCase().includes(q));
    gRoot.selectAll("g.sub").each(function (d) {
      const g = d3.select(this);
      const c = g.select("circle");
      if (d.data.unassigned) { g.classed("dim", !!q); return; }
      const lvl = levelOf(d.data.i, M);
      c.attr("fill", COLORS[lvl]).classed("selected", S.selected === d.data.i);
      g.select("text").classed("on-dark", lvl === "post" || lvl === "section");
      g.classed("dim", !!q && !qHit(d.data.i));
      c.classed("hit-c", !!q && qHit(d.data.i));
      const n = ed[d.data.i] || 0;
      const mk = g.select("g.mk");
      mk.selectAll("*").remove();
      if (n) {
        const r = Math.max(6, Math.min(11, d.r / 3.2));
        const cx = d.x + d.r * 0.68, cy = d.y - d.r * 0.68;
        mk.append("circle").attr("cx", cx).attr("cy", cy).attr("r", r);
        mk.append("text").attr("x", cx).attr("y", cy + r * 0.38).attr("text-anchor", "middle").attr("font-size", r * 1.1).text(n);
      }
    });
    gRoot.selectAll("circle.broad-c").classed("matched", (d) => !!M && S.levels.post && M.postB.has(d.data.bi));
    const lens = $("lens");
    if (S.lens !== null && S.post) {
      const p = S.post.paras[S.lens];
      lens.hidden = false;
      $("map-hint").hidden = true;
      lens.innerHTML = "";
      lens.append(`Candidate topics for one paragraph: "${p.text.slice(0, 80)}${p.text.length > 80 ? "…" : ""}"`);
      const b = el("button", "", "show whole page");
      b.addEventListener("click", () => { S.lens = null; refresh(); });
      lens.append(b);
    } else {
      lens.hidden = true;
      $("map-hint").hidden = false;
    }
  }
  function countLinks(links) {
    const out = {};
    (links || []).forEach((l) => {
      if (l.page === null || l.page === undefined) return;
      if (S.lens !== null && l.para !== S.lens) return;
      S.map.pages[l.page][4].forEach((s) => (out[s] = (out[s] || 0) + 1));
    });
    return out;
  }
  function showTip(ev, d) {
    const tip = $("tip");
    const m = S.map;
    tip.innerHTML = "";
    if (d.data.unassigned) {
      tip.append(el("b", "", m.broad[d.data.bi]), el("span", "", d.data.name));
    } else {
      const t = d.data.t, i = d.data.i;
      tip.append(el("b", "", t.name), el("div", "", `${siteIdx.subPages[i].length} pages · ${m.broad[t.broad]}`));
      if (S.post) {
        const best = (arr) => Math.max(0, ...arr.map((x) => (x.s && x.s[i]) || 0));
        tip.append(el("span", "", `whole page ${(S.post.post.s[i] || 0).toFixed(1)} · best section ${best(S.post.sections).toFixed(1)} · best paragraph ${best(S.post.paras).toFixed(1)}`));
      }
    }
    const wrap = $("map").getBoundingClientRect();
    tip.style.left = Math.min(ev.clientX - wrap.left + 14, wrap.width - 290) + "px";
    tip.style.top = ev.clientY - wrap.top + 60 + "px";
    tip.hidden = false;
  }

  // ------------------------------------------------------------- right panel
  function refresh() {
    $("t-val").textContent = S.t.toFixed(2).replace(/0$/, "");
    paintMap();
    renderSummary();
    renderParas();
    if (S.selected !== null) renderTopic(S.selected); else renderTopicEmpty();
  }
  function bar(label, n, total, cls) {
    const row = el("div", "bar");
    row.append(el("span", "", label));
    const tr = el("div", "track");
    const f = el("div", "fill" + (cls ? " " + cls : ""));
    f.style.width = (total ? (100 * n) / total : 0) + "%";
    tr.append(f);
    row.append(tr, el("b", "", `${n} · ${total ? Math.round((100 * n) / total) : 0}%`));
    return row;
  }
  function pageLink(i) {
    const pg = S.map.pages[i];
    const a = el("a", "", pg[0]);
    a.href = pg[1]; a.target = "_blank"; a.rel = "noopener";
    return a;
  }

  function renderSummary() {
    const box = $("tab-summary");
    box.innerHTML = "";
    const m = S.map;
    if (S.pageIdx === null) {
      box.append(el("h2", "", "Pick a page"));
      box.append(el("p", "muted", "Choose any page on the left. Jev rates every topic against the whole page, each section and each paragraph, and the map shows which topics it covers and where its current internal links point."));
      box.append(noTopicList());
      return;
    }
    const pg = m.pages[S.pageIdx];
    box.append(el("h2", "", pg[0]));
    const a = el("a", "muted", pg[1]); a.href = pg[1]; a.target = "_blank"; a.rel = "noopener"; box.append(a);
    const sub = el("div", "chips");
    pg[4].forEach((s) => sub.append(topicChip(s)));
    if (pg[4].length) { box.append(el("h3", "", "This page sits in")); box.append(sub); }

    if (!S.post) {
      const sb = el("div", "score-box");
      const scored = S.scored.has(m.ids[S.pageIdx]);
      sb.append(el("p", "", scored ? "Loading the saved scores…" :
        "Not scored yet. Jev reads the page once and rates every topic against it. This takes up to a minute and costs a few cents; the result is saved."));
      if (!scored) {
        const b = el("button", "primary", "Score this page");
        b.id = "score-btn";
        b.addEventListener("click", () => scorePage(false));
        sb.append(b);
      }
      const pr = el("p", "progress-line"); pr.id = "score-progress";
      sb.append(pr);
      box.append(sb);
      return;
    }
    const p = S.post, M = matches();
    const g = (p.links || []).map((l) => ({ l, h: linkHits(l, M) }));
    const n = g.length;
    const c = (k) => g.filter((x) => x.h[k]).length;
    box.append(el("h3", "", `Its ${n} current internal links: where their pages' topics were matched`));
    if (!n) box.append(el("p", "muted", "The article has no links to other pages on this site."));
    else {
      box.append(bar("Whole page (subtopic)", c("post"), n, "post"));
      box.append(bar("Whole page (broad topic)", c("post_broad"), n, "post"));
      box.append(bar("Its section", c("section"), n, "section"));
      box.append(bar("Its paragraph", c("paragraph"), n, "para"));
      box.append(bar("Any level (checked)", c("any"), n));
      box.append(bar("Only section/paragraph", c("narrow_only"), n));
      const co = el("div", "callout");
      co.textContent = `${c("any")} of ${n} links go to a page inside a matched topic; ${c("narrow_only")} only through a section or paragraph. ${c("no_topic")} go to a page with no topic.`;
      box.append(co);
    }
    const cand = candidates(M);
    box.append(el("h3", "", "Candidate pages per paragraph"));
    const kv = el("div", "kv");
    kv.append(el("span", "", "Average"), el("b", "", cand.avg.toFixed(0)), el("span", "", "Largest"), el("b", "", String(cand.max)));
    box.append(kv);
    box.append(el("p", "muted", "Pages in the topics matched by the whole page, the paragraph's section or the paragraph itself."));
    const miss = g.filter((x) => !x.h.any);
    if (n) {
      box.append(el("h3", "", `Links outside every matched topic (${miss.length})`));
      if (!miss.length) box.append(el("p", "muted", "None at this cut-off."));
      const ul = el("ul", "plain");
      miss.forEach(({ l }) => {
        const li = el("li");
        li.append(el("span", "anchor", l.anchor), " → ");
        if (l.page !== null && l.page !== undefined) {
          li.append(pageLink(l.page));
          const chips = el("div", "chips");
          const pp = m.pages[l.page];
          pp[4].forEach((s) => chips.append(topicChip(s)));
          if (!pp[4].length) chips.append(el("span", "muted", pp[3].length ? `only in broad topic ${m.broad[pp[3][0]]}` : "page has no topic"));
          li.append(chips);
        }
        ul.append(li);
      });
      box.append(ul);
    }
    const foot = el("p", "muted", `Scored ${p.scored} in ${p.seconds}s` + (p.cost && !p.cost.mock ? ` · Jev $${p.cost.jev.toFixed(3)}` : "") + ". ");
    const re = el("button", "more", "Score again");
    re.addEventListener("click", () => { S.post = null; refresh(); scorePage(true); });
    foot.append(re);
    box.append(foot);
  }
  function candidates(M) {
    const L = S.levels;
    let sum = 0, max = 0;
    S.post.paras.forEach((p, pi) => {
      const set = new Set();
      if (L.post) M.postS.forEach((s) => set.add(s));
      if (L.section && M.secS[p.sec]) M.secS[p.sec].forEach((s) => set.add(s));
      if (L.paragraph) M.paraS[pi].forEach((s) => set.add(s));
      const pages = new Set();
      set.forEach((s) => siteIdx.subPages[s].forEach((x) => pages.add(x)));
      sum += pages.size;
      max = Math.max(max, pages.size);
    });
    return { avg: S.post.paras.length ? sum / S.post.paras.length : 0, max };
  }
  function noTopicList() {
    const wrap = el("div");
    const n = siteIdx.noTopic.length;
    wrap.append(el("h3", "", `Pages with no topic (${n.toLocaleString()})`));
    if (!n) { wrap.append(el("p", "muted", "Every page has a topic.")); return wrap; }
    wrap.append(el("p", "muted", "Company, legal or login pages are left out on purpose, and some pages fit no topic."));
    wrap.append(pageList(siteIdx.noTopic, 15));
    return wrap;
  }
  function topicChip(s, level) {
    const b = el("button", "chip" + (level ? " " + level : ""), S.map.topics[s].name);
    b.title = S.map.broad[S.map.topics[s].broad];
    b.addEventListener("click", () => selectTopic(s));
    return b;
  }
  function pageList(ids, limit, marks) {
    const ul = el("ul", "plain");
    const render = (n) => {
      ul.innerHTML = "";
      ids.slice(0, n).forEach((i) => {
        const pg = S.map.pages[i];
        const li = el("li");
        li.append(pageLink(i));
        if (pg[2]) li.append(" ", el("span", "muted", `(${pg[2]})`));
        if (marks && marks[i]) li.append(" ", marks[i]);
        const open = el("button", "more", "open");
        open.addEventListener("click", () => { location.hash = `${S.host}/${S.map.ids[i]}`; });
        li.append(" ", open);
        ul.append(li);
      });
      if (ids.length > n) {
        const more = el("button", "more", `Show all ${ids.length.toLocaleString()}`);
        more.addEventListener("click", () => render(ids.length));
        ul.append(more);
      }
    };
    render(limit);
    return ul;
  }
  function renderTopicEmpty() {
    const box = $("tab-topic");
    box.innerHTML = "";
    box.append(el("p", "empty", "Click a subtopic on the map to see its pages and where the page matched it."));
  }
  function selectTopic(i) { S.selected = i; renderTopic(i); setTab("topic"); paintMap(); }
  function renderTopic(i) {
    const box = $("tab-topic");
    box.innerHTML = "";
    const m = S.map, t = m.topics[i];
    box.append(el("p", "muted", m.broad[t.broad]));
    box.append(el("h2", "", t.name));
    if (t.about) box.append(el("p", "", t.about));
    if (t.not_for) box.append(el("p", "muted", "Not for: " + t.not_for));
    const marks = {};
    if (S.post) {
      const p = S.post;
      box.append(el("h3", "", "How much this page discusses it (0–3)"));
      const kv = el("div", "kv");
      kv.append(el("span", "", "Whole page"), el("b", "", (p.post.s[i] || 0).toFixed(1)));
      box.append(kv);
      const secs = p.sections.map((s, si) => [si, (s.s && s.s[i]) || 0]).filter((x) => x[1] >= S.t).sort((a, b) => b[1] - a[1]);
      box.append(el("p", "muted", secs.length ? `Matched in ${secs.length} section${secs.length > 1 ? "s" : ""}:` : "No section reaches the cut-off."));
      const ul = el("ul", "plain");
      secs.slice(0, 8).forEach(([si, v]) => { const li = el("li"); li.append(p.sections[si].h, " ", el("span", "score", v.toFixed(1))); ul.append(li); });
      box.append(ul);
      const paras = p.paras.map((x, pi) => [pi, (x.s && x.s[i]) || 0]).filter((x) => x[1] >= S.t).sort((a, b) => b[1] - a[1]);
      box.append(el("p", "muted", paras.length ? `Matched in ${paras.length} paragraph${paras.length > 1 ? "s" : ""} (click one to see its candidates):` : "No paragraph reaches the cut-off."));
      const ul2 = el("ul", "plain");
      paras.slice(0, 8).forEach(([pi, v]) => {
        const li = el("li", "para-item");
        li.append(p.paras[pi].text.slice(0, 140) + (p.paras[pi].text.length > 140 ? "…" : ""), " ", el("span", "score", v.toFixed(1)));
        li.addEventListener("click", () => { S.lens = pi; refresh(); });
        ul2.append(li);
      });
      box.append(ul2);
      (p.links || []).forEach((l) => { if (l.page !== null && l.page !== undefined) marks[l.page] = el("span", "mark-ed", `★ linked: "${l.anchor}"`); });
    }
    const ids = siteIdx.subPages[i];
    box.append(el("h3", "", `Pages in this subtopic (${ids.length})`));
    box.append(pageList(ids.slice().sort((a, b) => (marks[b] ? 1 : 0) - (marks[a] ? 1 : 0)), 40, marks));
  }
  function showUnassigned(bi) {
    const box = $("tab-topic");
    box.innerHTML = "";
    box.append(el("p", "muted", S.map.broad[bi]));
    box.append(el("h2", "", "Pages with no subtopic"));
    box.append(el("p", "muted", "Jev put these pages in this broad topic but none of its subtopics fit them well."));
    box.append(pageList(siteIdx.broadOnly[bi], 40));
    setTab("topic");
  }
  function renderParas() {
    const box = $("tab-paras");
    box.innerHTML = "";
    if (!S.post) { box.append(el("p", "empty", "Score a page to see its paragraphs here.")); return; }
    const p = S.post, M = matches();
    box.append(el("p", "muted", "Each paragraph with the subtopics Jev matched in it. Click one to colour the map with only its candidate topics."));
    const linksBy = {};
    (p.links || []).forEach((l) => { if (l.para !== null && l.para !== undefined) (linksBy[l.para] = linksBy[l.para] || []).push(l); });
    let lastSec = -1;
    const ul = el("ul", "plain");
    p.paras.forEach((x, pi) => {
      if (x.sec !== lastSec) { lastSec = x.sec; ul.append(el("li", "sec-head", p.sections[x.sec] ? p.sections[x.sec].h : "")); }
      const li = el("li", "para-item" + (S.lens === pi ? " active" : ""));
      li.append(x.text.slice(0, 160) + (x.text.length > 160 ? "…" : ""));
      const chips = el("div", "chips");
      [...M.paraS[pi]].sort((a, b) => (x.s[b] || 0) - (x.s[a] || 0)).slice(0, 6).forEach((s) => chips.append(topicChip(s, "para")));
      (linksBy[pi] || []).forEach((l) => chips.append(el("span", "chip", `★ ${l.anchor}`)));
      if (chips.childNodes.length) li.append(chips);
      li.addEventListener("click", (ev) => { if (ev.target.tagName !== "BUTTON") { S.lens = pi; refresh(); } });
      ul.append(li);
    });
    box.append(ul);
  }

  // ------------------------------------------------------------- start
  api("/api/config").then((cfg) => {
    S.needsPassword = cfg.needs_password;
    $("pw-field").hidden = !cfg.needs_password;
    const saved = sessionGet("tm-pw");
    if (saved) $("password").value = saved;
  }).catch(() => {}).finally(route);
})();

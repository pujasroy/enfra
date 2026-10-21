// Topic map viewer. Reads window.TOPIC_DATA (data.js, built by build_topic_map.py).
// Page entry: [title, url, typeLabel, [broadIdx], [subIdx]].
(function () {
  "use strict";
  const D = window.TOPIC_DATA;
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const COLORS = { post: "#2D5BD8", section: "#8A63D2", para: "#E08A1E", none: "#E3E8EF" };
  const LEVEL_NAME = { post: "whole post", section: "a section", para: "a paragraph" };

  const S = {
    site: null, post: null, t: 1, levels: { post: true, section: true, paragraph: true },
    lens: null, selected: null, q: "", tab: "summary",
  };
  let siteIdx = null;   // precomputed per site
  let zoom, gRoot, svg, root, view;

  // ------------------------------------------------------------- setup
  if (!D) {
    document.body.innerHTML = "<p style='padding:40px'>data.js is missing. Run <code>python build_topic_map.py</code> first.</p>";
    return;
  }
  $("cost").textContent = `${Object.keys(D.sites).length} sites · ${D.posts.length} test posts · ${D.cost}`;
  const siteNames = Object.keys(D.sites);
  const nav = $("sites");
  siteNames.forEach((name) => {
    const b = el("button");
    b.append(name, el("small", "", `${D.sites[name].pages.length.toLocaleString()} pages`));
    b.addEventListener("click", () => setSite(name));
    b.dataset.site = name;
    nav.append(b);
  });
  $("post").addEventListener("change", (e) => setPost(e.target.value));
  $("t").addEventListener("input", (e) => { S.t = Number(e.target.value); refresh(); });
  document.querySelectorAll("[data-level]").forEach((c) =>
    c.addEventListener("change", () => { S.levels[c.dataset.level] = c.checked; refresh(); }));
  $("q").addEventListener("input", (e) => { S.q = e.target.value.trim().toLowerCase(); paintMap(); });
  $("reset").addEventListener("click", () => zoomTo(root));
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  window.addEventListener("resize", debounce(() => drawMap(), 200));

  function debounce(f, ms) { let t; return () => { clearTimeout(t); t = setTimeout(f, ms); }; }

  function setTab(tab) {
    S.tab = tab;
    document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
    ["summary", "topic", "paras"].forEach((t) => ($("tab-" + t).hidden = t !== tab));
  }

  function setSite(name) {
    S.site = name;
    S.lens = null;
    S.selected = null;
    document.querySelectorAll(".sites button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.site === name)));
    const site = D.sites[name];
    const subPages = site.topics.map(() => []);
    const broadOnly = site.broad.map(() => []);
    const noTopic = [];
    site.pages.forEach((p, i) => {
      p[4].forEach((s) => subPages[s] && subPages[s].push(i));
      if (!p[4].length) (p[3].length ? broadOnly[p[3][0]].push(i) : noTopic.push(i));
    });
    siteIdx = { subPages, broadOnly, noTopic };
    const sel = $("post");
    sel.innerHTML = "";
    const none = el("option", "", "No post: just the site's topics");
    none.value = "";
    sel.append(none);
    D.posts.filter((p) => p.site === name).forEach((p) => {
      const o = el("option", "", p.title);
      o.value = p.id;
      sel.append(o);
    });
    const first = D.posts.find((p) => p.site === name);
    sel.value = first ? first.id : "";
    setPost(sel.value, true);
  }

  function setPost(id, skipDraw) {
    S.post = D.posts.find((p) => p.id === id) || null;
    S.lens = null;
    if (!skipDraw) refresh();
    else { drawMap(); refresh(); }
  }

  // ------------------------------------------------------------- matching
  const over = (obj, t) => {
    const out = new Set();
    for (const k in obj || {}) if (obj[k] >= t) out.add(Number(k));
    return out;
  };

  function matches() {
    const p = S.post;
    if (!p) return null;
    const t = S.t;
    return {
      postS: over(p.post.s, t), postB: over(p.post.b, t),
      secS: p.sections.map((s) => over(s.s, t)),
      paraS: p.paras.map((x) => over(x.s, t)),
    };
  }

  // level of a subtopic for the colouring: post > section > para > none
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

  // does a link (page, sec, para) fall inside the matched topics?
  function linkHits(link, M) {
    const site = D.sites[S.site];
    const pg = link.page === null || link.page === undefined ? null : site.pages[link.page];
    const subs = pg ? pg[4] : [], broads = pg ? pg[3] : [];
    const has = (set) => !!set && subs.some((s) => set.has(s));
    const h = {
      post: has(M.postS),
      post_broad: broads.some((b) => M.postB.has(b)),
      section: link.sec !== null && link.sec !== undefined && has(M.secS[link.sec]),
      paragraph: link.para !== null && link.para !== undefined && has(M.paraS[link.para]),
      no_topic: !subs.length && !broads.length,
    };
    const L = S.levels;
    h.any = (L.post && (h.post || h.post_broad)) || (L.section && h.section) || (L.paragraph && h.paragraph);
    h.narrow_only = (h.section || h.paragraph) && !h.post;
    return h;
  }

  // ------------------------------------------------------------- map
  function drawMap() {
    if (!S.site) return;
    const site = D.sites[S.site];
    svg = d3.select("#map");
    svg.selectAll("*").remove();
    const box = $("map").getBoundingClientRect();
    const W = Math.max(320, box.width), H = Math.max(420, box.height);
    svg.attr("viewBox", [0, 0, W, H]);

    const children = site.broad.map((b, bi) => ({
      name: b, bi,
      children: site.topics.map((t, i) => ({ t, i, value: Math.max(1, siteIdx.subPages[i].length) }))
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

    // broad labels on top
    gRoot.selectAll("text.broad-l").data(root.children).join("text").attr("class", "broad-l")
      .attr("text-anchor", "middle").attr("x", (d) => d.x)
      .attr("y", (d) => d.y - d.r + Math.max(13, Math.min(22, d.r / 6)) + 4)
      .attr("font-size", (d) => Math.max(11, Math.min(20, d.r / 6)))
      .text((d) => d.data.name);

    zoom = d3.zoom().scaleExtent([0.6, 14]).on("zoom", (ev) => gRoot.attr("transform", ev.transform));
    svg.call(zoom).on("click", () => zoomTo(root));
    view = root;
    paintMap();
  }

  function wrapLabel(text, label, d) {
    text.selectAll("*").remove();
    if (d.r < 16) return;
    const size = Math.max(8, Math.min(13, d.r / 4.2));
    const maxChars = Math.max(6, Math.floor((d.r * 1.7) / (size * 0.55)));
    const words = label.split(/\s+/);
    const lines = [];
    let cur = "";
    for (const w of words) {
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
    view = d;
    const box = svg.attr("viewBox").split(",").map(Number);
    const W = box[2], H = box[3];
    const k = d === root ? 1 : Math.min(14, Math.min(W, H) / (d.r * 2.15));
    const tx = W / 2 - d.x * k, ty = H / 2 - d.y * k;
    svg.transition().duration(550).call(zoom.transform, d3.zoomIdentity.translate(d === root ? 0 : tx, d === root ? 0 : ty).scale(k));
  }

  function paintMap() {
    if (!gRoot) return;
    const site = D.sites[S.site];
    const M = matches();
    const ed = S.post ? countLinks(S.post.gold) : {};
    const q = S.q;
    const qHit = (i) => {
      if (!q) return true;
      const t = site.topics[i];
      if ((t.name + " " + t.about).toLowerCase().includes(q)) return true;
      return siteIdx.subPages[i].some((p) => site.pages[p][0].toLowerCase().includes(q));
    };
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
        mk.append("text").attr("x", cx).attr("y", cy + r * 0.38).attr("text-anchor", "middle")
          .attr("font-size", r * 1.1).text(n);
      }
    });
    gRoot.selectAll("circle.broad-c").classed("matched", (d) => !!M && S.levels.post && M.postB.has(d.data.bi));
    // lens banner
    const lens = $("lens");
    if (S.lens !== null && S.post) {
      const p = S.post.paras[S.lens];
      lens.hidden = false;
      $("map-hint").hidden = true;
      lens.innerHTML = "";
      lens.append(`Showing the candidate topics for one paragraph: "${p.text.slice(0, 80)}${p.text.length > 80 ? "…" : ""}"`);
      const b = el("button", "", "show whole post");
      b.addEventListener("click", () => { S.lens = null; refresh(); });
      lens.append(b);
    } else {
      lens.hidden = true;
      $("map-hint").hidden = false;
    }
  }

  // editor links per subtopic (one count per link per subtopic of its page)
  function countLinks(links) {
    const site = D.sites[S.site];
    const out = {};
    links.forEach((l) => {
      if (l.page === null || l.page === undefined) return;
      if (S.lens !== null && l.para !== S.lens) return;
      site.pages[l.page][4].forEach((s) => (out[s] = (out[s] || 0) + 1));
    });
    return out;
  }

  function showTip(ev, d) {
    const tip = $("tip");
    const site = D.sites[S.site];
    tip.innerHTML = "";
    if (d.data.unassigned) {
      tip.append(el("b", "", site.broad[d.data.bi]), el("span", "", d.data.name));
    } else {
      const t = d.data.t, i = d.data.i;
      tip.append(el("b", "", t.name), el("div", "", `${siteIdx.subPages[i].length} pages · ${site.broad[t.broad]}`));
      if (S.post) {
        const p = S.post;
        const best = (arr) => Math.max(0, ...arr.map((x) => (x.s && x.s[i]) || 0));
        tip.append(el("span", "", `whole post ${(p.post.s[i] || 0).toFixed(1)} · best section ${best(p.sections).toFixed(1)} · best paragraph ${best(p.paras).toFixed(1)}`));
      }
    }
    const wrap = $("map").getBoundingClientRect();
    tip.style.left = Math.min(ev.clientX - wrap.left + 14, wrap.width - 290) + "px";
    tip.style.top = ev.clientY - wrap.top + 60 + "px";
    tip.hidden = false;
  }

  // ------------------------------------------------------------- panels
  function refresh() {
    $("t-val").textContent = S.t.toFixed(2).replace(/0$/, "");
    paintMap();
    renderSummary();
    renderParas();
    if (S.selected !== null) renderTopic(S.selected);
    else renderTopicEmpty();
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

  function renderSummary() {
    const box = $("tab-summary");
    box.innerHTML = "";
    const site = D.sites[S.site];
    if (!S.post) {
      box.append(el("h2", "", `${S.site}: ${site.broad.length} broad topics, ${site.topics.length} subtopics`));
      box.append(el("p", "muted", `${site.pages.length.toLocaleString()} pages. ${(site.pages.length - siteIdx.noTopic.length).toLocaleString()} sorted into a broad topic, ${site.pages.filter((p) => p[4].length).length.toLocaleString()} into a subtopic.`));
      box.append(noTopicList());
      return;
    }
    const p = S.post, M = matches();
    const h = el("h2", "", p.title);
    box.append(h);
    if (p.url) { const a = el("a", "muted", p.url); a.href = p.url; a.target = "_blank"; a.rel = "noopener"; box.append(a); }

    // editor links
    const g = p.gold.map((l) => ({ l, h: linkHits(l, M) }));
    const n = g.length;
    const c = (k) => g.filter((x) => x.h[k]).length;
    box.append(el("h3", "", `The editor's ${n} links: where their pages' topics were matched`));
    box.append(bar("Whole post (subtopic)", c("post"), n, "post"));
    box.append(bar("Whole post (broad topic)", c("post_broad"), n, "post"));
    box.append(bar("Its section", c("section"), n, "section"));
    box.append(bar("Its paragraph", c("paragraph"), n, "para"));
    box.append(bar("Any level (checked)", c("any"), n));
    box.append(bar("Only section/paragraph", c("narrow_only"), n));
    const co = el("div", "callout");
    co.textContent = `${c("any")} of ${n} editor links go to a page inside a matched topic. ` +
      `${c("narrow_only")} were found only by a section or paragraph, not by the whole post. ` +
      `${c("no_topic")} go to a page with no topic.`;
    box.append(co);

    // labelled links
    if (p.labels.length) {
      box.append(el("h3", "", `Our links you labelled (${p.labels.length})`));
      const grid = el("div", "grid4");
      grid.append(el("span", "h", ""), el("span", "h", "inside matched topics"), el("span", "h", "outside"));
      ["good", "bad"].forEach((lab) => {
        const rows = p.labels.filter((x) => x.label === lab).map((x) => linkHits(x, M));
        grid.append(el("span", "pill " + lab, lab), el("span", "", String(rows.filter((x) => x.any).length)),
          el("span", "", String(rows.filter((x) => !x.any).length)));
      });
      box.append(grid);
      box.append(el("p", "muted", "If topics kept out bad links, the bad ones would sit mostly in the \"outside\" column."));
    }

    // our engine's links
    if (p.ours.length) {
      const o = p.ours.map((l) => linkHits(l, M));
      box.append(el("h3", "", `Our engine's ${p.ours.length} links (${p.ours_from})`));
      box.append(bar("Inside matched topics", o.filter((x) => x.any).length, o.length));
    }

    // candidates per paragraph
    const cand = candidates(M);
    box.append(el("h3", "", "Candidate pages per paragraph"));
    const kv = el("div", "kv");
    kv.append(el("span", "", "Average"), el("b", "", cand.avg.toFixed(0)), el("span", "", "Largest"), el("b", "", String(cand.max)));
    box.append(kv);
    box.append(el("p", "muted", "Pages in the topics matched by the whole post, the paragraph's section or the paragraph itself."));

    // misses
    const miss = g.filter((x) => !x.h.any);
    box.append(el("h3", "", `Editor links outside every matched topic (${miss.length})`));
    if (!miss.length) box.append(el("p", "muted", "None at this cut-off."));
    const ul = el("ul", "plain");
    miss.forEach(({ l }) => {
      const li = el("li");
      li.append(el("span", "anchor", l.anchor), " → ");
      const pg = l.page !== null && l.page !== undefined ? site.pages[l.page] : null;
      if (pg) {
        const a = el("a", "", pg[0]); a.href = pg[1]; a.target = "_blank"; a.rel = "noopener"; li.append(a);
        const chips = el("div", "chips");
        pg[4].forEach((s) => chips.append(topicChip(s)));
        if (!pg[4].length) chips.append(el("span", "muted", pg[3].length ? `only in broad topic ${site.broad[pg[3][0]]}` : "page has no topic"));
        li.append(chips);
      }
      ul.append(li);
    });
    box.append(ul);
    box.append(noTopicList());
  }

  function candidates(M) {
    const site = D.sites[S.site];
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
    const site = D.sites[S.site];
    const wrap = el("div");
    const n = siteIdx.noTopic.length;
    wrap.append(el("h3", "", `Pages with no topic (${n.toLocaleString()})`));
    if (!n) { wrap.append(el("p", "muted", "Every page has a topic.")); return wrap; }
    wrap.append(el("p", "muted", "Company, legal or login pages are left out on purpose, and some pages fit no topic."));
    wrap.append(pageList(siteIdx.noTopic, 15));
    return wrap;
  }

  function topicChip(s, level) {
    const site = D.sites[S.site];
    const b = el("button", "chip" + (level ? " " + level : ""), site.topics[s].name);
    b.title = site.broad[site.topics[s].broad];
    b.addEventListener("click", () => selectTopic(s));
    return b;
  }

  function pageList(ids, limit, marks) {
    const site = D.sites[S.site];
    const ul = el("ul", "plain");
    const render = (n) => {
      ul.innerHTML = "";
      ids.slice(0, n).forEach((i) => {
        const pg = site.pages[i];
        const li = el("li");
        const a = el("a", "", pg[0]); a.href = pg[1]; a.target = "_blank"; a.rel = "noopener";
        li.append(a);
        if (pg[2]) li.append(" ", el("span", "muted", `(${pg[2]})`));
        if (marks && marks[i]) li.append(" ", marks[i]);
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
    box.append(el("p", "empty", "Click a subtopic on the map to see its pages and where the post matched it."));
  }

  function selectTopic(i) {
    S.selected = i;
    renderTopic(i);
    setTab("topic");
    paintMap();
  }

  function renderTopic(i) {
    const box = $("tab-topic");
    box.innerHTML = "";
    const site = D.sites[S.site];
    const t = site.topics[i];
    box.append(el("p", "muted", site.broad[t.broad]));
    box.append(el("h2", "", t.name));
    if (t.about) box.append(el("p", "", t.about));
    if (t.not_for) box.append(el("p", "muted", "Not for: " + t.not_for));
    const ids = siteIdx.subPages[i];
    const marks = {};
    if (S.post) {
      const p = S.post, M = matches();
      const sc = p.post.s[i] || 0;
      box.append(el("h3", "", "How much this post discusses it (0–3)"));
      const kv = el("div", "kv");
      kv.append(el("span", "", "Whole post"), el("b", "", sc.toFixed(1)));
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
        li.addEventListener("click", () => setLens(pi));
        ul2.append(li);
      });
      box.append(ul2);
      p.gold.forEach((l) => { if (l.page !== null && l.page !== undefined) marks[l.page] = el("span", "mark-ed", `★ editor: "${l.anchor}"`); });
      p.ours.forEach((l) => {
        if (l.page === null || l.page === undefined) return;
        const s = el("span", "mark-ours", `● ours: "${l.anchor}"`);
        if (marks[l.page]) { const w = el("span", "marks"); w.append(marks[l.page], " ", s); marks[l.page] = w; } else marks[l.page] = s;
      });
      void M;
    }
    box.append(el("h3", "", `Pages in this subtopic (${ids.length})`));
    const sorted = ids.slice().sort((a, b) => (marks[b] ? 1 : 0) - (marks[a] ? 1 : 0));
    box.append(pageList(sorted, 40, marks));
  }

  function showUnassigned(bi) {
    const box = $("tab-topic");
    box.innerHTML = "";
    const site = D.sites[S.site];
    box.append(el("p", "muted", site.broad[bi]));
    box.append(el("h2", "", "Pages with no subtopic"));
    box.append(el("p", "muted", "Jev put these pages in this broad topic but none of its subtopics fit them well."));
    box.append(pageList(siteIdx.broadOnly[bi], 40));
    setTab("topic");
  }

  function setLens(pi) {
    S.lens = pi;
    refresh();
  }

  function renderParas() {
    const box = $("tab-paras");
    box.innerHTML = "";
    if (!S.post) { box.append(el("p", "empty", "Pick a post to see its paragraphs.")); return; }
    const p = S.post, M = matches();
    box.append(el("p", "muted", "Each paragraph with the subtopics Jev matched in it. Click a paragraph to colour the map with only its candidate topics."));
    const goldBy = {};
    p.gold.forEach((l) => { if (l.para !== null && l.para !== undefined) (goldBy[l.para] = goldBy[l.para] || []).push(l); });
    let lastSec = -1;
    const ul = el("ul", "plain");
    p.paras.forEach((x, pi) => {
      if (x.sec !== lastSec) {
        lastSec = x.sec;
        ul.append(el("li", "sec-head", p.sections[x.sec] ? p.sections[x.sec].h : ""));
      }
      const li = el("li", "para-item" + (S.lens === pi ? " active" : ""));
      li.append(x.text.slice(0, 160) + (x.text.length > 160 ? "…" : ""));
      const chips = el("div", "chips");
      [...M.paraS[pi]].sort((a, b) => (x.s[b] || 0) - (x.s[a] || 0)).slice(0, 6).forEach((s) => chips.append(topicChip(s, "para")));
      (goldBy[pi] || []).forEach((l) => chips.append(el("span", "chip", `★ ${l.anchor}`)));
      if (chips.childNodes.length) li.append(chips);
      li.addEventListener("click", (ev) => { if (ev.target.tagName !== "BUTTON") setLens(pi); });
      ul.append(li);
    });
    box.append(ul);
  }

  setSite(siteNames.includes("enfra") ? "enfra" : siteNames[0]);
})();

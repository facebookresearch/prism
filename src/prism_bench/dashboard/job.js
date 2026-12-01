// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// The job page's script. It loads the job named by rid, draws the phase named
// by ph, and keeps the phase and Over time toggles in the URL. It loads the
// report's copy of a record's ranks side file when the reader asks for it,
// drawing it only when its bytes match the sha256 its record lists or when the
// browser cannot hash them. It draws its charts with the `charts` of chart.js.
(() => {
  const {
    sig, fmtNs, fmtBytes, fmtBps, quantileText, margin, chart, axis, numbersTwin, countText, countNumber
  } = charts;
  const $ = (id) => document.getElementById(id);
  const make = (tag, text, attrs = {}) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };
  const { ids } = JSON.parse($("job-ids").textContent);
  const query = new URLSearchParams(location.search);
  const rid = query.get("rid");
  const state = { ly: query.get("ly") === "log", clip: query.get("clip") === "p99" };

  function message(text) {
    $("state").textContent = text;
    $("detail").hidden = true;
  }

  if (!query.has("rid")) {
    message("Open a job from a run page, the graphs page, or the evidence ledger.");
    return;
  }
  if (!ids.includes(rid)) {
    message(`No job ${rid} in this report`);
    return;
  }

  let phase;
  function save() {
    const q = new URLSearchParams({ rid });
    if (phase) q.set("ph", phase.index);
    if (state.ly) q.set("ly", "log");
    if (state.clip) q.set("clip", "p99");
    history.replaceState(null, "", `?${q}${location.hash}`);
  }

  const fmtSize = (v) => fmtBytes(v, ["B", "kB", "MB", "GB", "TB"]);

  // The largest latency that log2-linear-32 bucket b holds, as bucket_bounds gives it.
  const bucketTop = (b) => {
    if (b < 64) return b;
    const s = Math.floor(b / 32) - 1;
    return (b - 32 * s + 1) * 2 ** s - 1;
  };

  // Over time draws what job_page.py's _over_time picks for the job's phase:
  // fio's 1 s bandwidth log, or the rate charts named in d.rates from the 100 ms
  // series, then its interval p50 and p99 with the slow ops, and its errors. The
  // sentence d.left_out takes the place of the charts it leaves out.
  function timeline(d) {
    const box = $("timeline-charts");
    const zoom = $("timeline-zoom");
    zoom.replaceChildren();
    const xs = { min: 0, max: d.wall_ns, ticks: axis([d.wall_ns], fmtNs).ticks.filter(([v]) => v <= d.wall_ns) };
    const xlabel = "Time into the phase";
    if (d.log) {
      const fio = "Latency over time and slow ops are not recorded: fio timed this phase.";
      const pts = d.log.map((b, k) => [(k + 1) * 1e9, b]);
      if (!pts.length) {
        box.replaceChildren(note(`${d.left_out} ${fio}`));
        return;
      }
      box.replaceChildren(chart({ x: xs, y: axis(pts.map(([, v]) => v), fmtBps), lines: [{ cls: "l1", pts }], xlabel, ylabel: "fio's 1 s bandwidth log" }),
        numbersTwin(["second end", "throughput"], pts.map(([t, v]) => [fmtNs(t), fmtBps(v)])),
        note(`Each point is one full second of the phase, drawn at its end: the bytes fio logged in that second, summed over ranks. ${fio}`));
      return;
    }
    const iv = d.intervals;
    const slowOps = d.slow_ops || [];
    const why = d.left_out || (iv ? "" : "Not recorded: this record comes from an older PRISM that kept no 100 ms series.");
    if (!iv && !slowOps.length) {
      box.replaceChildren(note(why));
      return;
    }
    const w = iv ? iv.width_ns : d.wall_ns;
    // Interval i starts at i * w, and the last one ends at wall_ns, so it can be
    // partial (docs/metrics.md#intervals).
    const end = (i) => Math.min((i + 1) * w, d.wall_ns);
    // A rate chart draws only full intervals, as the summary does, because a
    // time-based phase ends in a partial one that holds the ops in flight at the
    // stonewall (docs/dashboards.md#the-job-page). Without a full interval, it draws
    // the phase's one interval.
    const full = Math.max(1, Math.floor(d.wall_ns / w));
    const rateAt = (counts, i) => (i < full ? (counts[i] * 1e9) / (end(i) - i * w) : null);
    const rateChart = (counts, fmt, ylabel) => {
      const pts = counts.slice(0, full).map((_, i) => [end(i), rateAt(counts, i)]);
      return { x: xs, y: axis(pts.map(([, v]) => v), fmt), lines: [{ cls: "l1", pts }], xlabel, ylabel, h: 160 };
    };
    const RATES = iv ? { throughput: [iv.bytes, fmtBps, "Throughput", "throughput"], ops: [iv.ops, sig, "Ops per second", "ops per second"] } : {};
    const charts = d.rates.map((r) => rateChart(...RATES[r]));
    const toggle = (text, key) => {
      const button = make("button", text, { type: "button", "aria-pressed": state[key] });
      button.onclick = () => { state[key] = !state[key]; timeline(d); save(); };
      return button;
    };
    zoom.append(make("b", "Latency axis"), toggle("Log scale", "ly"), ...(iv ? [toggle("Clip at p99", "clip")] : []));
    const p50 = iv ? iv.latency_p50_ns.map((v, i) => [end(i), v]).filter(([, v]) => v !== null) : [];
    const p99 = iv ? iv.latency_p99_ns.map((v, i) => [end(i), v]).filter(([, v]) => v !== null) : [];
    const clipped = state.clip && p99.length > 0;
    const lat = [...p50, ...p99].map(([, v]) => v).concat(clipped ? [] : slowOps.map((s) => s.latency_ns));
    const latAxis = axis(lat, fmtNs, state.ly);
    const slow = slowOps.map((s) => {
      const above = s.latency_ns > latAxis.max;
      return { x: s.at_ns, y: s.latency_ns, r: 4, cls: s.errno ? "crit" : "sk", hollow: above,
        title: `slow op on rank ${s.rank}: ${fmtNs(s.latency_ns)}${s.errno ? `, ${s.errno}` : ""}${above ? ", above the top of the chart" : ""}` };
    });
    charts.push({ x: xs, y: latAxis, lines: [{ cls: "l1", pts: p50 }, { cls: "l2", pts: p99 }], dots: slow,
      xlabel, ylabel: phase.latency, h: 180 });
    const zoomed = [];
    if (state.ly) zoomed.push("The latency axis is on a log scale.");
    if (state.clip && iv) {
      zoomed.push(clipped ? "The latency axis ends at the first tick at or above the highest interval p99, and a slow op above it sits hollow on the top edge."
        : "No interval holds a p99, so the latency chart is not clipped.");
    }
    const dots = "Gray dots are the phase's slowest ops by start time, red when the op raised an error.";
    const twins = [];
    let text = `${dots}${zoomed.map((z) => ` ${z}`).join("")}`;
    if (iv) {
      const errors = iv.ops.map((_, i) => Object.values(iv.errors).reduce((s, list) => s + list[i], 0));
      const names = Object.keys(iv.errors);
      charts.push({ x: xs, y: axis(errors, sig, false, true), bars: errors.map((e, i) => ({ x0: i * w, x1: end(i), y: e, cls: "crit",
        title: `${countText(e, "error")} from ${fmtNs(i * w)} to ${fmtNs(end(i))}` })).filter((b) => b.y > 0),
      xlabel, ylabel: "Errors", h: 120 });
      const last = d.wall_ns - (iv.ops.length - 1) * w;
      const rated = d.rates.map((r) => RATES[r][3]).join(" and ");
      text = `Each point is one interval, drawn at the interval's end. Intervals are ${fmtNs(w)} wide, and the last one ends with the phase ` +
        `at ${fmtNs(d.wall_ns)}, so it is ${fmtNs(last)} wide. ` +
        (rated ? `Unless the phase has no full interval, ${rated} ${d.rates.length > 1 ? "leave" : "leaves"} out a partial last interval, as the summary's interval rates do. ` : "") +
        `Blue is p50 and orange p99. ${dots} ` + (names.length ? `Errors: ${names.join(", ")}.`
          : d.expected_errors ? `No unexpected op error; ${d.expected_errors}.` : "No op raised an error.") + zoomed.map((z) => ` ${z}`).join("");
      const or = (v, fmt) => (v === null ? "n/a" : fmt(v));
      const rows = iv.ops.map((_, i) => [fmtNs(end(i)), ...d.rates.map((r) => or(rateAt(RATES[r][0], i), RATES[r][1])),
        or(iv.latency_p50_ns[i], fmtNs), or(iv.latency_p99_ns[i], fmtNs), errors[i]]);
      twins.push(numbersTwin(["interval end", ...d.rates.map((r) => RATES[r][3]), "p50", "p99", "errors"], rows, "Numbers per interval"));
    }
    if (slowOps.length) {
      twins.push(numbersTwin(["slow op start", "rank", "latency", "errno"], slowOps.map((o) => [fmtNs(o.at_ns), o.rank, fmtNs(o.latency_ns), o.errno || ""]), "Numbers per slow op"));
    }
    const left = Math.max(...charts.map((c) => margin(c.y, c.ylabel)));
    const drawn = charts.map((c) => chart({ ...c, left }));
    if (why) drawn.splice(d.rates.length, 0, note(why));
    box.replaceChildren(...drawn, ...twins, note(text));
  }

  // A rank that did no op while another did keeps load ratio 1, which would
  // read as keeping pace, so its load cell gives its window instead.
  const loadText = (r) => (r.fill === "idle" ? `no ops, ${fmtNs(r.duration_ns)}` : r.load.toFixed(2));

  function rankTable(d, detail) {
    const byRank = detail && new Map(detail.map((r) => [r.rank, r]));
    const quantiles = (rank) => {
      const counts = Object.entries(byRank.get(rank).histogram.counts).map(([b, n]) => [Number(b), n]).sort((a, b) => a[0] - b[0]);
      let seen = 0;
      const c = counts.map(([b, n]) => [bucketTop(b), (seen += n)]);
      return [[1, 2], [9, 10], [99, 100]].map(([num, den]) => [
        quantileText(c, num, den, d.open_floor_ns), "num",
      ]);
    };
    return grid(["Rank", "Node", "Load ratio", "Ops",
      ...(detail ? [`${phase.latency} p50`, "p90", "p99"] : [])],
      d.ranks.map((r) => [[String(r.rank), "num"], [String(r.node), "num"], [loadText(r), `num fill-${r.fill}`],
        [r.ops.toLocaleString("en-US"), "num"], ...(detail ? quantiles(r.rank) : [])]));
  }

  function perRank(d) {
    const box = $("ranks-view");
    if (!d.ranks) {
      box.replaceChildren(note("Per-rank shares not recorded."));
      return;
    }
    const strip = make("div", undefined, { class: "rankgrid", role: "img", "aria-label": "load ratio per rank" });
    for (const r of d.ranks) strip.append(make("span", "", { class: `fill-${r.fill}`, title: `rank ${r.rank} on node ${r.node}: ${r.fill === "idle" ? "" : "load ratio "}${loadText(r)}` }));
    const tableBox = make("div", undefined, { class: "rankbox" });
    tableBox.append(rankTable(d, null));
    const out = [strip];
    if (d.cut?.ranks) out.push(note(d.cut.ranks));
    out.push(tableBox);
    if (phase.synchronized) {
      out.unshift(note("Every rank ends each op together, so the load ratios and per-rank op times are equal by " +
        "construction and cannot point to a slow rank. A slow rank raises every rank's op time instead."));
    }
    const status = make("p", undefined, { class: "note", id: "ranks-status" });
    if (!d.ranks_file) {
      status.textContent = d.raw_files
        ? "This page links no ranks side file of this record."
        : "Per-rank latency not recorded: this record comes from an older PRISM that listed no side files.";
    } else if (location.protocol === "file:") {
      status.textContent = "Serve to load per-rank latency. A browser does not let a page opened from a file read the record's ranks side file. " +
        "Run python3 -m http.server in this report's directory, then open explorer/job.html through http://localhost:8000/.";
    } else {
      const button = make("button", "Load per-rank latency", { type: "button" });
      button.onclick = async () => {
        status.textContent = "Loading the ranks side file...";
        try {
          const res = await fetch(d.ranks_file);
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const bytes = await res.blob();
          // crypto.subtle exists only on https and localhost pages.
          const sum = crypto.subtle
            ? [...new Uint8Array(await crypto.subtle.digest("SHA-256", await bytes.arrayBuffer()))].map((b) => b.toString(16).padStart(2, "0")).join("")
            : null;
          if (sum !== null && sum !== d.ranks_sha256) {
            status.textContent = `${d.ranks_file} does not match the sha256 its record lists, so the page leaves out its per-rank latency.`;
            return;
          }
          const text = await new Response(bytes.stream().pipeThrough(new DecompressionStream("gzip"))).text();
          const ranks = JSON.parse(text).phases[d.phase_index].ranks;
          tableBox.replaceChildren(rankTable(d, ranks));
          status.textContent = sum === null
            ? `Loaded ${d.ranks_file}. Not checked against the sha256 its record lists: a browser hashes only on a page served over https or from localhost.`
            : `Loaded ${d.ranks_file}, whose bytes match the sha256 its record lists.`;
        } catch (e) {
          status.textContent = `Could not load ${d.ranks_file}: ${e.message}.`;
        }
      };
      status.append(button);
    }
    box.replaceChildren(...out, status, note(rankLegend(d)));
  }

  // A time-limited phase's load ratio is the median rank's ops over the rank's
  // own (stonewall_loads in stats.py), so its legend reads in op counts.
  function rankLegend(d) {
    const bins = "under 0.9, 0.9 to 0.97, 0.97 to 1.03, 1.03 to 1.1, 1.1 to 1.5, and 1.5 or more";
    const colors = d.time_limited
      ? `In this time-limited phase, blue ranks made more ops than the median rank, and red ranks fewer: ${bins}. ` +
        "The median rank reads 1.00 even when it made few ops. With 2 ranks that made ops, it is the one with fewer."
      : `Blue ranks finished faster than the median rank, and red ranks slower: ${bins}.`;
    return `${colors} After the ranks side file loads, each rank's p50, p90, and p99 read its own latency histogram, ` +
      "so they cover only its ops, and read - under 2, 10, or 100 ops. " +
      "A percentile reads as at most the largest latency of its histogram bucket, " +
      "which is within 1/32 of the true value. " +
      "In the histogram bucket with fio's open top bin, it reads at least 16.9 s.";
  }

  // A table of one header row and rows of [text, class] cells.
  const grid = (heads, rows) => {
    const t = make("table");
    const head = make("tr");
    for (const h of heads) head.append(make("th", h));
    t.append(head);
    for (const cells of rows) {
      const tr = make("tr");
      for (const [text, cls] of cells) tr.append(make("td", text, cls ? { class: cls } : {}));
      t.append(tr);
    }
    return t;
  };
  const num = (v) => [typeof v === "number" ? v.toLocaleString("en-US") : v, "num"];
  const note = (text) => make("p", text, { class: "note" });
  const FACTS = ["kernel", "cpu", "memory", "nics", "mounts"];

  function nodeFacts(doc) {
    const out = [];
    const facts = doc.node_facts;
    if (facts) {
      out.push(grid(["Node", "Kernel", "CPU", "Memory, total", "Network interfaces with a speed", "Mount of each target"],
        facts.map((f) => [num(f.node), ...FACTS.map((k) => [f[k], f.differs.includes(k) ? "differs" : ""])])),
      note("PRISM reads these facts once per run, before the first phase. A marked value differs from the one most of the record's nodes have, " +
        "or on a tie from the lowest node's. Mount options leave out addr, clientaddr, mountaddr, and mountport, which name addresses."));
      const factsCut = doc.facts_cut;
      if (factsCut) out.push(note(factsCut));
    } else {
      out.push(note("Node facts not recorded for this record."));
    }
    return out;
  }

  function nodes(d, doc) {
    const box = $("nodes-view");
    const out = [];
    if (d.cut?.nodes) out.push(note(d.cut.nodes));
    out.push(...phaseFacts(d), ...counters(d), ...nodeFacts(doc));
    if (!d.raw_files) {
      out.push(note("Raw output not recorded: this record comes from an older PRISM that listed no side files."));
    } else if (!d.raw_files.length) {
      out.push(note("This page links no raw side file of this phase."));
    } else {
      const links = make("p", "Raw output of this phase, one file per rank: ");
      d.raw_files.forEach((url, i) => links.append(i ? ", " : "", make("a", url.slice(url.lastIndexOf("/") + 1), { href: url })));
      out.push(links);
    }
    if (d.cut?.raw_files) out.push(note(d.cut.raw_files));
    box.replaceChildren(...out);
  }

  // The cache state before the repeat's phase and the errors its ops raised, by
  // errno.
  function phaseFacts(d) {
    const out = [note(d.cache ? `Page cache before the phase: ${d.cache}.` : "Page cache before the phase not recorded.")];
    if (!d.errno) out.push(note(d.failed
      ? "Errors by errno not recorded for the phase that failed."
      : "Errors by errno not recorded: the record comes from an older PRISM."));
    else if (!d.errno.length) out.push(note("No op of the phase raised an error."));
    else out.push(grid(["Errno", "Ops that raised it", "Expected for this phase"], d.errno.map((e) => [[e.errno], num(e.count), [e.expected ? "yes" : "no"]])));
    return out;
  }

  // The tables and notes of the node, NFS, and Lustre counters of a repeat's phase.
  function counters(d) {
    const out = [];
    if (d.nodes) {
      const t = make("table");
      const head = make("tr");
      for (const h of ["Node", "CPU busy", "CPU wait, share of the interval", "Network, received plus sent", "Memory used after the phase"]) head.append(make("th", h));
      t.append(head);
      for (const n of d.nodes) {
        const tr = make("tr");
        const cpu = make("td", n.cpu_pct === null ? "-" : `${n.cpu_pct.toFixed(1)}%`, { class: "num" });
        if (n.cpu_pct !== null) cpu.append(make("span", "", { class: "cpubar", style: `width:${Math.round(n.cpu_pct)}px` }));
        const net = n.net_bps === null ? "-" : fmtBps(n.net_bps) + (n.net_host === false ? " *" : n.net_host === null ? " ?" : "");
        const wait = n.cpu_wait_pct === null || n.cpu_wait_pct === undefined ? "-" : `${n.cpu_wait_pct.toFixed(2)}%`;
        tr.append(make("td", String(n.node), { class: "num" }), cpu, make("td", wait, { class: "num" }),
          make("td", net, { class: "num" }),
          make("td", n.mem_bytes === null ? "-" : fmtSize(n.mem_bytes), { class: "num" }));
        t.append(tr);
      }
      out.push(t);
      out.push(note("CPU wait is the share of the interval between the node's two readings in which some runnable task waited for a CPU, " +
        "from /proc/pressure/cpu; - where the kernel has no pressure stall information or the record comes from an older PRISM."));
      if (d.nodes.some((n) => n.net_bps !== null && n.net_host === false)) {
        out.push(note("* The rank that read this node counts the interfaces of a network namespace other than the host's, " +
          "such as a container's, which may carry none of the storage traffic."));
      }
      if (d.nodes.some((n) => n.net_bps !== null && n.net_host === null)) {
        out.push(note("? Not readable whether the rank that read this node counts the host's network namespace: it runs in a PID namespace " +
          "of its own, as in a container, may not read PID 1's namespace, or the record comes from an older PRISM. " +
          "Its interfaces may carry none of the storage traffic."));
      }
    } else {
      out.push(note(d.failed
        ? "Node counters not recorded for the phase that failed."
        : "Node counters not recorded: this record comes from an older PRISM, or the phase is a neighbor's."));
    }
    const unread = d.nfs_unread || [];
    const unreadTotal = d.cut?.nfs_unread ?? unread.length;
    if (d.nfs && !d.nfs.length) {
      const where = unreadTotal ? "on the nodes that read them" : "in this phase";
      out.push(note(`No NFS call ${where}: 0 RPCs on ${countText(d.nfs_nodes, "node")}.`));
    } else if (d.nfs) {
      out.push(grid(["NFS op", "Calls", "Round trip per call", "RPC completion time per call", "Bytes per call", "Errors"],
        d.nfs.map((n) => [[n.op], [n.calls.toLocaleString("en-US"), "num"], [n.rtt, "num"], [n.execute, "num"], [n.bytes_per_call, "num"], [String(n.errors), "num"]])));
    } else if (!d.lustre && !unreadTotal) {
      out.push(note(d.failed && d.nodes === null
        ? "NFS per-call counters not recorded for the phase that failed."
        : "NFS per-call counters not recorded: the target is not NFS, or the record comes from an older PRISM."));
    }
    if (unreadTotal) {
      const label = unreadTotal > 1 ? "nodes" : "node";
      const more = unreadTotal - unread.length;
      const extra = countNumber(more);
      const listed = unread.length
        ? `${label} ${unread.join(", ")}${more ? `, and ${extra} more` : ""}`
        : countText(more, "omitted node");
      out.push(note(`NFS per-call counters not read on ${listed}, as when a per-op count ` +
        `fell between the readings, so ${unreadTotal > 1 ? "their" : "its"} calls are unknown and left out.`));
    }
    if (d.llite) {
      out.push(grid(["Lustre llite counter", "Samples", "Bytes per sample", "Time per sample"],
        d.llite.map((c) => [[c.counter], num(c.samples), num(c.bytes_per_sample), num(c.time_per_sample)])),
      note("Each llite counter sums the nodes that recorded their llite stats."));
    } else if (d.llite_unreadable || d.cut?.llite_unreadable) {
      const reasons = d.llite_unreadable || [];
      const more = (d.cut?.llite_unreadable ?? reasons.length) - reasons.length;
      const extra = countNumber(more);
      const listed = reasons.length
        ? reasons.join("; ") + (more ? `; and ${extra} more` : "")
        : `${countText(more, "reason")} left out`;
      out.push(note(`Lustre llite stats not readable: ${listed}.`));
    } else if (d.lustre) {
      out.push(note("Lustre llite stats not recorded: a Lustre 2.15 client lets only root read them, PRISM cannot tell apart two mounts of one " +
        "filesystem on one node, or the record comes from an older PRISM."));
    }
    if (d.locks) {
      out.push(grid(["Node", "Lustre lock namespace", "Locks held after the phase", "LRU size", "Unused in the LRU", "LRU max age", "Max RPCs in flight"],
        d.locks.map((l) => [num(String(l.node)), [l.namespace], num(l.locks), num(l.lru_size), num(l.unused), num(l.max_age), num(l.max_rpcs_in_flight)])),
      note("LRU size 0 means the client sizes its lock LRU itself. The client cancels an unused lock at the LRU max age. " +
        "Max RPCs in flight is the metadata client's limit, shown on its namespace."));
    }
    if (d.causes) out.push(...causes(d.causes));
    return out;
  }

  // The client causes panel of a repeat: what the client did around its phase.
  function causes(c) {
    const out = [make("h4", "Client causes, read before and after the phase, not inside it")];
    if ([c.wire_per_op, c.md_depth, c.retrans].some((v) => v !== "-")) {
      out.push(note(`Wire ops per op ${c.wire_per_op} · Metadata RPCs in flight ${c.md_depth} · Retransmits ${c.retrans}`));
    }
    if (c.caption) out.push(note(c.caption));
    if (c.state_ops) {
      out.push(grid(["NFS state op, all nodes", "Calls", "Round trip per call"], c.state_ops.map((n) => [[n.op], num(n.calls), num(n.rtt)])));
    }
    if (c.events) {
      out.push(grid(["NFS event that rose, all nodes", "Rise"], Object.entries(c.events).map(([k, n]) => [[k], num(n)])));
    }
    if (c.transports) {
      out.push(grid(["Node", "Target", "NFS transport", "Sends", "Requests outstanding per send", "Backlog per send", "Unmatched replies", "Connects"],
        c.transports.map((t) => [num(t.node), [t.target], [t.transport], ...[t.sends, t.slots_per_send, t.backlog_per_send, t.bad_xids, t.connects].map(num)])));
    }
    if (c.osc) {
      out.push(grid(["Node", "Target", "Lustre object storage client", "Grant, before -> after", "Available, before -> after"],
        c.osc.map((o) => [num(o.node), [o.target], [o.osc], num(o.grant), num(o.avail)])));
    }
    if (c.space.length) {
      out.push(grid(["Node", "Target", "Free inodes, change", "Available, change", "Free inodes after", "Available after"],
        c.space.map((m) => [num(m.node), [m.target], ...[m.inodes_free_change, m.avail_change, m.inodes_free, m.avail].map(num)])));
    }
    out.push(...c.nodes.map(note));
    if (c.unread.length) out.push(note(`Unread: ${c.unread.join("; ")}.`));
    return out;
  }

  function scans(d) {
    $("scans").hidden = !d.scans;
    if (!d.scans) return;
    const s = d.scans;
    const response = s.not_started > 0 ? "Response from due time, done scans only" : "Response from due time";
    const out = [
      grid(["Asked rate (scan_rate)", "Achieved rate (scans_per_s)", "Due", "Done", "Not started", "Entries listed", "NFS metadata calls (md_ops_per_s)"],
        [[s.scan_rate, s.scans_per_s, s.due, s.done, s.not_started, s.entries, s.md_ops_per_s].map(num)]),
      grid(["", "p50", "p90", "p99"], [[[response], ...s.response.map(num)], [["Time per entry"], ...s.per_entry.map(num)]]),
    ];
    if (!d.scan_calls) {
      out.push(note("NFS per-call counters of the scans not recorded: the target is not NFS, or the record comes from an older PRISM."));
    } else if (!d.scan_calls.length) {
      out.push(note("No node sent a READDIRPLUS or READDIR call during the phase."));
    } else {
      out.push(grid(["Node", "NFS op", "Calls per second", "Entries per call", "Reply bytes per call", "Round trip per call", "RPC completion time per call"],
        d.scan_calls.map((c) => [num(c.node), [c.op], ...[c.calls_per_s, c.entries_per_call, c.bytes_per_call, c.rtt, c.execute].map(num)])));
    }
    if (d.cut?.scans) out.push(note(d.cut.scans));
    $("scans-view").replaceChildren(...out);
  }

  window.prismJob = (doc) => {
    if (doc?.schema !== "prism.job/v1" || doc.run_id !== rid) {
      message(`jobs/${rid}.js holds another job`);
      return;
    }
    $("name").textContent = doc.scenario;
    $("sub").textContent = rid;
    document.title = `PRISM job ${rid}`;
    const status = doc.outcome ? `${doc.status} · ${doc.outcome}` : doc.status;
    const link = $("run-link");
    link.hidden = false;
    const runQuery = new URLSearchParams({ run: doc.run, b: doc.scenario, rid });
    const draw = () => {
      if (phase) runQuery.set("ph", phase.index);
      link.setAttribute("href", `run.html?${runQuery}`);
      if (phase) {
        $("state").textContent = status;
        $("detail").hidden = false;
        timeline(phase.detail);
        perRank(phase.detail);
        nodes(phase.detail, doc);
        scans(phase.detail);
      } else {
        message(`${status}. No phase of this job is in the run page's cells.`);
        $("phases").replaceChildren(...nodeFacts(doc));
      }
      save();
      if (location.hash) $(location.hash.slice(1))?.scrollIntoView();
    };
    if (doc.phases.length) {
      const label = make("label", "Phase");
      const select = make("select", undefined, { "aria-label": "Phase" });
      select.append(...doc.phases.map((p) =>
        make("option", p.label, { value: p.index })));
      const ph = query.get("ph");
      phase = doc.phases.find((p) => String(p.index) === ph) || doc.phases[0];
      select.value = String(phase.index);
      select.onchange = () => {
        phase = doc.phases.find((p) => String(p.index) === select.value);
        draw();
      };
      label.append(select);
      $("phases").replaceChildren(label);
    }
    draw();
  };
  const src = `jobs/${rid}.js`;
  const script = make("script", undefined, { src });
  script.onerror = () =>
    message(`${src} did not load; the report directory may be incomplete`);
  document.body.append(script);
})();

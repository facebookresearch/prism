// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Runs a run, job, compare, or graphs page's script under a fake DOM, once per
// request. Each stdin line is a request, a JSON array of the page, the
// element id, the location.search with the hash after it, as `?run=a#nodes-view`,
// and the events; each answer is one stdout line,
// `{"value": <element>}` or `{"error": <stack>}`, so one node process serves a whole
// test process (tests/support/fake_dom.py). Each request gets a new document, and
// any global its script leaves behind is deleted before the next. Each event,
// `<label>=<value>`, clicks the compare page's chip `<value>` in the row headed
// `<label>`, except `hover=<chart>:<slot>`, which calls the
// `onpointerover` of the `<chart>`-th chart with hit bands with hit band `<slot>`
// as the target, both counted from 0 in document order, `mark=<chart>:<i>`, which
// does so with the i-th element with a `data-pin` attribute of that chart as the
// target, `press=<group>:<text>`, which clicks the one button whose whole
// trimmed text is `<text>`, all of the value after its first colon, inside the
// elements whose aria-label is `<group>`, or anywhere when `<group>` is empty,
// and fails unless the value holds a colon and exactly one button matches, a
// button inside two such elements counted once, and `key=<key>`, which calls
// `document.onkeydown` with that key from the body, `shift=<i>`, which calls the
// `onclick` of the i-th element with a `data-pin` attribute in document order with
// `shiftKey` set, and `pkey=<i>`, which calls `document.onkeydown` with key `p`
// from that element. `change=<label>:<value>` selects a value by aria-label.
// `hash=<anchor>` moves location.hash and location.href to that anchor, as a
// reader's edit of the URL's fragment does, but fires no hashchange event.
// Last it answers with the element whose id is the element id as
// JSON: an element as its tag, attrs, text, and children, and a text node as its
// text. When the element id is `:url`, it answers instead with the URL, a string,
// that the script last passed to history.replaceState, empty when it passed none.
// Location opens as a browser parses the search and hash against
// `file:///run.html`, so a non-ASCII letter is percent-encoded and an empty anchor
// reads as no hash.
// As in a browser, history.replaceState resolves the named URL against
// location.href and updates location.search, location.hash, and location.href.
// With `:body` it answers with the body, including any appended script. A script
// appended with a src runs the matching text/x-prism-job script carried in the
// page, with prismJob from the window, or calls onerror when none matches.
// `document.documentElement` is an element, so the graphs page can set its
// theme, getBBox gives a text 7 px per character of width and 14 px of height, and
// every element sits in an empty box at the origin.
"use strict";
const readline = require("readline");

class Element {
  constructor(tag) {
    this.tag = tag;
    this.attrs = {};
    this.text = "";
    this.children = [];
    this.style = {};
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  get className() { return this.attrs.class; }
  set className(v) { this.attrs.class = String(v); }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  get offsetWidth() { return 0; }
  scrollIntoView() {}
  getBoundingClientRect() { return { left: 0, right: 0, top: 0, bottom: 0, width: 0, height: 0 }; }
  append(...kids) {
    for (const k of kids) {
      if (k instanceof Element) k.parent = this;
      this.children.push(typeof k === "string" ? { text: k } : k);
    }
  }
  appendChild(kid) { this.append(kid); return kid; }
  remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); }
  replaceChildren(...kids) { this.children = []; this.append(...kids); }
  getBBox() { return { width: 7 * this.textContent.length, height: 14 }; }
  get textContent() { return this.text + this.children.map((c) => (c.tag ? c.textContent : c.text)).join(""); }
  set textContent(t) { this.text = String(t); this.children = []; }
  get tHead() { return this.children.find((c) => c.tag === "thead"); }
  get tBodies() { return this.children.filter((c) => c.tag === "tbody"); }
  toJSON() { return { tag: this.tag, attrs: this.attrs, text: this.text, children: this.children }; }
}

function render(page, element, search, events) {
  const ids = new Map();
  const window = {};
  const document = {
    body: new Element("body"),
    documentElement: Object.assign(new Element("html"), { clientWidth: 0 }),
    getElementById(id) {
      if (!ids.has(id)) ids.set(id, new Element("div"));
      return ids.get(id);
    },
    createElement: (tag) => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
    createTextNode: (text) => ({ text }),
  };
  const [, view, json] = page.match(/<script type="application\/json" id="([^"]+)">(.*?)<\/script>/s);
  document.getElementById(view).textContent = json;
  const opened = new URL(search, "file:///run.html");
  const location = { search: opened.search, hash: opened.hash, protocol: "file:", href: opened.href };
  const scripts = new Map([...page.matchAll(
    /<script type="text\/x-prism-job" data-src="([^"]+)">(.*?)<\/script>/gs
  )].map(([, src, code]) => [src, code]));
  const append = document.body.append.bind(document.body);
  document.body.append = (...kids) => {
    append(...kids);
    for (const k of kids) {
      if (k.tag !== "script" || !k.attrs.src) continue;
      const code = scripts.get(k.attrs.src);
      if (code === undefined) k.onerror?.();
      else new Function("prismJob", code)(window.prismJob);
    }
  };
  let url = "";
  new Function("document", "location", "history", "navigator", "window", page.match(/<script>(.*?)<\/script>/s)[1])(
    document, location, {
      replaceState(_state, _title, next) {
        url = next;
        const resolved = new URL(String(next), location.href);
        location.search = resolved.search;
        location.hash = resolved.hash;
        location.href = resolved.href;
      },
    },
    {}, window);
  function* walk(e) {
    yield e;
    for (const k of e.children) if (k instanceof Element) yield* walk(k);
  }
  for (const click of events) {
    const [label, value] = click.split("=");
    if (label === "change") {
      const [name, chosen] = value.split(":");
      const el = [...ids.values()].flatMap((e) => [...walk(e)])
        .find((e) => e.tag === "select" && e.attrs["aria-label"] === name);
      el.value = chosen;
      el.onchange();
      continue;
    }
    if (label === "hash") {
      const resolved = new URL(value, location.href);
      location.hash = resolved.hash;
      location.href = resolved.href;
      continue;
    }
    if (label === "key") {
      document.onkeydown({ key: value, target: document.body });
      continue;
    }
    if (label === "shift" || label === "pkey") {
      const pins = [...ids.values()].flatMap((e) => [...walk(e)]).filter((e) => "data-pin" in e.attrs);
      const el = pins[Number(value)];
      if (label === "shift") el.onclick({ shiftKey: true });
      else document.onkeydown({ key: "p", target: el });
      continue;
    }
    if (label === "hover" || label === "mark") {
      const [chart, i] = value.split(":").map(Number);
      const bands = (svg) => svg.children.filter((k) => k.tag === "rect" && k.attrs.class === "hit");
      const svgs = [...ids.values()].flatMap((e) => [...walk(e)]).filter((e) => e.tag === "svg" && bands(e).length);
      const svg = svgs[chart];
      const target = label === "hover" ? bands(svg)[i] : svg.children.filter((k) => "data-pin" in k.attrs)[i];
      svg.onpointerover({ target });
      continue;
    }
    if (label === "press") {
      const at = value.indexOf(":");
      if (at < 0) throw new Error(`press=${value} needs <group>:<text>`);
      const group = value.slice(0, at);
      const text = value.slice(at + 1);
      const roots = [...ids.values()];
      const scopes = group ? roots.flatMap((e) => [...walk(e)]).filter((e) => e.attrs["aria-label"] === group) : roots;
      const hits = new Set(scopes.flatMap((e) => [...walk(e)]).filter((b) => b.tag === "button" && b.textContent.trim() === text));
      if (hits.size !== 1) throw new Error(`press=${value} matches ${hits.size} buttons`);
      [...hits][0].onclick({});
      continue;
    }
    const row = document.getElementById("pins").children.find((r) => r.children[0].text === label);
    row.children.find((b) => b.tag === "button" && b.text === value).onclick();
  }
  if (element === ":url") return url;
  return element === ":body" ? document.body : document.getElementById(element);
}

const globals = new Set(Object.getOwnPropertyNames(globalThis));
readline.createInterface({ input: process.stdin, crlfDelay: Infinity }).on("line", (line) => {
  let answer;
  try {
    const [page, element, search, ...events] = JSON.parse(line);
    answer = { value: render(page, element, search, events) };
  } catch (e) {
    answer = { error: String(e && e.stack ? e.stack : e) };
  }
  for (const name of Object.getOwnPropertyNames(globalThis)) if (!globals.has(name)) delete globalThis[name];
  process.stdout.write(JSON.stringify(answer) + "\n");
});

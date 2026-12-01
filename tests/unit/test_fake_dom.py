# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `press` event of `support.fake_dom` clicks the one button whose whole
trimmed text is the text it names, inside every group of the aria-label it
names or anywhere, and fails unless exactly one button matches.
The location opens as a browser parses it, and `history.replaceState` updates it.
The `hash` event moves the location's anchor."""

from __future__ import annotations

import json

import pytest
from support import fake_dom
from support.node import needs_node

LAYOUTS = """
function button(id, ...parts) {
  const b = document.createElement("button");
  b.append(...parts);
  b.onclick = () => { document.getElementById("clicked").textContent = id; };
  return b;
}
function group(label, ...kids) {
  const g = document.createElement("div");
  g.setAttribute("aria-label", label);
  g.append(...kids);
  return g;
}
const words = document.createElement("span");
words.append("▸ Lead map");
const layouts = {
  "?first-child": () => [group("Lead map", button("a", words, " wrong"))],
  "?letter": () => [button("a", "c")],
  "?one-group": () => [group("same", button("a", "Open"), button("b", "Open"))],
  "?two-groups": () => [group("same", button("a", "Open")), group("same", button("b", "Open"))],
  "?second-group": () => [group("same", button("a", "Close")), group("same", button("b", "Open"))],
  "?nested-groups": () => [group("same", group("same", button("a", "Open")))],
};
document.getElementById("root").append(...layouts[location.search]());
"""
PAGE = (
    f'<script type="application/json" id="data">null</script><script>{LAYOUTS}</script>'
)
"""A page whose `location.search` picks a layout of buttons, each of which
writes its id to the element `clicked` when clicked."""


def pressed(layout: str, event: str) -> str:
    """Return the id of the button that `event` clicks on `layout`, or the first
    line of the error that the press raises."""
    try:
        return str(fake_dom.dom(PAGE, "clicked", f"?{layout}", event)["text"])
    except RuntimeError as e:
        return str(e).splitlines()[0]


@needs_node
@pytest.mark.parametrize(
    ("layout", "event", "outcome"),
    [
        ("first-child", "press=Lead map:▸ Lead map wrong", "a"),
        ("first-child", "press=:▸ Lead map wrong", "a"),
        (
            "first-child",
            "press=Lead map:▸ Lead map",
            "fake_dom.js: Error: press=Lead map:▸ Lead map matches 0 buttons",
        ),
        (
            "first-child",
            "press=:▸ Lead map",
            "fake_dom.js: Error: press=:▸ Lead map matches 0 buttons",
        ),
        (
            "one-group",
            "press=same:Open",
            "fake_dom.js: Error: press=same:Open matches 2 buttons",
        ),
        (
            "first-child",
            "press=▸ Lead map wrong",
            "fake_dom.js: Error: press=▸ Lead map wrong needs <group>:<text>",
        ),
        ("letter", "press=c", "fake_dom.js: Error: press=c needs <group>:<text>"),
    ],
)
def test_press_clicks_the_one_button_of_its_whole_text(
    layout: str, event: str, outcome: str
) -> None:
    """A press clicks a button whose text is split between a child element and
    the text after it only by the whole text, not by the child's text alone, in
    the named group or with an empty group anywhere, and fails on two buttons
    of one text and on a value without a colon."""
    assert pressed(layout, event) == outcome


@needs_node
@pytest.mark.parametrize(
    ("layout", "outcome"),
    [
        ("two-groups", "fake_dom.js: Error: press=same:Open matches 2 buttons"),
        ("second-group", "b"),
        ("nested-groups", "a"),
    ],
)
def test_press_looks_in_every_group_of_its_name(layout: str, outcome: str) -> None:
    """A press in a named group looks in every element of that aria-label, so
    one button of the text in each of two such groups fails, the one button in
    the second group is pressed, and a button inside two nested groups of the
    name counts once."""
    assert pressed(layout, "press=same:Open") == outcome


@needs_node
def test_replace_state_updates_location() -> None:
    """Location opens as a browser parses the search, with the middle dot
    percent-encoded and the empty anchor read as no hash. Each relative URL then
    updates location, and :url answers with the last argument."""
    page = """
<script type="application/json" id="data">null</script>
<script>
const locations = [];
locations.push([location.search, location.hash, location.href]);
for (const url of ["#w", "?b=2#y", "?c=3", "#z"]) {
  history.replaceState(null, "", url);
  locations.push([location.search, location.hash, location.href]);
}
document.getElementById("locations").textContent = JSON.stringify(locations);
</script>
"""
    search = "?place=2r·1n#"
    assert json.loads(fake_dom.dom(page, "locations", search)["text"]) == [
        ["?place=2r%C2%B71n", "", "file:///run.html?place=2r%C2%B71n#"],
        ["?place=2r%C2%B71n", "#w", "file:///run.html?place=2r%C2%B71n#w"],
        ["?b=2", "#y", "file:///run.html?b=2#y"],
        ["?c=3", "", "file:///run.html?c=3"],
        ["?c=3", "#z", "file:///run.html?c=3#z"],
    ]
    assert fake_dom.dom(page, ":url", search) == "#z"


@needs_node
def test_hash_moves_the_anchor() -> None:
    """The hash event moves location.hash and location.href to its anchor, keeps
    location.search, and leaves the :url answer as the script left it."""
    page = """
<script type="application/json" id="data">null</script>
<script>
const probe = document.createElement("select");
probe.setAttribute("aria-label", "probe");
probe.onchange = () => {
  document.getElementById("at").textContent =
    JSON.stringify([location.search, location.hash, location.href]);
};
document.getElementById("box").append(probe);
history.replaceState(null, "", "?a=1#x");
</script>
"""
    clicks = ("hash=#y", "change=probe:on")
    assert json.loads(fake_dom.dom(page, "at", "", *clicks)["text"]) == [
        "?a=1",
        "#y",
        "file:///run.html?a=1#y",
    ]
    assert fake_dom.dom(page, ":url", "", *clicks) == "?a=1#x"

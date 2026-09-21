"""
parser.py
=========
STEP 1 from the theory: "Parse, don't stringify."

Turns raw post HTML into:
  (a) a BeautifulSoup tree we keep around for the patch step later, and
  (b) a list of LinkableNode objects - text-bearing tags (p, li, h2-h6,
      figcaption, td, th), PLUS a second pass for "leaf" <div>s that are
      being used as a paragraph substitute (see below).

Anything that isn't a text tag - <img>, <figure> itself, <script>,
shortcodes, embeds - is walked over but never converted into a
LinkableNode. That's the whole trick: those elements simply never enter
the data structure the LLM gets to see, so there is no code path by which
the LLM's output could reference or remove them. This is what "images
stop showing up" bugs structurally, rather than by careful prompting.

figcaption, td and th are included deliberately, as text-bearing tags
just like a paragraph. This doesn't mean they WILL get links -
candidates.py's similarity check and the LLM still only propose a link
when the text is genuinely relevant to some real page, same as any other
node. Including them here only makes that text ELIGIBLE, not targeted.

DIVS ARE DIFFERENT AND NEED THEIR OWN PASS. A <div> is used both as a
genuine paragraph substitute (some editors/themes output plain text
inside a <div> instead of wrapping it in <p>) AND as a generic layout
wrapper (e.g. <div class="entry-content"> around the WHOLE post). Those
two uses can't be told apart by tag name alone. Naively adding "div" to
TEXT_TAGS would be wrong: an outer wrapper div would swallow every
paragraph inside it into one giant merged node, destroying the
per-paragraph granularity this whole design depends on.

The fix: a second pass, AFTER the main tag pass, that only accepts a
<div> as a node if it is a "leaf" - it has real text, but contains NO
nested block-level tags (no nested div, p, li, heading, table, figure,
etc.). That's the signal that distinguishes "someone used a div instead
of a p" from "this is a structural wrapper." A wrapper div automatically
fails this check (it has other divs/paragraphs inside it), so it's
correctly skipped, while its genuine leaf-div children still get caught.

THIRD PASS: LOOSE TEXT WITH NO WRAPPING TAG AT ALL. Consider
<div>hi this is my seo post <p>lol</p> <img src=""></div> - the words
"hi this is my seo post" aren't wrapped in ANY tag; they're a bare text
fragment sitting directly inside the div, mixed alongside a <p> sibling
and an <img> sibling. The div itself fails the leaf check above (it
contains a <p>, a block-level tag), so pass two correctly excludes it as
a wrapper - but that leaves the loose text with nowhere to go: our whole
node system works by stamping a node_id attribute onto an EXISTING tag,
and a bare text fragment isn't a tag, so it has nothing to attach an ID
to. It would be silently invisible without a third pass.

The fix: for every container that ISN'T already a claimed node, group its
direct children into "runs" - consecutive stretches of loose text and
inline tags (span, strong, em, a, b, i, br - anything NOT in
BLOCK_LEVEL_TAGS) sitting between block-level siblings. Any run that
contains real text gets wrapped in a brand-new, empty <span> carrying the
node_id, purely so that text has something to attach an id to and
something the patcher can find again later.

IMPORTANT TRADE-OFF: this is the one place in the whole pipeline that
inserts NEW markup rather than only reading existing tags differently.
The synthetic <span> stays in the final HTML even if that node is never
edited - it's visually invisible (a bare <span> renders identically to
unwrapped text, no styling, no layout change), but it is a small,
deliberate exception to the "untouched content stays byte-identical"
guarantee everywhere else in this pipeline. Necessary because there's no
other way to make previously-unaddressable text addressable at all.

Each node gets a stable node_id (e.g. "n0", "n1", ...) assigned by walking
the tree in document order, and we record IDs directly on the BeautifulSoup
tags (as a data-attribute) so the patcher can find the exact same DOM element
again later without any fuzzy matching.
"""

from __future__ import annotations
from typing import List, Tuple
from bs4 import BeautifulSoup, Tag, NavigableString

from models import LinkableNode, ExistingLink

# Tags we treat as "linkable text containers" in the main pass. Deliberately
# narrow. figcaption/td/th are included on purpose - see the module
# docstring above. div is handled separately (see BLOCK_LEVEL_TAGS below).
TEXT_TAGS = {"p", "li", "h2", "h3", "h4", "h5", "h6", "figcaption", "td", "th"}

# Used only by the div "leaf" check: if a <div> contains ANY of these,
# nested anywhere inside it, it's a structural wrapper, not a paragraph
# substitute, and gets excluded from the div pass.
BLOCK_LEVEL_TAGS = TEXT_TAGS | {
    "div", "ul", "ol", "table", "figure", "blockquote",
    "section", "article", "header", "footer", "aside", "form", "pre",
}

NODE_ID_ATTR = "data-il-node-id"   # "il" = interlinking. Internal bookkeeping
                                    # attribute, stripped before the final
                                    # write-back in patcher.py.


class ParsedPost:
    """Holds the live BeautifulSoup tree plus the extracted node list."""

    def __init__(self, soup: BeautifulSoup, nodes: List[LinkableNode]):
        self.soup = soup
        self.nodes = nodes
        self._nodes_by_id = {n.node_id: n for n in nodes}

    def node(self, node_id: str) -> LinkableNode:
        return self._nodes_by_id[node_id]

    def tag_for(self, node_id: str) -> Tag:
        """Find the actual DOM element for a node_id - used by the patcher."""
        tag = self.soup.find(attrs={NODE_ID_ATTR: node_id})
        if tag is None:
            raise KeyError(f"No DOM tag found for node_id={node_id}")
        return tag

    def render(self) -> str:
        """
        Serialize back to HTML, stripping our internal bookkeeping attribute.
        Everything that was never modified comes out byte-identical to the
        input, because we only ever mutate specific tags found by node_id -
        see patcher.py.
        """
        for tag in self.soup.find_all(attrs={NODE_ID_ATTR: True}):
            del tag[NODE_ID_ATTR]
        return str(self.soup)


def _is_leaf_text_div(tag: Tag) -> bool:
    text_inside = tag.get_text(strip=True)

    if text_inside == "":
        return False

    found_block_tag = tag.find(BLOCK_LEVEL_TAGS)

    if found_block_tag is not None:
        return False

    return True


def _run_has_text(run: list) -> bool:
    """A run (list of NavigableStrings and inline Tags) is worth wrapping
    only if it contains some actual, non-whitespace text somewhere in it -
    a run that's just whitespace between two block tags shouldn't spawn an
    empty synthetic node."""
    for item in run:
        if isinstance(item, NavigableString) and item.strip():
            return True
        if isinstance(item, Tag) and item.get_text(strip=True):
            return True
    return False


def _wrap_loose_runs_in_container(
    soup: BeautifulSoup, container: Tag, counter: int
) -> Tuple[int, List[LinkableNode]]:
    """
    Groups `container`'s direct children into runs, splitting at every
    block-level child (BLOCK_LEVEL_TAGS). Each run that contains real text
    gets wrapped in one new <span data-il-node-id="..."> - see the module
    docstring's "THIRD PASS" section for why this is the one place that
    inserts new markup instead of only reading existing tags. Returns the
    updated counter (so node_ids keep incrementing across every container)
    plus the LinkableNodes created here.
    """
    contents = list(container.contents)

    runs: List[list] = []
    current: list = []
    for item in contents:
        if isinstance(item, Tag) and item.name in BLOCK_LEVEL_TAGS:
            if current:
                runs.append(current)
                current = []
        else:
            current.append(item)
    if current:
        runs.append(current)

    new_nodes: List[LinkableNode] = []

    for run in runs:
        if not _run_has_text(run):
            continue

        node_id = f"n{counter}"
        counter += 1

        # Insert the new wrapper at the run's original position (found by
        # index, taken before we extract anything, so it's still valid),
        # then move each run item into it in order.
        idx = container.contents.index(run[0])
        wrapper = soup.new_tag("span")
        container.insert(idx, wrapper)

        for item in run:
            wrapper.append(item.extract())

        new_nodes.append(_make_node(wrapper, node_id))

    return counter, new_nodes


def _make_node(tag: Tag, node_id: str) -> LinkableNode:
    """Shared node-building logic, used by both the main tag pass and the
    separate leaf-div pass below, so both produce identical LinkableNode
    shapes."""
    tag[NODE_ID_ATTR] = node_id
    existing_links = [
        ExistingLink(node_id=node_id, anchor_text=a.get_text(), href=a.get("href", ""))
        for a in tag.find_all("a")
    ]
    return LinkableNode(node_id=node_id, text=tag.get_text(), existing_links=existing_links)


def parse_post(html: str) -> ParsedPost:
    soup = BeautifulSoup(html, "html.parser")

    nodes: List[LinkableNode] = []
    counter = 0

    # --- Main pass: p, li, h2-h6, figcaption, td, th ------------------------
    for tag in soup.find_all(TEXT_TAGS):
        # Skip nodes that are themselves nested inside another text tag we
        # already indexed (avoids double-counting, e.g. a <p> inside a <li>
        # in weird markup, OR a <p> sitting inside a <figcaption>/<td> -
        # since those are themselves in TEXT_TAGS, this same check keeps
        # the outer tag as the one node and skips the inner <p>).
        if tag.find_parent(TEXT_TAGS):
            continue

        # figcaption is the one deliberate exception to the figure
        # exclusion below - everything else still gets skipped if it sits
        # inside a <figure> (e.g. stray text directly in a <figure>,
        # outside the caption) or inside script/style/pre/code.
        if tag.name != "figcaption" and tag.find_parent(["figure", "script", "style", "pre", "code"]):
            continue

        node_id = f"n{counter}"
        counter += 1
        nodes.append(_make_node(tag, node_id))

    # --- Second pass: leaf <div>s used as a paragraph substitute -----------
    for tag in soup.find_all("div"):
        # Already inside a node we claimed in the main pass (e.g. a div
        # sitting inside a <li> or <td>)? Don't double-count its text.
        if tag.find_parent(attrs={NODE_ID_ATTR: True}):
            continue
        if tag.find_parent(["figure", "script", "style", "pre", "code"]):
            continue
        if not _is_leaf_text_div(tag):
            continue

        node_id = f"n{counter}"
        counter += 1
        nodes.append(_make_node(tag, node_id))

    # --- Third pass: loose text with no wrapping tag at all ----------------
    # Snapshot the container list BEFORE any wrapping starts, so newly
    # inserted <span> wrappers don't get reprocessed as new containers, and
    # so we don't recurse into inline tags (span/strong/em/a/...) - only
    # BLOCK_LEVEL_TAGS containers get their direct children grouped; an
    # inline tag's own children get swept up as part of its parent's run.
    candidate_containers = [t for t in soup.find_all(True) if t.name in BLOCK_LEVEL_TAGS]

    for container in candidate_containers:
        if container.find_parent(attrs={NODE_ID_ATTR: True}):
            continue
        if container.get(NODE_ID_ATTR):
            # This container is itself already a claimed node (e.g. a <p>
            # or leaf <div>) - its own text is already fully captured by
            # get_text() in the earlier pass, nothing loose to find here.
            continue
        if container.find_parent(["figure", "script", "style", "pre", "code"]):
            continue

        counter, new_nodes = _wrap_loose_runs_in_container(soup, container, counter)
        nodes.extend(new_nodes)

    return ParsedPost(soup=soup, nodes=nodes)
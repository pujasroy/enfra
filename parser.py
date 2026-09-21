"""
parser.py
=========
STEP 1 from the theory: "Parse, don't stringify."

Turns raw post HTML into:
  (a) a BeautifulSoup tree we keep around for the patch step later, and
  (b) a list of LinkableNode objects - ONLY text-bearing tags (p, li,
      h2-h6, figcaption).

Anything that isn't a text tag - <img>, <figure> itself, <script>,
shortcodes, embeds - is walked over but never converted into a
LinkableNode. That's the whole trick: those elements simply never enter
the data structure the LLM gets to see, so there is no code path by which
the LLM's output could reference or remove them. This is what "images
stop showing up" bugs structurally, rather than by careful prompting.

figcaption IS included, deliberately, as the one exception: caption text
is normal readable prose, just like a paragraph, so it's treated the
same way. This doesn't mean captions WILL get links - candidates.py's
similarity check and the LLM still only propose a link when the text is
genuinely relevant to some real page, same as any other node. Including
figcaption here only makes captions ELIGIBLE, not targeted.

Each node gets a stable node_id (e.g. "n0", "n1", ...) assigned by walking
the tree in document order, and we record IDs directly on the BeautifulSoup
tags (as a data-attribute) so the patcher can find the exact same DOM element
again later without any fuzzy matching.
"""

from __future__ import annotations
from typing import List, Tuple
from bs4 import BeautifulSoup, Tag

from models import LinkableNode, ExistingLink

# Tags we treat as "linkable text containers". Deliberately narrow.
# figcaption is included on purpose - see the module docstring above.
TEXT_TAGS = {"p", "li", "h2", "h3", "h4", "h5", "h6", "figcaption"}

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


def parse_post(html: str) -> ParsedPost:
    soup = BeautifulSoup(html, "html.parser")

    nodes: List[LinkableNode] = []
    counter = 0

    for tag in soup.find_all(TEXT_TAGS):
        # Skip nodes that are themselves nested inside another text tag we
        # already indexed (avoids double-counting, e.g. a <p> inside a <li>
        # in weird markup, OR a <p> sitting inside a <figcaption> - since
        # figcaption is itself now in TEXT_TAGS, this same check keeps the
        # outer figcaption as the one node and skips the inner <p>).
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
        tag[NODE_ID_ATTR] = node_id

        existing_links = [
            ExistingLink(node_id=node_id, anchor_text=a.get_text(), href=a.get("href", ""))
            for a in tag.find_all("a")
        ]

        nodes.append(
            LinkableNode(
                node_id=node_id,
                text=tag.get_text(),
                existing_links=existing_links,
            )
        )

    return ParsedPost(soup=soup, nodes=nodes)
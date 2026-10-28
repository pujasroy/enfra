"""
test_map_naming.py - naming a big site's topics with a model that thinks in proportion to what it's
given (like MiniMax-M3): the old one-shot naming runs out of room on a Zapier-size site; the new
flow (broad topics from a sample, then each broad topic's subtopics from its own titles) finishes,
and a broad topic MiniMax can't name still gets a subtopic.
    python3 -m unittest test_map_naming
"""
import json
import os
import re
import tempfile
import unittest
from types import SimpleNamespace as NS

os.environ["ENGINE_DATA"] = tempfile.mkdtemp()
os.environ.setdefault("MINIMAX_API_KEY", "test")
import _paths  # noqa: E402,F401
import topic_maps as tm  # noqa: E402
import jev_client as jl  # noqa: E402
import llm_proposer_minimax as mm  # noqa: E402

SUBJECTS = {"Automation": ["workflow automation", "zap triggers", "multi-step zaps", "webhooks"],
            "Sales": ["crm pipelines", "lead scoring", "sales emails", "deal tracking"],
            "Marketing": ["email campaigns", "social posting", "lead magnets", "ad reporting"],
            "Productivity": ["task lists", "calendar sync", "note taking", "focus timers"]}


def big_site(n=4000):
    pages, k = [], 0
    while len(pages) < n:
        for broad, subs in SUBJECTS.items():
            for s in subs:
                pages.append({"url": f"https://big.example/blog/{s.replace(' ', '-')}-{k}/",
                              "title": f"How to use {s} better, part {k}", "meta": "", "type": "blog"})
        k += 1
    return pages[:n]


class ThinkingMiniMax:
    """Thinks ~200 characters per title it's given before answering; the answer is cut off once
    the output room (max_tokens * 4 characters) is used up. A prompt naming 'Productivity' never
    finishes (it thinks forever) - to test a broad topic that can't be named."""
    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        system, prompt = kw["messages"][0]["content"], kw["messages"][1]["content"]
        titles = prompt.count("\n- ")
        self.calls.append(titles)
        room = kw["max_tokens"] * 4
        think = 200 * titles
        if "Subject area: Productivity" in prompt:
            think = 10 ** 9
        if '{"topics"' in system:
            answer = {"topics": [{"name": b, "subtopics": [{"name": t.title(), "about": t, "not_for": ""} for t in subs]}
                                 for b, subs in SUBJECTS.items()]}
        elif '"broad"' in system:
            answer = {"broad": [{"name": b, "about": f"{b.lower()} tools"} for b in SUBJECTS]}
        elif '"subtopics"' in system:
            area = re.search(r"Subject area: ([A-Za-z]+)", prompt).group(1)
            answer = {"subtopics": [{"name": s.title(), "about": s, "not_for": ""} for s in SUBJECTS[area]]}
        else:
            answer = {"topics": [{"name": b, "subtopics": [{"name": s.title(), "about": s, "not_for": ""} for s in subs]}
                                 for b, subs in SUBJECTS.items()]}
        text = json.dumps(answer)

        def gen():
            yield NS(choices=[NS(finish_reason=None, delta=NS(content="<think>", reasoning_content=None))])
            if think + len(text) > room:
                yield NS(choices=[NS(finish_reason="length", delta=NS(content="x" * room, reasoning_content=None))])
                return
            yield NS(choices=[NS(finish_reason=None, delta=NS(content="y" * think + "</think>", reasoning_content=None))])
            yield NS(choices=[NS(finish_reason="stop", delta=NS(content=text, reasoning_content=None))])
        return gen()


class WordJev:
    """Choice: the option sharing the most words with the page title."""
    def __init__(self):
        self.stats = jl.JevStats()

    def ask(self, stage, state, spec):
        out = {}
        for k, q in spec.items():
            title = json.dumps(q["instructions"]).lower()
            best, top = "none", 0
            for c, desc in q["criteria"].items():
                if c == "none":
                    continue
                score = sum(w in title for w in str(desc).lower().split()) + \
                    sum(w in title for subs in SUBJECTS.get(desc, []) for w in subs.split())
                if score > top:
                    best, top = c, score
            out[k] = {"choice": best, "confidence": 0.9, "probabilities": {best: 0.9}}
        return out

    def close(self):
        pass


class NamingTest(unittest.TestCase):
    def setUp(self):
        self.mm = ThinkingMiniMax()
        self.saved = (mm._client, tm.MOCK, tm._jev, tm.NAMING_DEADLINE)
        mm._client = NS(with_options=lambda **k: self.mm, chat=self.mm.chat)
        tm.MOCK = False
        tm._jev = WordJev
        tm.NAMING_DEADLINE = 5

    def tearDown(self):
        mm._client, tm.MOCK, tm._jev, tm.NAMING_DEADLINE = self.saved

    def test_old_one_shot_naming_runs_out_of_room(self):
        with self.assertRaises(ValueError) as cm:
            tm.name_topics(tm.MapJob("map", "big.example", ""), "big.example", big_site())
        self.assertIn("finish_reason=length", str(cm.exception))

    def test_new_naming_finishes_on_a_big_site(self):
        pages = big_site()
        job = tm.MapJob("map", "big.example", "")
        m = tm.build_from_pages(job, "big.example", "https://big.example", pages, [])
        self.assertEqual(sorted(m["broad"]), sorted(SUBJECTS))
        names = {t["name"] for t in m["topics"]}
        for s in SUBJECTS["Sales"] + SUBJECTS["Automation"] + SUBJECTS["Marketing"]:
            self.assertIn(s.title(), names)
        self.assertIn("Productivity", names, "a broad topic MiniMax couldn't name keeps one subtopic")
        self.assertTrue(all(c <= max(tm.NAMING_BROAD_SAMPLE, tm.NAMING_SUB_SAMPLE) for c in self.mm.calls),
                        "no request carries more titles than the small steps allow")
        placed = sum(1 for row in m["pages"] if row[4])
        self.assertGreater(placed, 0.9 * len(pages), "pages land in subtopics")


if __name__ == "__main__":
    unittest.main()

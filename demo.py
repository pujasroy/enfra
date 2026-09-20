"""
demo.py
=======
Runnable end-to-end demo. No real WordPress or LLM API needed - uses the
FakeWordPressSite from wp_client.py and the mocked LLM in llm_proposer.py -
so you can run this right now and see the whole pipeline work, then swap
those two mocked pieces for real ones when you wire it into Enfra.

Run:  python3 demo.py
"""

from wp_client import FakeWordPressSite, WordPressClient
from pipeline import refresh_internal_links


def main():
    site = FakeWordPressSite()

    # ---- Seed some "existing pages" on the fake site -----------------------
    site.seed_post(
        post_id=118,
        html="<p>Guide to setting up your account.</p>",
        permalink="https://example.com/account-setup-guide/",
    )
    site.seed_post(
        post_id=204,
        html="<p>Overview of the dashboard.</p>",
        permalink="https://example.com/dashboard-overview/",
    )
    site.seed_post(
        post_id=97,
        html="<p>Checklist for onboarding new users.</p>",
        permalink="https://example.com/onboarding-checklist/",
    )

    # ---- The post we're actually refreshing --------------------------------
    # Deliberately includes:
    #  - an <img> that must survive untouched
    #  - a stale existing link (to an old/wrong URL) that should get a URL_REPLACE
    #  - a plain paragraph with no link yet, that should get an INJECTION
    original_html = """
<div class="entry-content">
  <p>Our onboarding flow walks new users through account setup before they reach the dashboard.</p>
  <figure><img src="https://example.com/wp-content/uploads/hero.png" alt="hero image"></figure>
  <p>For more detail, see our <a href="https://example.com/old-outdated-page/">setup guide</a> before you begin.</p>
  <ul>
    <li>Step one: create your account.</li>
    <li>Step two: verify your email address.</li>
  </ul>
</div>
""".strip()

    refresh_post_id = 500
    site.seed_post(refresh_post_id, original_html, permalink="https://example.com/refreshed-post/")

    wp = WordPressClient(site)

    page_titles = {
        118: "Account Setup Guide",
        204: "Dashboard Overview",
        97: "New User Onboarding Checklist",
    }

    print("=" * 70)
    print("ORIGINAL HTML")
    print("=" * 70)
    print(original_html)
    print()

    # dry_run=True mirrors point 7: this is what a review UI would call to
    # show the writer a diff before anything gets written to WordPress.
    result = refresh_internal_links(refresh_post_id, wp, page_titles, dry_run=True)

    print("=" * 70)
    print(f"ACCEPTED EDITS ({len(result.applied_edits)})")
    print("=" * 70)
    for e in result.applied_edits:
        print(f"  [{e.operation}] node={e.node_id} "
              f"anchor='{e.new_anchor_text}' -> href='{e.new_href}'  ({e.reason})")

    print()
    print("=" * 70)
    print(f"REJECTED PROPOSALS ({len(result.rejected)})")
    print("=" * 70)
    for proposal, reason in result.rejected:
        print(f"  node={proposal.node_id} op={proposal.operation}: {reason}")

    print()
    print("=" * 70)
    print("SAFETY CHECK NOTES")
    print("=" * 70)
    for note in result.safety_check_notes:
        print(f"  - {note}")

    print()
    print("=" * 70)
    print("NEW HTML (not yet written to WordPress - dry_run=True)")
    print("=" * 70)
    print(result.new_html)

    # Now actually write it, to demonstrate the revision snapshot + push.
    print()
    print("=" * 70)
    print("NOW RUNNING FOR REAL (dry_run=False) -> writes to (fake) WordPress")
    print("=" * 70)
    real_result = refresh_internal_links(refresh_post_id, wp, page_titles, dry_run=False)
    print(f"written_to_wp = {real_result.written_to_wp}")
    print(f"revision snapshots stored: {len(site._posts[refresh_post_id]['revisions'])}")
    print()
    print("Live content on (fake) WordPress after write:")
    print(site.get_content(refresh_post_id))


if __name__ == "__main__":
    main()

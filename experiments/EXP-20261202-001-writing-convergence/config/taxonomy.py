"""Corpus topic labels for eligible social posts.

A winning exclusion label is a rejection, not a training topic.
Descriptions are the embedding prototypes. They are not author text.
"""
from __future__ import annotations

TAXONOMY = (
    {
        "id": "founder_led_sales",
        "label": "founder-led sales",
        "use": True,
        "anchors": ("founder-led", "founders sell", "founder sells", "founder still sell", "founders should sell", "founder-led sales"),
        "text": "The founder still sells the product. Founder-led sales, when a founder should stay on deals, and when that motion stops scaling.",
    },
    {
        "id": "sales_leadership",
        "label": "sales leadership",
        "use": True,
        "anchors": ("vp of sales", "vp sales", " vps", " cro", "head of sales", "sales manager", "sales leader", "personal quota", "carry a quota", "sales team"),
        "text": "Hiring a VP of sales, a CRO, or the first sales manager. Quota, reps, and how a sales leader should be judged.",
    },
    {
        "id": "fundraising",
        "label": "startup fundraising",
        "use": True,
        "anchors": ("series a", "series b", "series c", "seed round", "fundraising", "venture capital", "pre-seed", "down round"),
        "text": "Raising a seed round, Series A, or Series B. Venture capital, valuation, and how much capital a startup should raise.",
    },
    {
        "id": "investor_syndicates",
        "label": "startup investors",
        "use": True,
        "anchors": ("investor", "syndicate", "cap table"),
        "text": "Investor syndicates, a difficult investor, and the damage a bad cap table or investor group can do to a startup.",
    },
    {
        "id": "customer_retention",
        "label": "customer retention",
        "use": True,
        "anchors": ("retention", "renewal", "net revenue", " nrr", "net retention", "gross retention", "logo retention"),
        "text": "Keeping customers, renewals, net revenue retention, and why the second year matters more than the first logo.",
    },
    {
        "id": "churn",
        "label": "customer churn",
        "use": True,
        "anchors": ("churn",),
        "text": "Logo churn, revenue churn, and customers who leave. Why churn shows up late and how to read it.",
    },
    {
        "id": "hiring",
        "label": "startup hiring",
        "use": True,
        "anchors": ("hiring", "hire a", "hire the", "recruiter", "mis-hire"),
        "text": "Hiring the first employees, recruiters, and when a startup should add a role. Making a hiring bar and a team.",
    },
    {
        "id": "product_market_fit",
        "label": "product-market fit",
        "use": True,
        "anchors": ("product-market fit", "product market fit"),
        "text": "Product-market fit, whether customers pull the product, and the signs a startup has or has not found it.",
    },
    {
        "id": "ai_adoption",
        "label": "AI adoption",
        "use": True,
        "anchors": (" ai ", "gpt", "llm", "chatgpt", "artificial intelligence", "openai", "generative ai"),
        "text": "How AI changes B2B software, budgets, competition, and the way a startup's team has to get better.",
    },
    {
        "id": "growth_efficiency",
        "label": "growth efficiency",
        "use": True,
        "anchors": ("magic number", "rule of 40", "burn multiple", " cac", "burn rate", "cash burn"),
        "text": "Burn, cash efficiency, the rule of 40, CAC, and growing without spending ahead of revenue.",
    },
    {
        "id": "customer_success",
        "label": "customer success",
        "use": True,
        "anchors": ("customer success",),
        "text": "Customer success teams, onboarding, CSMs, and the gap after sales closes a customer.",
    },
    {
        "id": "pricing",
        "label": "saas pricing",
        "use": True,
        "anchors": ("price increase", "raise prices", "raised prices", "raising prices", "saas pricing", "pricing model", "your pricing"),
        "text": "Pricing, raising prices, packaging, and how a B2B startup should charge.",
    },
    {
        "id": "outbound",
        "label": "outbound sales",
        "use": True,
        "anchors": ("outbound", " sdr", "cold email", "cold call"),
        "text": "Outbound prospecting, SDRs, cold email, and whether outbound still works.",
    },
    {
        "id": "competition",
        "label": "startup competition",
        "use": True,
        "anchors": ("competitor", "competition", "crowded market"),
        "text": "Competitors, a crowded market, and how a startup should respond when a category gets noisy.",
    },
    {
        "id": "multi_product",
        "label": "multi-product strategy",
        "use": True,
        "anchors": ("second product", "multi-product", "multiple products"),
        "text": "A second product, multi-product packaging, and when a startup should expand beyond one product.",
    },
    {
        "id": "board",
        "label": "startup boards",
        "use": True,
        "anchors": (" board", "board meeting", "the board"),
        "text": "The board, board meetings, and how a CEO should work with directors.",
    },
    {
        "id": "event_promotion",
        "label": "event promotion",
        "use": False,
        "anchors": (),
        "text": "A promo for SaaStr Annual, a ticket link, a speaker lineup, or a sign-up for a conference session.",
    },
    {
        "id": "link_only",
        "label": "link-only commentary",
        "use": False,
        "anchors": (),
        "text": "A headline, a quote tweet, or a link with almost no standalone argument of its own.",
    },
)

BY_ID = {item["id"]: item for item in TAXONOMY}

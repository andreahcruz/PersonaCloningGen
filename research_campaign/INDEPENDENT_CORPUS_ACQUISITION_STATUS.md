# Independent corpus acquisition status

No article body was downloaded. No candidate was scored. Nothing was added to a training file, a retrieval index, or a reward.

## What was fetched

`https://www.saastr.com/robots.txt` allows the public site and disallows `/wp-admin/` except `admin-ajax.php`. It points to `sitemap.xml`. That index and the four WordPress post sitemaps were saved under `D:\hf-models\quarantine\lemkin-independent\`. The author-archive request from the previous session did not return a page. RSS, search engines, and web archives were not queried after the sitemap succeeded. No access control was bypassed.

## Metadata only

The four post sitemaps list 7,870 URLs. Last-modified times run from 2013-01-23 through 2026-11-25. 929 URLs have a last-modified time on or after 2026-03-27. 551 of those URLs are absent from both `data/jasonlemkin_blog.jsonl` and `data/cleaned/jasonlemkin_blog.jsonl`.

Those 551 rows are in `D:\hf-models\quarantine\lemkin-independent\candidate_metadata.json` with `authorship: unknown` and `admitted: false`. A sitemap has a URL and a date. It does not name the author. A new URL is not independence, and a later date is not authorship. Near-duplicate comparison against existing bodies was not possible because the bodies were not fetched.

## Decision

No eligible document was acquired. The quarantine directory holds robots text, sitemaps, and unverified URL metadata. The next acquisition step, if one is authorized, is to fetch only candidate pages that can be checked for a Jason Lemkin byline, store the bodies in that same quarantine directory, and reject exact and near-duplicate matches before any model sees them.

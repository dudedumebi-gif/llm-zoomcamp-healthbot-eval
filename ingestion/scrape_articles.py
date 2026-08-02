"""
scrape_articles.py

Scrapes general health articles from public health blogs and saves them
as a JSON file in the same format as data/raw/sample_articles.json.

IMPORTANT (read before running):
- This script is provided as a starting point. Websites change their HTML
  structure often, and their Terms of Service may restrict automated
  scraping. Before running this at scale:
    1. Check the site's robots.txt (e.g. https://www.healthline.com/robots.txt)
    2. Check the site's Terms of Service for scraping restrictions
    3. Keep request rates low (this script sleeps between requests)
    4. Consider using an official API/RSS feed where available instead of
       scraping HTML directly
- For the course project, a modest set of ~20-50 articles is plenty --
  you do not need to scrape thousands of pages.

Usage:
    python ingestion/scrape_articles.py --urls urls.txt --out data/raw/scraped_articles.json

Where urls.txt is a plain text file with one article URL per line.
"""

import argparse
import json
import time
import uuid
from pathlib import Path

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; HealthBotResearchBot/1.0; "
                  "+https://github.com/yourusername/healthbot)"
}

REQUEST_DELAY_SECONDS = 3  # be polite - don't hammer the server


def fetch_html(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.text


def extract_article(html: str, url: str) -> dict:
    """
    Generic extraction: grabs the page <title> and all <p> tag text inside
    the main content area. This works reasonably well on many blog-style
    sites but you may need to tweak the CSS selectors per-site for best
    results (e.g. Healthline wraps content in specific article/div classes).
    """
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else "Untitled"

    # Try common article containers first, fall back to all <p> tags
    article_container = (
        soup.find("article")
        or soup.find("div", class_=lambda c: c and "article" in c.lower())
        or soup.find("main")
        or soup
    )

    paragraphs = [p.get_text(strip=True) for p in article_container.find_all("p")]
    text = "\n".join(p for p in paragraphs if len(p) > 40)  # drop short/junk lines

    return {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "url": url,
        "category": "General Health",  # edit manually or infer from URL/tags
        "text": text,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls", required=True, help="Text file, one URL per line")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    urls = [
        line.strip()
        for line in Path(args.urls).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]

    articles = []
    for i, url in enumerate(urls, 1):
        print(f"[{i}/{len(urls)}] Fetching {url}")
        try:
            html = fetch_html(url)
            article = extract_article(html, url)
            if len(article["text"]) < 200:
                print(f"  WARNING: extracted text is very short ({len(article['text'])} chars). "
                      f"You may need a custom selector for this site.")
            articles.append(article)
        except Exception as e:
            print(f"  ERROR fetching {url}: {e}")
        time.sleep(REQUEST_DELAY_SECONDS)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(articles, f, indent=2)

    print(f"\nSaved {len(articles)} articles to {args.out}")


if __name__ == "__main__":
    main()

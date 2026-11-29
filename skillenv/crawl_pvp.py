#!/usr/bin/env python3
"""Crawler: tìm bài về cách luyện Dodge/strafe trong Minecraft PvP từ web (Bing + Reddit)."""
import requests, re, html, time
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36"
HEADERS = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9", "Accept": "text/html,*/*;q=0.8"}

def clean(s):
    return html.unescape(re.sub(r'\s+', ' ', s or '')).strip()

def bing(query, n=6):
    url = "https://www.bing.com/search?q=" + requests.utils.quote(query)
    r = requests.get(url, headers=HEADERS, timeout=15)
    soup = BeautifulSoup(r.text, "html.parser")
    out = []
    for li in soup.select("li.b_algo")[:n]:
        a = li.select_one("h2 a")
        if not a: continue
        snip = li.select_one(".b_caption p") or li.select_one("p")
        out.append({
            "title": clean(a.get_text()),
            "url": a.get("href", ""),
            "snippet": clean(snip.get_text() if snip else ""),
        })
    return out

def reddit_search(sub, query, n=6):
    url = f"https://www.reddit.com/r/{sub}/search.json"
    params = {"q": query, "restrict_sr": "1", "sort": "relevance", "limit": str(n)}
    r = requests.get(url, params=params, headers={"User-Agent": "pvp-crawler/0.1"}, timeout=15)
    out = []
    try:
        data = r.json()["data"]["children"]
        for c in data:
            d = c["data"]
            out.append({
                "title": clean(d.get("title", "")),
                "url": "https://www.reddit.com" + d.get("permalink", ""),
                "score": d.get("score", ""),
                "selftext": clean(d.get("selftext", ""))[:250],
            })
    except Exception as e:
        out.append({"error": str(e), "status": r.status_code})
    return out

if __name__ == "__main__":
    queries = [
        "minecraft pvp how to strafe dodge hits",
        "minecraft pvp tip wtap hitbox dodge",
        "how to get better at minecraft pvp movement strafing",
    ]
    print("=" * 70)
    print("BING SEARCH RESULTS (Minecraft PvP Dodge/Strafe)")
    print("=" * 70)
    seen = set()
    for q in queries:
        print(f"\n### QUERY: {q}")
        try:
            for r in bing(q):
                k = r["url"]
                if k in seen: continue
                seen.add(k)
                print(f"- {r['title']}\n  {r['url']}\n  {r['snippet'][:200]}")
        except Exception as e:
            print("  lỗi:", e)
        time.sleep(1.5)

    print("\n" + "=" * 70)
    print("REDDIT r/CompetitiveMinecraft search")
    print("=" * 70)
    for q in ["dodge", "strafe", "hitbox", "getting better pvp"]:
        print(f"\n### r/CompetitiveMinecraft: '{q}'")
        try:
            for r in reddit_search("CompetitiveMinecraft", q, n=5):
                print(f"- [{r.get('score','?')}pts] {r.get('title','')}\n  {r.get('url','')}")
                if r.get("selftext"):
                    print(f"    {r['selftext'][:220]}")
        except Exception as e:
            print("  lỗi:", e)
        time.sleep(2)
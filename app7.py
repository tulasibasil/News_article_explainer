# app6.py
import streamlit as st
from typing import List, Dict
import feedparser
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import re

# ────────────────────────────────────────────────
# Debug: show streamlit version (you can remove later)
# ────────────────────────────────────────────────
st.write("Streamlit version:", st.__version__)

# ────────────────────────────────────────────────
# CACHED MODELS
# ────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def load_summarizer_model(model_name="google/pegasus-cnn_dailymail"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        return tokenizer, model, device
    except Exception as e:
        st.warning(f"Loading {model_name} failed → {str(e)}\nTrying fallback: t5-small")
        tokenizer = AutoTokenizer.from_pretrained("t5-small")
        model = AutoModelForSeq2SeqLM.from_pretrained("t5-small").to(device)
        return tokenizer, model, device


# ────────────────────────────────────────────────
# BBC RSS + Article scraping
# ────────────────────────────────────────────────

@st.cache_data(ttl=1200)  # 20 minutes
def fetch_bbc_rss(limit=15):
    feed = feedparser.parse("https://feeds.bbci.co.uk/news/rss.xml")
    articles = []
    for entry in feed.entries[:limit]:
        if hasattr(entry, "link") and hasattr(entry, "title"):
            articles.append({
                "title": entry.title.strip(),
                "link": entry.link.strip(),
            })
    return articles


@st.cache_data(ttl=3600, show_spinner=False)
def extract_article_body(url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0 NewsExplainer/1.1"}
        r = requests.get(url, headers=headers, timeout=8)
        r.raise_for_status()

        soup = BeautifulSoup(r.text, "lxml")

        selectors = [
            "article [data-component='text-block'] p",
            "[data-testid='block-content'] p",
            "article p",
            "div[data-component='text'] p",
            "[property='articleBody'] p",
            "main p",
        ]

        paragraphs = []

        for sel in selectors:
            found = soup.select(sel)
            if len(found) >= 5:
                paragraphs = [p.get_text(" ", strip=True) for p in found if len(p.get_text(strip=True)) > 30]
                if len(" ".join(paragraphs)) > 600:
                    break

        if not paragraphs:
            paragraphs = [
                p.get_text(" ", strip=True)
                for p in soup.find_all("p")
                if len(p.get_text(strip=True)) > 60
            ][:18]

        text = " ".join(paragraphs)
        text = re.sub(r'\s{2,}', ' ', text).strip()
        return text[:4200]

    except Exception:
        return ""


def build_usable_documents(articles: List[Dict]) -> tuple[List[str], List[str], List[str]]:
    contents, titles, links = [], [], []

    progress = st.progress(0)
    total = min(len(articles), 10)

    for i, art in enumerate(articles[:10]):
        text = extract_article_body(art["link"])
        clean = text.strip()
        if len(clean) >= 450:
            contents.append(clean)
            titles.append(art["title"][:90])
            links.append(art["link"])
        progress.progress((i + 1) / total)

    progress.empty()
    return contents, titles, links


# ────────────────────────────────────────────────
# Retrieval
# ────────────────────────────────────────────────

def get_top_docs(query: str, docs: List[str], embedder, k=3) -> List[str]:
    if not docs:
        return []

    q_emb = embedder.encode(query, convert_to_tensor=True)
    d_emb = embedder.encode(docs, batch_size=8, convert_to_tensor=True)

    scores = util.cos_sim(q_emb, d_emb)[0]
    top_idx = scores.argsort(descending=True)[:k].cpu().numpy()

    return [docs[i] for i in top_idx]


# ────────────────────────────────────────────────
# Manual generation
# ────────────────────────────────────────────────

def generate_summary(query: str, contexts: List[str], tokenizer, model, device) -> str:
    if not contexts:
        return "No relevant news articles could be extracted today."

    combined = "\n\n".join(contexts[:3])
    text = combined[:2200]

    if len(text.split()) < 60:
        return "Retrieved content is too short or empty."

    try:
        if "t5" in tokenizer.name_or_path.lower():
            text = f"summarize: {text}"

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=140,
                min_length=50,
                num_beams=3,
                early_stopping=True
            )

        result = tokenizer.decode(summary_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return f"**About '{query}':** {result.strip()}"

    except Exception as e:
        return f"Summary generation failed → {str(e)[:90]}"


# ────────────────────────────────────────────────
# MAIN APP
# ────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="News Explainer • Fixed", layout="wide", page_icon="📰")

    st.title("📰 News Article Explainer (RAG-lite)")
    st.caption("BBC news • semantic search + summarization • no paid API")

    embedder = get_embedder()
    tokenizer, model, device = load_summarizer_model()

    query = st.text_input(
        "Ask about recent news:",
        placeholder="e.g. What is the latest on Tirupati laddu ghee controversy?",
    )

    if st.button("Explain", type="primary"):

        if not query.strip():
            st.warning("Please enter a question.")
            return

        with st.status("Initializing...", expanded=True) as status:

            status.update(label="Fetching BBC headlines...", state="running")
            articles = fetch_bbc_rss()

            status.update(label="Reading article content...", state="running")
            docs, titles, urls = build_usable_documents(articles)

            if not docs:
                status.update(label="No usable content found", state="error")
                st.error("No articles had enough readable content today.\nTry again later.")
                return

            st.info(f"Found **{len(docs)}** usable articles")

            status.update(label="Finding relevant articles...", state="running")
            top_docs = get_top_docs(query, docs, embedder, k=4)

            status.update(label="Generating explanation...", state="running")
            explanation = generate_summary(query, top_docs, tokenizer, model, device)

            status.update(label="Finished", state="complete", expanded=False)

        st.markdown("---")
        st.subheader("🧠 Explanation")
        st.markdown(explanation)

        with st.expander("Related BBC Headlines"):
            for i, (t, u) in enumerate(zip(titles[:5], urls[:5]), 1):
                st.markdown(f"{i}. [{t}]({u})")


if __name__ == "__main__":
    main()
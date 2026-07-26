"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline
import unicodedata

def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """

    return pd.read_csv(filepath)
    


def explore_data(df):
    """Summarize basic corpus statistics."""

    word_counts = df["text"].str.split().str.len()

    summary = {
        "shape": df.shape,
        "lang_counts": df["language"].value_counts().to_dict(),
        "category_counts": df["category"].value_counts().to_dict(),
        "text_length_stats": {
            "mean": word_counts.mean(),
            "min": word_counts.min(),
            "max": word_counts.max()
        }
    }

    return summary

def preprocess_text(text, nlp):
    """Preprocess a single text string for NLP analysis."""

    # Unicode normalization (NFC)
    text = unicodedata.normalize("NFC", text)

    # Process with spaCy
    doc = nlp(text)

    # Keep only lowercase lemmas, removing punctuation and spaces
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space
    ]

    return tokens

def extract_spacy_entities(df, nlp):
    """Extract named entities from English texts using spaCy NER."""

    rows = []

    # Keep only English texts
    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():
        doc = nlp(row["text"])

        for ent in doc.ents:
            rows.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(rows)


def extract_hf_entities(df, ner_pipeline):
    """Extract named entities from English texts using Hugging Face NER."""

    rows = []

    english_df = df[df["language"] == "en"]

    for _, row in english_df.iterrows():

        entities = ner_pipeline(row["text"])

        merged = []

        for entity in entities:

            word = entity["word"]

            # استمرار لكلمة سابقة مثل ##CC
            if word.startswith("##") and merged:
                merged[-1]["entity_text"] += word[2:]
                merged[-1]["end_char"] = entity["end"]

            else:
                merged.append({
                    "entity_text": word,
                    "entity_label": entity["entity"].replace("B-", "").replace("I-", ""),
                    "start_char": entity["start"],
                    "end_char": entity["end"]
                })

        for ent in merged:
            rows.append({
                "text_id": row["id"],
                "entity_text": ent["entity_text"],
                "entity_label": ent["entity_label"],
                "start_char": ent["start_char"],
                "end_char": ent["end_char"]
            })

    return pd.DataFrame(rows)

def compare_ner_outputs(spacy_df, hf_df):
    """Compare entity extraction results from spaCy and Hugging Face."""

    # Count entities by label
    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()

    # Total entities
    total_spacy = len(spacy_df)
    total_hf = len(hf_df)

    # Create sets for comparison
    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    both = spacy_set & hf_set
    spacy_only = spacy_set - hf_set
    hf_only = hf_set - spacy_set

    return {
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": total_spacy,
        "total_hf": total_hf,
        "both": both,
        "spacy_only": spacy_only,
        "hf_only": hf_only
    }

def evaluate_ner(predicted_df, gold_df):
    """Evaluate NER predictions against gold-standard annotations."""

    # Keep only predictions for texts that have gold annotations
    gold_ids = gold_df["text_id"].unique()
    predicted_df = predicted_df[predicted_df["text_id"].isin(gold_ids)]

    # Convert to sets of (text_id, entity_text, entity_label)
    predicted = set(
        zip(
            predicted_df["text_id"],
            predicted_df["entity_text"],
            predicted_df["entity_label"]
        )
    )

    gold = set(
        zip(
            gold_df["text_id"],
            gold_df["entity_text"],
            gold_df["entity_label"]
        )
    )

    # True positives, false positives, false negatives
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def extract_multilingual_entities(df, multilingual_nlp):
    """Extract named entities from Arabic texts using multilingual spaCy.

    Args:
        df: DataFrame with columns id, text, language, ...
        multilingual_nlp: Loaded xx_ent_wiki_sm model.

    Returns:
        DataFrame with columns:
        text_id, entity_text, entity_label, start_char, end_char.
    """

    rows = []

    arabic_df = df[df["language"] == "ar"]

    for _, row in arabic_df.iterrows():
        doc = multilingual_nlp(row["text"])

        for ent in doc.ents:
            rows.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Load spaCy and HF models once, reuse across functions
    nlp = spacy.load("en_core_web_sm")
    multilingual_nlp = spacy.load("xx_ent_wiki_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")
    # Load and explore
    df = load_data()
    if df is not None:
        summary = explore_data(df)
        if summary is not None:
            print(f"Shape: {summary['shape']}")
            print(f"Languages: {summary['lang_counts']}")
            print(f"Categories: {summary['category_counts']}")
            print(f"Text length (words): {summary['text_length_stats']}")

        # Preprocess a sample to verify your function
        sample_row = df[df["language"] == "en"].iloc[0]
        sample_tokens = preprocess_text(sample_row["text"], nlp)
        if sample_tokens is not None:
            print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

        # spaCy NER across the English corpus
        spacy_entities = extract_spacy_entities(df, nlp)
        if spacy_entities is not None:
            print(f"\nspaCy entities: {len(spacy_entities)} total")

        # HF NER across the English corpus
        hf_entities = extract_hf_entities(df, hf_ner)
        if hf_entities is not None:
            print(f"HF entities: {len(hf_entities)} total")

        # Compare the two systems
        if spacy_entities is not None and hf_entities is not None:
            comparison = compare_ner_outputs(spacy_entities, hf_entities)
            if comparison is not None:
                print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
                print(f"spaCy-only: {len(comparison['spacy_only'])}")
                print(f"HF-only: {len(comparison['hf_only'])}")

        # Evaluate against gold standard
        gold = pd.read_csv("data/gold_entities.csv")

        if spacy_entities is not None:
               metrics = evaluate_ner(spacy_entities, gold)
               if metrics is not None:
                    print(f"\nspaCy evaluation: {metrics}")

        if hf_entities is not None:
               hf_metrics = evaluate_ner(hf_entities, gold)
               if hf_metrics is not None:
                    print(f"HF evaluation: {hf_metrics}")
                    
        # Arabic multilingual NER
        # Arabic multilingual NER
        try:
              multilingual_nlp = spacy.load("xx_ent_wiki_sm")
        except:
              multilingual_nlp = None
              print("\nArabic rows:", len(df[df["language"] == "ar"]))

        print("Starting Arabic NER...")
        arabic_entities = extract_multilingual_entities(df, multilingual_nlp)

        print("Arabic rows:", len(df[df["language"] == "ar"]))
        print("Arabic dataframe empty:", arabic_entities.empty)

        if arabic_entities is not None:
              print(f"Arabic multilingual entities: {len(arabic_entities)} total")
              print(arabic_entities.head())
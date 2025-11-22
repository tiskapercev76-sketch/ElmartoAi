import os
import json
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# Загружаем ключ
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key)

# Загружаем данные
df = pd.read_parquet("products.parquet")
vectors = np.load("product_vectors.npy")


def get_query_embedding(text: str):
    resp = client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )
    return np.array(resp.data[0].embedding)


def get_top_candidates(description: str, top_k=5):
    q_emb = get_query_embedding(description)

    scores = vectors @ q_emb / (
        np.linalg.norm(vectors, axis=1) * np.linalg.norm(q_emb) + 1e-10
    )

    idx = np.argsort(-scores)[:top_k]
    cands = df.iloc[idx].copy()
    cands["similarity"] = scores[idx]
    return cands


def choose_with_llm(description: str, candidates: pd.DataFrame):
    items = []
    for i, row in candidates.reset_index().iterrows():
        items.append({
            "candidate_id": i,
            "name": row["Наименование"],
            "description": row["Описание"]
        })

    system_prompt = (
        "Ты эмоциональный, харизматичный продавец с ярмарки. "
        "Выбирай лучший товар и напиши короткий, живой, продающий комментарий.\n\n"
        "Формат ответа только JSON:\n"
        "{ \"chosen_id\": число, \"comment\": \"строка\" }"
    )

    user_prompt = (
        f"Описание человека:\n{description}\n\n"
        f"Кандидаты:\n{json.dumps(items, ensure_ascii=False, indent=2)}"
    )

    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )

    data = json.loads(resp.choices[0].message.content)
    return data["chosen_id"], data["comment"]


def recommend(description: str):
    candidates = get_top_candidates(description)
    chosen_id, comment = choose_with_llm(description, candidates)

    item = candidates.reset_index().iloc[chosen_id]

    return {
        "name": item["Наименование"],
        "link": item["Ссылка"],
        "photo": item["Unnamed: 8"],  # главное фото
        "comment": comment
    }

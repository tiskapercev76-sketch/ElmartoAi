import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# Загружаем ключ из .env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("Не найден OPENAI_API_KEY в .env файле")

client = OpenAI(api_key=api_key)

# 1. Загружаем Excel
df = pd.read_excel("vb_magnity.xlsx")

# 2. Объединяем текст для embeddings
df["search_text"] = (
    df["Наименование"].fillna("") + ". " + df["Описание"].fillna("")
)

texts = df["search_text"].tolist()

# 3. Создаем Embeddings
print("Создаю embeddings, подождите...")
resp = client.embeddings.create(
    model="text-embedding-3-large",
    input=texts
)

vectors = np.array([x.embedding for x in resp.data])

# 4. Сохраняем результаты
df.to_parquet("products.parquet", index=False)
np.save("product_vectors.npy", vectors)

print("Готово! Созданы products.parquet и product_vectors.npy")

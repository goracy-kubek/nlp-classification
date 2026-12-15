import logging
import os

import requests
import streamlit as st

logging.basicConfig(level=logging.INFO)
logging.info("Запуск Streamlit приложения")

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
logging.info(f"Используем URL бэкенда: {BACKEND_URL}")

st.title("Классификация текста")

text = st.text_area("Введите текст для классификации:")

if st.button("Классифицировать"):
    if text.strip():
        logging.info(f"Получен текст для классификации: {text}")
        logging.info("Отправка запроса на сервер...")
        response = requests.post(f"{BACKEND_URL}/predict/", json={"text": text})

        if response.ok:
            logging.info(f"Получен ответ от сервера: {response}")
            result = response.json()
            st.success(f"Класс: {result}")
        else:
            logging.error(f"Ошибка при обращении к серверу: {response.status_code}")
            st.error("Ошибка при обращении к серверу.")
    else:
        st.warning("Пожалуйста, введите текст.")
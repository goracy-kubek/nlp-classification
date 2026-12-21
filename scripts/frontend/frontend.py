import logging
import os
from datetime import datetime

import requests
import streamlit as st

logging.basicConfig(level=logging.INFO)
logging.info("Starting Streamlit app")

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
logging.info(f"Using backend URL: {BACKEND_URL}")


st.title("Классификация текста")


def get_models():
    try:
        response = requests.get(f"{BACKEND_URL}/models", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        logging.error(f"Failed to fetch model list: {e}")
        return None


models = get_models()

if models is None:
    st.error("Бэкенд недоступен. Попробуйте обновить страницу позже.")
    st.stop()

MODEL_LABELS = models["titles"]

if "active_model" not in st.session_state:
    st.session_state.active_model = models["current"]

options = models["available"]
selected = st.selectbox(
    "Модель:",
    options,
    index=options.index(st.session_state.active_model) if st.session_state.active_model in options else None,
    placeholder="Выберите модель",
    format_func=lambda name: MODEL_LABELS.get(name, name),
)

if selected is not None and selected != st.session_state.active_model:
    label = MODEL_LABELS.get(selected, selected)
    with st.spinner(f"Загружаем модель «{label}»..."):
        try:
            response = requests.post(f"{BACKEND_URL}/model", json={"name": selected}, timeout=3600)
        except requests.RequestException as e:
            response = None
            logging.error(f"Model loading request failed: {e}")

    if response is not None and response.ok:
        st.session_state.active_model = selected
        st.success(f"Модель «{label}» успешно загружена за {response.json()['load_seconds']} с.")
    else:
        detail = response.json().get("detail") if response is not None else "сервер не отвечает"
        st.error(f"Не удалось загрузить модель «{label}»: {detail}")
elif selected is not None:
    st.caption(f"Активная модель: {MODEL_LABELS.get(selected, selected)}")
else:
    st.info("Выберите модель, чтобы начать.")

# inside a form, Ctrl+Enter (Cmd+Enter on Mac) submits the text area, same as clicking the button
with st.form("classify", border=False):
    text = st.text_area("Введите текст для классификации:")
    submitted = st.form_submit_button("Классифицировать")

if submitted:
    if text.strip():
        logging.info(f"Received text to classify: {text}")
        logging.info("Sending request to backend...")
        with st.spinner("Классифицируем..."):
            response = requests.post(f"{BACKEND_URL}/predict", json={"text": text})

        if response.ok:
            logging.info(f"Received backend response: {response}")
            result = response.json()
            st.success(f"Класс: {result}")
        else:
            logging.error(f"Backend request failed: {response.status_code}")
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            st.error(f"Ошибка при обращении к серверу: {detail}" if detail else "Ошибка при обращении к серверу.")
    else:
        st.warning("Пожалуйста, введите текст.")

st.subheader("История классификаций")


def get_comments(limit: int = 50):
    try:
        response = requests.get(f"{BACKEND_URL}/comments", params={"limit": limit}, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        logging.error(f"Failed to fetch comments: {e}")
        return None


def clear_comments():
    try:
        response = requests.delete(f"{BACKEND_URL}/comments", timeout=30)
        response.raise_for_status()
        return response.json()["deleted"]
    except requests.RequestException as e:
        logging.error(f"Failed to clear comments: {e}")
        return None


comments = get_comments()

if "cleared" in st.session_state:
    st.success(f"История очищена, удалено записей: {st.session_state.pop('cleared')}.")

if comments:
    if not st.session_state.get("confirm_clear"):
        if st.button("Очистить историю"):
            st.session_state.confirm_clear = True
            st.rerun()
    else:
        st.warning("Удалить все комментарии из истории? Это нельзя отменить.")
        yes, no = st.columns(2)
        if yes.button("Да, удалить", type="primary"):
            st.session_state.confirm_clear = False
            deleted = clear_comments()
            if deleted is None:
                st.error("Не удалось очистить историю.")
            else:
                st.session_state.cleared = deleted
                st.rerun()
        if no.button("Отмена"):
            st.session_state.confirm_clear = False
            st.rerun()

if comments is None:
    st.error("Не удалось загрузить историю.")
elif not comments:
    st.info("Пока нет ни одного комментария.")
else:
    st.dataframe(
        [
            {
                "Дата": datetime.fromisoformat(c["create_at"]),
                "Текст": c["text"],
                "Класс": c["prediction"],
                "Модель": MODEL_LABELS.get(c["model_name"], c["model_name"]),
            }
            for c in comments
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "Дата": st.column_config.DatetimeColumn("Дата", format="DD.MM.YYYY HH:mm"),
            "Текст": st.column_config.TextColumn("Текст", width="large"),
        },
    )

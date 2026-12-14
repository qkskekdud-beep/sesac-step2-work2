"""Streamlit 대화 화면: 6단계 근거 기반 답 함수를 사용합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import re

import streamlit as st
from dotenv import load_dotenv

from answer import answer_question, make_answer_chain
from search import make_vector_store

load_dotenv()  # 위쪽 폴더로 올라가며 8일차 폴더의 .env 를 찾아 키를 읽습니다


@st.cache_resource  # 앱이 켜져 있는 동안 벡터 스토어와 답변 체인을 재사용합니다
def load_answer_resources():
    """기존 Chroma 인덱스와 답변 체인을 한 번 만들어 돌려줍니다."""
    return make_vector_store(), make_answer_chain()


def make_reply(messages):
    """마지막 메시지의 질문마다 안내서 근거와 쪽 번호가 붙은 답을 돌려줍니다."""
    vector_store, chain = load_answer_resources()
    message = messages[-1]["content"].strip()
    numbered_items = list(re.finditer(r"(?m)^[ \t]*(\d+)[.)][ \t]+", message))

    if len(numbered_items) < 2:
        return answer_question(message, vector_store=vector_store, chain=chain)

    replies = []
    for index, item in enumerate(numbered_items):
        end = numbered_items[index + 1].start() if index + 1 < len(numbered_items) else len(message)
        question = message[item.end():end].strip()
        if question:
            answer = answer_question(question, vector_store=vector_store, chain=chain)
            replies.append(f"**{item.group(1)}번**\n\n{answer}")

    if len(replies) < 2:
        return answer_question(message, vector_store=vector_store, chain=chain)
    return "\n\n".join(replies)


st.set_page_config(page_title="청년 복지 안내",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("청년 복지서비스 안내")
st.caption("2026 청년 복지서비스 안내서를 바탕으로 답하고, 근거 쪽 번호를 함께 표시합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("청년 고용, 주거 지원에 관해 궁금한 것을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("예: 청년월세 지원은 얼마까지 받을 수 있어?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})

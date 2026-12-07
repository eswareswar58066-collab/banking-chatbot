import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="SmartBank Assistant", page_icon="🏦", layout="centered")

# ---------- CUSTOM STYLING ----------
st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #0F2A4A 0%, #00806A 100%);
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 20px;
    box-shadow: 0 8px 24px rgba(0, 212, 170, 0.15);
}
.hero h1 { color: white; margin: 0; font-size: 2.2rem; }
.hero p { color: #BFE9E0; margin: 6px 0 0 0; }
.stChatMessage { border-radius: 14px; } 
[data-testid="stChatInput"] {
    border: 1px solid #00D4AA !important;
    border-radius: 14px !important;
}
[data-testid="stChatInput"]:focus-within {
    border: 1px solid #00D4AA !important;
    box-shadow: 0 0 0 1px #00D4AA !important;
}
[data-testid="stChatInput"] textarea:focus {
    box-shadow: none !important;
    outline: none !important;
}
</style>
""", unsafe_allow_html=True)

# ---------- BACKEND ----------
@st.cache_resource
def load_knowledge_base():
    df = pd.read_csv("banking_knowledge_base_1000.csv")
    df = df.dropna(subset=["Question", "Answer"]).reset_index(drop=True)
    vectorizer = TfidfVectorizer(stop_words="english")
    question_vectors = vectorizer.fit_transform(df["Question"])
    return df, vectorizer, question_vectors

df, vectorizer, question_vectors = load_knowledge_base()

SECTION_EMOJI = {
    "Basic Accounts": "💳",
    "Loans": "🏠",
    "Cards": "💳",
    "Digital Banking": "📱",
    "Investments": "📈",
    "Insurance": "🛡️",
}

def get_answer(user_question, threshold=0.25):
    user_vector = vectorizer.transform([user_question])
    scores = cosine_similarity(user_vector, question_vectors)[0]
    best_index = scores.argmax()
    best_score = scores[best_index]

    if best_score < threshold:
        return "Sorry, I don't have that information in my banking knowledge base. 🤔", None

    section = df.iloc[best_index]["Section"]
    answer = df.iloc[best_index]["Answer"]
    return answer, section

# ---------- FRONTEND ----------
st.markdown(
    '<div class="hero"><h1>🏦 SmartBank Assistant</h1>'
    '<p>💰 Accounts &nbsp;•&nbsp; 💳 Cards &nbsp;•&nbsp; 🏠 Loans &nbsp;•&nbsp; 📈 Investments &nbsp;•&nbsp; 🔐 Security</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🏦 About")
    st.write("This assistant answers only from a verified 1000-entry banking knowledge base.")
    st.metric("Knowledge entries", len(df))
    st.divider()
    st.subheader("💡 Try asking")
    st.write("• What is a savings account?")
    st.write("• What does KYC stand for?")
    st.write("• What is a fixed deposit?")
    st.write("• What is a PPF account?")
    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🏦"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if prompt := st.chat_input("💬 Ask your banking question here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    answer, section = get_answer(prompt)
    if section is None:
        reply = answer
    else:
        emoji = SECTION_EMOJI.get(section, "📌")
        reply = f"{answer}\n\n{emoji} *Source: {section}*"

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant", avatar="🏦"):
        st.markdown(reply)

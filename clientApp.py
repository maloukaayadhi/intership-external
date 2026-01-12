import streamlit as st
import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import requests
import time
from datetime import datetime
import uuid
import logging
from typing import List, Tuple, Dict, Any
import re

for key, default in {
    "user_name": "",
    "history": [],
    "feedback": {},
    "conversation_started": False,
    "processing": False,
    "last_processed_question": "",
    "message_counter": 0,
    "session_id": str(uuid.uuid4())
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# --- Configuration ---
LLAMA_API_KEY1 = ""
LLAMA_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Configuration de la page ---
st.set_page_config(
    page_title="Medianet Assistant Pro",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS amélioré ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 2.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    .main-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    .chat-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 25px 25px 8px 25px;
        margin: 1rem 0 1rem auto;
        max-width: 85%;
        position: relative;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.4);
        animation: slideInRight 0.5s ease-out;
    }
    
    .user-message::before {
        content: '👤';
        position: absolute;
        top: -10px;
        right: 10px;
        background: white;
        border-radius: 50%;
        width: 30px;
        height: 30px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
    
    .bot-message {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 25px 25px 25px 8px;
        margin: 1rem auto 1rem 0;
        max-width: 85%;
        position: relative;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.4);
        animation: slideInLeft 0.5s ease-out;
    }
    
    .bot-message::before {
        content: '🤖';
        position: absolute;
        top: -10px;
        left: 10px;
        background: white;
        border-radius: 50%;
        width: 30px;
        height: 30px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
    
    @keyframes slideInRight {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes slideInLeft {
        from { transform: translateX(-100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .typing-indicator {
        display: flex;
        align-items: center;
        padding: 1.5rem;
        color : #222 !important
        background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
        border-radius: 25px 25px 25px 8px;
        margin: 1rem auto 1rem 0;
        max-width: 300px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        animation: fadeIn 0.3s ease-out;
    }
    
    .typing-dots {
        display: flex;
        gap: 4px;
        margin-left: 10px;
    }
    
    .typing-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        animation: typing 1.4s infinite ease-in-out;
    }
    
    .typing-dot:nth-child(1) { animation-delay: -0.32s; }
    .typing-dot:nth-child(2) { animation-delay: -0.16s; }
    
    @keyframes typing {
        0%, 80%, 100% { transform: scale(0.8); opacity: 0.5; }
        40% { transform: scale(1.2); opacity: 1; }
    }
    
    .message-time {
        font-size: 0.75rem;
        opacity: 0.8;
        margin-top: 0.8rem;
        font-weight: 300;
    }
    
    .confidence-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    
    .confidence-high { background: rgba(16, 185, 129, 0.2); color: #059669; }
    .confidence-medium { background: rgba(245, 158, 11, 0.2); color: #d97706; }
    .confidence-low { background: rgba(239, 68, 68, 0.2); color: #dc2626; }
    
    .feedback-container {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-top: 1rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .feedback-btn {
        background: rgba(255, 255, 255, 0.2);
        border: none;
        padding: 0.5rem;
        border-radius: 50%;
        cursor: pointer;
        transition: all 0.3s ease;
        font-size: 1.1rem;
    }
    
    .feedback-btn:hover {
        background: rgba(255, 255, 255, 0.3);
        transform: scale(1.1);
    }
    
    .sidebar-section {
        background: rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        border-left: 4px solid #667eea;
        backdrop-filter: blur(10px);
    }
    
    .quick-action-btn {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.8rem 1.2rem;
        border-radius: 25px;
        margin: 0.3rem;
        cursor: pointer;
        transition: all 0.3s ease;
        font-weight: 500;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .quick-action-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }
    
    .welcome-message {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: white;
        padding: 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(245, 158, 11, 0.3);
        animation: fadeIn 0.8s ease-out;
    }
    
    .stats-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.3);
    }
    
    .input-container {
        position: sticky;
        bottom: 0;
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(20px);
        padding: 1.5rem;
        border-radius: 20px;
        margin-top: 2rem;
        box-shadow: 0 -4px 20px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    .stTextInput > div > div > input {
        border-radius: 25px !important;
        border: 2px solid #e5e7eb !important;
        padding: 1rem 1.5rem !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1) !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        padding: 1rem 2rem !important;
        border-radius: 25px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4) !important;
    }
    
</style>
""", unsafe_allow_html=True)

# --- Classe pour gérer l'état de l'application ---
class MedianetAssistant:
    def __init__(self):
        self.init_session_state()
        self.passages = self.load_data()
        self.index, self.embeddings, self.embed_model = self.create_faiss_index()
    
    def init_session_state(self):
        """Initialise l'état de session de manière propre"""
        defaults = {
            "history": [],
            "session_id": str(uuid.uuid4()),
            "user_name": "",
            "feedback": {},
            "conversation_started": False,
            "processing": False,
            "last_processed_question": "",
            "message_counter": 0
        }
        
        for key, default_value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = default_value
    
    @st.cache_data
    def load_data(_self):
        """Charge les données avec gestion d'erreur améliorée"""
        try:
            with open("data.json", "r", encoding="utf-8") as f:
                articles = json.load(f)
            
            passages = []
            for article in articles:
                if isinstance(article, dict) and "content" in article:
                    content = article["content"]
                    if isinstance(content, list):
                        passages.extend(content)
                    elif isinstance(content, str):
                        passages.append(content)
            
            logger.info(f"Chargé {len(passages)} passages depuis data.json")
            return passages
        except FileNotFoundError:
            logger.warning("Fichier data.json non trouvé")
            return []
        except json.JSONDecodeError:
            logger.error("Erreur de décodage JSON")
            return []
        except Exception as e:
            logger.error(f"Erreur lors du chargement des données: {e}")
            return []
    
    @st.cache_resource
    def create_faiss_index(_self):
        """Crée l'index FAISS avec gestion d'erreur"""
        if not _self.passages:
            logger.warning("Aucun passage disponible pour créer l'index")
            return None, None, None
        
        try:
            model = SentenceTransformer("all-MiniLM-L6-v2")
            embeddings = model.encode(_self.passages, convert_to_numpy=True, normalize_embeddings=True)
            
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatIP(dimension)
            index.add(embeddings)
            
            logger.info(f"Index FAISS créé avec {len(_self.passages)} passages")
            return index, embeddings, model
        except Exception as e:
            logger.error(f"Erreur lors de la création de l'index FAISS: {e}")
            return None, None, None
    
    def retrieve_passages(self, question: str, top_k: int = 5) -> Tuple[List[str], List[float]]:
        """Récupère les passages pertinents avec scoring amélioré"""
        if self.index is None or self.embed_model is None or not self.passages:
            return [], []
        
        try:
            # Préprocessing de la question
            processed_question = self.preprocess_question(question)
            
            q_emb = self.embed_model.encode([processed_question], convert_to_numpy=True, normalize_embeddings=True)
            scores, indices = self.index.search(q_emb, min(top_k, len(self.passages)))
            
            results = []
            scores_list = []
            
            for i, idx in enumerate(indices[0]):
                if idx < len(self.passages) and scores[0][i] > 0.3:  # Seuil de pertinence
                    results.append(self.passages[idx])
                    scores_list.append(float(scores[0][i]))
            
            return results, scores_list
        except Exception as e:
            logger.error(f"Erreur lors de la récupération des passages: {e}")
            return [], []
    
    def preprocess_question(self, question: str) -> str:
        """Préprocesse la question pour améliorer la recherche"""
        # Normalisation
        question = question.lower().strip()
        
        # Suppression de mots vides spécifiques au contexte
        stop_words = ["bonjour", "salut", "hello", "merci", "svp", "s'il vous plaît"]
        words = question.split()
        filtered_words = [word for word in words if word not in stop_words]
        
        return " ".join(filtered_words) if filtered_words else question
    
    def query_llama_api(self, question: str, contexts: List[str], user_name: str = "") -> str:
        """Appel API Llama avec prompts améliorés et gestion d'erreur robuste"""
        system_prompt = f"""Tu es Medianet Assistant, l'assistant IA professionnel de Medianet.

Ton rôle:
- Fournir des informations précises sur Medianet et ses services
- Être chaleureux, professionnel et orienté solution
- Aider les clients à comprendre l'offre Medianet
- Proposer des actions concrètes

Règles importantes:
1. Utilise PRIORITAIREMENT les informations des sources fournies
2. Si les sources ne suffisent pas, complète avec tes connaissances générales sur les télécoms/IT
3. Structure tes réponses (titres, puces, paragraphes courts)
4. Termine par une invitation à l'action (contact, demo, etc.)
5. Sois concis mais informatif (maximum 300 mots)
6. N'invente jamais d'informations spécifiques (prix, dates, noms)

Contexte utilisateur: {user_name or 'Visiteur anonyme'}"""

        try:
            # Construction du prompt avec contexte
            context_text = "\n".join([f"• {ctx}" for ctx in contexts[:3]])  # Limite à 3 contextes
            
            user_prompt = f"""Contexte Medianet disponible:
{context_text}

Question client: {question}

Réponds de manière professionnelle et utile:"""

            headers = {
                "Authorization": f"Bearer {LLAMA_API_KEY}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": "llama3-8b-8192",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "max_tokens": 400,
                "temperature": 0.7,
                "top_p": 0.9,
                "stream": False
            }
            
            response = requests.post(LLAMA_API_URL, headers=headers, json=data, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"].strip()
            else:
                logger.error(f"Erreur API Llama: {response.status_code} - {response.text}")
                return self.get_fallback_response(question, user_name)
                
        except requests.exceptions.Timeout:
            logger.error("Timeout lors de l'appel API")
            return "⏰ Désolé, la réponse prend plus de temps que prévu. Pouvez-vous reformuler votre question ?"
        except Exception as e:
            logger.error(f"Erreur lors de l'appel API Llama: {e}")
            return self.get_fallback_response(question, user_name)
    
    def get_fallback_response(self, question: str, user_name: str = "") -> str:
        """Réponse de secours basée sur des mots-clés"""
        greeting = f"Bonjour {user_name}, " if user_name else "Bonjour, "
        
        question_lower = question.lower()
        
        # Réponses prédéfinies par catégorie
        if any(word in question_lower for word in ["bonjour", "salut", "présent"]):
            return f"""{greeting}je suis l'assistant virtuel de Medianet !

🔹 **Qui sommes-nous ?** Medianet est un leader des solutions télécoms et IT en Tunisie
🔹 **Nos services :** Internet pro, solutions cloud, sécurité, intégration systèmes
🔹 **Notre expertise :** +20 ans d'expérience, équipe technique certifiée

Comment puis-je vous aider aujourd'hui ? N'hésitez pas à me poser des questions sur nos services ! 

📞 **Contact direct :** +216 XX XXX XXX"""

        elif any(word in question_lower for word in ["service", "offre", "solution"]):
            return f"""{greeting}voici nos principales solutions :

**🌐 Connectivité & Internet**
- Internet haut débit professionnel
- Liaisons spécialisées
- Réseaux privés virtuels (VPN)

**☁️ Solutions Cloud & IT**
- Infrastructure cloud
- Sauvegarde et sécurité
- Intégration systèmes

**🛡️ Sécurité & Support**
- Solutions de cybersécurité
- Support technique 24/7
- Maintenance préventive

Souhaitez-vous plus de détails sur l'une de ces solutions ?"""

        elif any(word in question_lower for word in ["contact", "téléphone", "email"]):
            return f"""{greeting}voici comment nous contacter :

📞 **Téléphone :** +216 XX XXX XXX
📧 **Email :** contact@medianet.tn
🌐 **Site web :** www.medianet.tn
📍 **Adresse :** Tunis, Tunisie

**Horaires :**
- Lundi - Vendredi : 8h00 - 18h00
- Support technique : 24h/7j

Notre équipe commerciale est disponible pour un rendez-vous ou une démonstration !"""

        else:
            return f"""{greeting}merci pour votre question !

Je rencontre actuellement une difficulté technique pour accéder à toutes nos informations, mais je reste à votre disposition.

**Pour une assistance immédiate :**
📞 Appelez-nous au +216 XX XXX XXX
📧 Écrivez-nous : contact@medianet.tn

Ou reformulez votre question, je ferai de mon mieux pour vous aider !"""
    
    def add_message_to_history(self, question: str, answer: str, confidence: float = 0.0, passages_count: int = 0):
        """Ajoute un message à l'historique de manière sécurisée"""
        message = {
            "id": str(uuid.uuid4()),
            "question": question,
            "answer": answer,
            "timestamp": datetime.now().strftime("%H:%M"),
            "confidence": confidence,
            "passages_found": passages_count,
            "session_id": st.session_state.session_id
        }
        
        st.session_state.history.append(message)
        st.session_state.message_counter += 1
        logger.info(f"Message ajouté à l'historique: {len(st.session_state.history)} messages")

# --- Initialisation de l'assistant ---
@st.cache_resource
def get_assistant():
    return MedianetAssistant()

assistant = get_assistant()

# --- Interface utilisateur ---
def main():
    # En-tête principal
    st.markdown("""
    <div class="main-header">
        <h1>🚀 Medianet Assistant Pro</h1>
        <p>Votre conseiller intelligent disponible 24h/24 • Réponses instantanées • Support expert</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar améliorée
    render_sidebar()
    
    # Zone de conversation
    render_chat_area()
    
    # Zone de saisie
    render_input_area()

def render_sidebar():
    """Rendu de la sidebar avec fonctionnalités améliorées"""
    with st.sidebar:
        st.markdown("### 👋 Espace Personnel")
        
        # Gestion du nom utilisateur
        if not st.session_state.user_name:
            name_input = st.text_input(
                "Votre nom :", 
                placeholder="ex: Marie Dupont",
                help="Optionnel - pour personnaliser l'expérience"
            )
            if st.button("🎯 Commencer", type="primary"):
                if name_input.strip():
                    st.session_state.user_name = name_input.strip()
                    st.success(f"Bienvenue {name_input} ! 🎉")
                    time.sleep(1)
                    st.rerun()
        else:
            st.success(f"Connecté en tant que **{st.session_state.user_name}**")
            if st.button("🔄 Changer d'utilisateur"):
                st.session_state.user_name = ""
                st.rerun()

        st.divider()
        
        # Statistiques en temps réel
        render_stats()
        
        st.divider()
        
        # Questions rapides
        render_quick_actions()
        
        st.divider()
        
        # Contrôles
        render_controls()

def render_stats():
    """Affiche les statistiques de conversation"""
    st.markdown("### 📊 Statistiques")
    
    total_messages = len(st.session_state.history)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Messages", total_messages)
    with col2:
        if st.session_state.history:
            avg_confidence = np.mean([msg.get("confidence", 0) for msg in st.session_state.history])
            st.metric("Fiabilité", f"{avg_confidence:.1%}")
        else:
            st.metric("Fiabilité", "N/A")
    
    if st.session_state.history:
        # Graphique de confiance simple
        confidences = [msg.get("confidence", 0) for msg in st.session_state.history[-10:]]  # 10 derniers
        if confidences:
            st.line_chart(confidences)

def render_quick_actions():
    """Affiche les actions rapides"""
    st.markdown("### ⚡ Questions Rapides")
    
    quick_questions = [
        ("👋", "Présentez-vous"),
        ("🔧", "Vos services techniques"),
        ("💰", "Tarifs et devis"),
        ("📞", "Comment vous contacter"),
        ("🌐", "Solutions Internet"),
        ("☁️", "Offres Cloud"),
        ("🛡️", "Sécurité IT"),
        ("📊", "Support et maintenance")
    ]
    
    for emoji, question in quick_questions:
        if st.button(f"{emoji} {question}", key=f"quick_{question}", use_container_width=True):
            st.session_state.pending_question = question

def render_controls():
    """Affiche les contrôles de l'application"""
    st.markdown("### 🔧 Contrôles")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Nettoyer", help="Effacer l'historique", use_container_width=True):
            st.session_state.history = []
            st.session_state.feedback = {}
            st.session_state.message_counter = 0
            st.success("Historique effacé !")
            time.sleep(1)
            st.rerun()
    
    with col2:
        if st.button("📥 Exporter", help="Télécharger la conversation", use_container_width=True):
            if st.session_state.history:
                export_conversation()

def export_conversation():
    """Exporte la conversation"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"medianet_conversation_{timestamp}.txt"
    
    content = f"""=== CONVERSATION MEDIANET ASSISTANT ===
Date: {datetime.now().strftime("%d/%m/%Y à %H:%M")}
Utilisateur: {st.session_state.user_name or 'Anonyme'}
Messages: {len(st.session_state.history)}
Session ID: {st.session_state.session_id}

{"="*50}

"""
    
    for i, msg in enumerate(st.session_state.history, 1):
        content += f"""[{i}] {msg['timestamp']} - Question:
{msg['question']}

Réponse (Confiance: {msg.get('confidence', 0):.1%}):
{msg['answer']}

{"-"*30}

"""
    
    st.download_button(
        "💾 Télécharger la conversation",
        content,
        file_name=filename,
        mime="text/plain",
        help="Sauvegardez votre conversation"
    )

def render_chat_area():
    """Zone de conversation principale"""
    st.markdown("### 💬 Conversation")
    
    # Message de bienvenue pour nouveaux utilisateurs
    if not st.session_state.conversation_started and not st.session_state.history:
        render_welcome_message()
    
    # Historique des messages
    if st.session_state.history:
        for i, message in enumerate(st.session_state.history):
            render_message_pair(message, i)
    
    # Indicateur de frappe si en cours de traitement
    if st.session_state.get("processing", False):
        render_typing_indicator()

def render_welcome_message():
    """Message de bienvenue"""
    user_name = st.session_state.user_name
    greeting = f"Bonjour {user_name} ! " if user_name else "Bienvenue ! "
    
    st.markdown(f"""
    <div class="welcome-message">
        <h3>🚀 {greeting}Je suis votre assistant Medianet !</h3>
        <p>Je suis là pour vous renseigner sur nos services, solutions techniques, tarifs et bien plus encore.</p>
        <p><strong>💡 Astuce :</strong> Utilisez les questions rapides dans le menu de gauche ou posez-moi directement vos questions !</p>
    </div>
    """, unsafe_allow_html=True)

def render_message_pair(message: Dict[str, Any], index: int):
    """Affiche une paire question-réponse"""
    # Message utilisateur
    st.markdown(f"""
    <div class="user-message">
        <strong>Vous</strong><br>
        {message['question']}
        <div class="message-time">📅 {message['timestamp']}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Message bot avec badge de confiance
    confidence = message.get('confidence', 0)
    confidence_class = get_confidence_class(confidence)
    confidence_text = get_confidence_text(confidence)
    
    st.markdown(f"""
    <div class="bot-message">
        <strong>Medianet Assistant</strong>
        <span class="confidence-badge {confidence_class}">{confidence_text}</span>
        <br><br>
        {message['answer']}
        <div class="message-time">
            📅 {message['timestamp']} • {message.get('passages_found', 0)} sources consultées
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Boutons de feedback
    render_feedback_buttons(message, index)

def get_confidence_class(confidence: float) -> str:
    """Retourne la classe CSS pour le niveau de confiance"""
    if confidence >= 0.8:
        return "confidence-high"
    elif confidence >= 0.6:
        return "confidence-medium"
    else:
        return "confidence-low"

def get_confidence_text(confidence: float) -> str:
    """Retourne le texte du niveau de confiance"""
    if confidence >= 0.8:
        return f"🟢 Très fiable ({confidence:.0%})"
    elif confidence >= 0.6:
        return f"🟡 Fiable ({confidence:.0%})"
    else:
        return f"🔴 À vérifier ({confidence:.0%})"

def render_feedback_buttons(message: Dict[str, Any], index: int):
    """Affiche les boutons de feedback pour un message"""
    col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 6])
    
    message_id = message.get('id', str(index))
    
    with col1:
        if st.button("👍", key=f"like_{message_id}", help="Réponse utile"):
            st.session_state.feedback[message_id] = "positive"
            st.success("Merci ! 😊", icon="✅")
    
    with col2:
        if st.button("👎", key=f"dislike_{message_id}", help="Réponse pas utile"):
            st.session_state.feedback[message_id] = "negative"
            st.info("Merci pour votre retour", icon="📝")
    
    with col3:
        if st.button("🔄", key=f"retry_{message_id}", help="Régénérer"):
            regenerate_response(message['question'], index)
    
    with col4:
        if st.button("📋", key=f"copy_{message_id}", help="Copier"):
            # Note: Dans Streamlit, on ne peut pas vraiment copier, mais on peut afficher le contenu
            st.code(message['answer'], language=None)
    
    # Affichage du feedback actuel
    if message_id in st.session_state.feedback:
        feedback_type = st.session_state.feedback[message_id]
        if feedback_type == "positive":
            st.success("✅ Réponse marquée comme utile", icon="👍")
        elif feedback_type == "negative":
            st.warning("❌ Réponse marquée comme non utile", icon="👎")

def regenerate_response(question: str, index: int):
    """Régénère une réponse pour une question donnée"""
    if st.session_state.get("processing", False):
        st.warning("⏳ Traitement en cours, veuillez patienter...")
        return
    
    st.session_state.processing = True
    
    with st.spinner("🔄 Régénération de la réponse..."):
        # Récupération des passages
        top_passages, scores = assistant.retrieve_passages(question, top_k=5)
        
        # Génération de la nouvelle réponse
        new_answer = assistant.query_llama_api(question, top_passages, st.session_state.user_name)
        new_confidence = float(np.mean(scores)) if scores else 0.0
        
        # Mise à jour de l'historique
        st.session_state.history[index].update({
            "answer": new_answer,
            "timestamp": datetime.now().strftime("%H:%M"),
            "confidence": new_confidence,
            "passages_found": len(top_passages)
        })
        
        st.session_state.processing = False
        st.success("✅ Réponse régénérée !")
        time.sleep(1)
        st.rerun()

def render_typing_indicator():
    """Affiche l'indicateur de frappe"""
    st.markdown("""
    <div class="typing-indicator">
        <span>🤖 Medianet Assistant réfléchit...</span>
        <div class="typing-dots">
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_input_area():
    """Zone de saisie améliorée"""    
    # Gestion des questions en attente (depuis les boutons rapides)
    if "pending_question" in st.session_state:
        user_question = st.session_state.pending_question
        del st.session_state.pending_question
        process_user_question(user_question)
        return
    
    # Zone de saisie principale
    col1, col2 = st.columns([4, 1])
    
    with col1:
        user_input = st.text_input(
            "Votre message :",
            placeholder="Posez votre question sur Medianet... (ex: Quels sont vos services Internet ?)",
            key="main_input",
            label_visibility="collapsed"
        )
    
    with col2:
        send_clicked = st.button(
            "📤 Envoyer", 
            type="primary", 
            disabled=st.session_state.get("processing", False),
            use_container_width=True
        )
    
    # Traitement de l'envoi
    if send_clicked and user_input and not st.session_state.get("processing", False):
        # Éviter les doublons
        if user_input != st.session_state.get("last_processed_question", ""):
            process_user_question(user_input)
        else:
            st.warning("⚠️ Cette question a déjà été traitée. Posez une nouvelle question.")
    
    # Suggestions contextuelles
    if not st.session_state.history:
        st.markdown("""
        <div style="text-align: center; margin-top: 1rem; opacity: 0.7;">
            <small>💡 Suggestions : "Présentez Medianet", "Quels services proposez-vous ?", "Comment vous contacter ?"</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def process_user_question(question: str):
    """Traite une question utilisateur de manière sécurisée"""
    if not question or not question.strip():
        st.error("⚠️ Veuillez saisir une question valide.")
        return
    
    question = question.strip()
    
    # Éviter le retraitement
    if st.session_state.get("processing", False):
        st.warning("⏳ Traitement en cours, veuillez patienter...")
        return
    
    # Marquer comme en cours de traitement
    st.session_state.processing = True
    st.session_state.last_processed_question = question
    st.session_state.conversation_started = True
    
    # Afficher l'indicateur de frappe
    typing_placeholder = st.empty()
    with typing_placeholder.container():
        st.markdown("""
        <div class="typing-indicator">
            <span>🤖 Medianet Assistant analyse votre question...</span>
            <div class="typing-dots">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    try:
        # Simulation d'un délai réaliste
        time.sleep(2)
        
        # Récupération des passages pertinents
        top_passages, scores = assistant.retrieve_passages(question, top_k=5)
        
        # Génération de la réponse
        answer = assistant.query_llama_api(question, top_passages, st.session_state.user_name)
        
        # Calcul de la confiance
        confidence = float(np.mean(scores)) if scores else 0.0
        
        # Ajout à l'historique
        assistant.add_message_to_history(
            question=question,
            answer=answer,
            confidence=confidence,
            passages_count=len(top_passages)
        )
        
        # Nettoyage
        typing_placeholder.empty()
        st.session_state.processing = False
        
        # Log pour déboggage
        logger.info(f"Question traitée: {question[:50]}... | Confiance: {confidence:.2%}")
        
        # Recharger l'interface
        st.rerun()
        
    except Exception as e:
        logger.error(f"Erreur lors du traitement de la question: {e}")
        typing_placeholder.empty()
        st.session_state.processing = False
        st.error("❌ Une erreur s'est produite. Veuillez réessayer.")

# --- Footer ---
def render_footer():
    """Affiche le pied de page"""
    st.markdown("---")
    st.markdown(f"""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>🚀 <strong>Medianet Assistant Pro</strong> - Intelligence artificielle au service de vos projets</p>
        <p>💡 Propulsé par IA avancée • 🎨 Interface moderne • 📞 Support: support@medianet.tn</p>
        <small>Version 3.0 • Dernière mise à jour: {datetime.now().strftime("%d/%m/%Y")} • Session: {st.session_state.session_id[:8]}</small>
    </div>
    """, unsafe_allow_html=True)

# --- Exécution principale ---
if __name__ == "__main__":
    try:
        main()
        render_footer()
    except Exception as e:
        st.error(f"❌ Erreur critique de l'application: {e}")
        logger.error(f"Erreur critique: {e}")
        if st.button("🔄 Redémarrer l'application"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
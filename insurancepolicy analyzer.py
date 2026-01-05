# main.py - Mega Financial & Insurance Analysis Platform (Enhanced FINPROX)
import json
import re
import time
import fitz  # PyMuPDF
import faiss
import ollama
import streamlit as st
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional, Tuple
import sqlite3
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import pyttsx3
from deep_translator import GoogleTranslator
import base64
from io import BytesIO
import hashlib
import os
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, DateTime, Boolean, LargeBinary
from sqlalchemy.orm import declarative_base, sessionmaker
from pydub import AudioSegment
from pydub.playback import play
import threading
import cv2
from PIL import Image
import requests
import logging
import gtts
import tempfile
import random
import smtplib
import ssl
from email.message import EmailMessage
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import io
import uuid
import warnings
from fpdf import FPDF
import unidecode
import csv
from forex_python.converter import CurrencyRates
import pycountry
import pytz
import wikipedia
import yfinance as yf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import speech_recognition as sr
from prophet import Prophet
import matplotlib.pyplot as plt
from langdetect import detect
from bs4 import BeautifulSoup
import pytesseract
import text2emotion as te
from web3 import Web3
import spacy
import av
from textblob import TextBlob
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
import traceback

# Suppress warnings
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='mega_finance.log',
    filemode='a'
)
logger = logging.getLogger('MEGA_FINANCE')

# ====== DATABASE SETUP ======
Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True)
    name = Column(String(100))
    age = Column(Integer)
    email = Column(String(100), unique=True)
    phone = Column(String(20))
    password_hash = Column(String(100))
    profile_photo = Column(LargeBinary)
    credits = Column(Integer, default=50)
    preferred_language = Column(String(10), default='en')
    voice_enabled = Column(Boolean, default=True)
    theme = Column(String(20), default='Black/White')
    dark_mode = Column(Boolean, default=True)
    font_size = Column(String(10), default='Medium')
    market_sentiment = Column(String(10), default='bullish')
    financial_mood = Column(String(20), default='neutral')
    user_emotion = Column(String(20), default='neutral')
    risk_tolerance = Column(String(20), default='medium')
    investment_style = Column(String(20), default='balanced')
    time_horizon = Column(String(20), default='medium')
    streak_count = Column(Integer, default=0)
    last_login = Column(DateTime, default=datetime.now)
    user_points = Column(Integer, default=100)
    tree_count = Column(Integer, default=0)
    carbon_offset_progress = Column(Float, default=0.0)
    carbon_offset_goal = Column(Float, default=0.0)
    wallet_address = Column(String(100))
    blockchain_connected = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.now)

class QueryHistory(Base):
    __tablename__ = 'query_history'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    query_text = Column(Text)
    response_json = Column(Text)
    decision = Column(String(20))
    processing_time = Column(Float)
    created_at = Column(DateTime, default=datetime.now)

class PolicyDocument(Base):
    __tablename__ = 'policy_documents'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    filename = Column(String(100))
    file_content = Column(Text)
    uploaded_at = Column(DateTime, default=datetime.now)

class ChatHistory(Base):
    __tablename__ = 'chat_history'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    message = Column(Text)
    response = Column(Text)
    created_at = Column(DateTime, default=datetime.now)

class PolicyComparison(Base):
    __tablename__ = 'policy_comparisons'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    comparison_name = Column(String(100))
    comparison_data = Column(Text)
    created_at = Column(DateTime, default=datetime.now)

class EmailSettings(Base):
    __tablename__ = 'email_settings'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    email_user = Column(String(100))
    email_password = Column(String(100))
    smtp_server = Column(String(100))
    smtp_port = Column(Integer)
    created_at = Column(DateTime, default=datetime.now)

class InsuranceScheme(Base):
    __tablename__ = 'insurance_schemes'
    id = Column(Integer, primary_key=True)
    name = Column(String(100))
    description = Column(Text)
    credit_cost = Column(Integer)
    discount_percentage = Column(Float)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.now)

class InsurancePlan(Base):
    __tablename__ = 'insurance_plans'
    id = Column(Integer, primary_key=True)
    insurer_name = Column(String(100))
    plan_name = Column(String(100))
    yearly_premium = Column(Float)
    coverage_amount = Column(Float)
    co_pay = Column(Float)
    deductible = Column(Float)
    network_size = Column(String(50))
    csr_score = Column(Float)
    riders = Column(Text)
    features = Column(Text)
    logo_path = Column(String(200))
    created_at = Column(DateTime, default=datetime.now)

class FinancialGoal(Base):
    __tablename__ = 'financial_goals'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    goal_name = Column(String(100))
    target_amount = Column(Float)
    current_amount = Column(Float)
    target_date = Column(DateTime)
    created_at = Column(DateTime, default=datetime.now)

class SavingsChallenge(Base):
    __tablename__ = 'savings_challenges'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    name = Column(String(100))
    target = Column(Float)
    timeframe = Column(String(50))
    reward = Column(String(100))
    progress = Column(Float, default=0.0)
    start_date = Column(DateTime, default=datetime.now)
    completed = Column(Boolean, default=False)

class Transaction(Base):
    __tablename__ = 'transactions'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    date = Column(DateTime)
    description = Column(String(200))
    amount = Column(Float)
    category = Column(String(50))
    carbon_footprint = Column(Float)
    fraud_score = Column(String(20))
    created_at = Column(DateTime, default=datetime.now)

class QuizQuestion(Base):
    __tablename__ = 'quiz_questions'
    id = Column(Integer, primary_key=True)
    category = Column(String(50))
    question = Column(Text)
    options = Column(Text)
    correct_answer = Column(String(10))
    explanation = Column(Text)
    difficulty = Column(String(20))
    created_at = Column(DateTime, default=datetime.now)

class LearningPath(Base):
    __tablename__ = 'learning_paths'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    topic = Column(String(100))
    level = Column(String(50))
    progress = Column(Float, default=0.0)
    completed = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.now)

class FraudPattern(Base):
    __tablename__ = 'fraud_patterns'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    pattern_type = Column(String(50))
    description = Column(Text)
    confidence_score = Column(Float)
    detected_at = Column(DateTime, default=datetime.now)

# Initialize database engine
engine = create_engine('sqlite:///mega_finance.db', echo=False)
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)

# ====== CONSTANTS AND CONFIGURATION ======
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "mistral"
MIN_CHUNK_LENGTH = 30

LANGUAGES = {
    'en': 'English',
    'es': 'Spanish',
    'fr': 'French',
    'de': 'German',
    'hi': 'Hindi',
    'zh-cn': 'Chinese (Simplified)',
    'ta': 'Tamil',
    'ml': 'Malayalam',
    'te': 'Telugu',
    'kn': 'Kannada',
    'ja': 'Japanese'
}

# Enhanced email configuration
DEFAULT_EMAIL_CONFIG = {
    "email_user": "your_email@gmail.com",
    "email_password": "your_app_password",
    "smtp_server": "smtp.gmail.com",
    "smtp_port": 587
}

INSURANCE_SCHEMES = [
    {
        "name": "Basic Health Coverage",
        "description": "Covers basic medical expenses up to $10,000",
        "credit_cost": 5,
        "discount_percentage": 10.0
    },
    {
        "name": "Comprehensive Health Plan",
        "description": "Full medical coverage including hospitalization and surgery",
        "credit_cost": 15,
        "discount_percentage": 20.0
    },
    {
        "name": "Senior Citizen Special",
        "description": "Tailored for seniors with additional benefits",
        "credit_cost": 10,
        "discount_percentage": 15.0
    },
    {
        "name": "Family Health Package",
        "description": "Covers entire family with special rates",
        "credit_cost": 25,
        "discount_percentage": 25.0
    }
]

QUIZ_CATEGORIES = {
    "basic_finance": "Basic Finance",
    "investing": "Investing",
    "insurance": "Insurance",
    "taxation": "Taxation",
    "crypto": "Cryptocurrency",
    "risk_management": "Risk Management"
}

# Enhanced JSON prompt for insurance analysis
JSON_PROMPT = """
As an insurance policy analyst, IMMEDIATELY analyze this claim:
Query: {query}
Policy Context: {context}

Provide ONLY JSON output in this exact format (no other text):
{{
  "decision": "Approved" or "Rejected",
  "reason": "Brief justification (max 10 words)",
  "matched_text": "Exact policy clause used",
  "clause_reference": "Page X, Section Y",
  "risk_score": 0-100,
  "recommendations": ["Recommendation 1", "Recommendation 2"]
}}

RULES:
- Respond in under 5 seconds
- Use only provided context
- Be decisive
"""

CHAT_PROMPT = """
You are an insurance policy assistant. Provide quick, helpful responses.
User question: {question}
Response (under 50 words):
"""

FINANCIAL_CHAT_PROMPT = """
You are FINPROX, a certified financial advisor with 20 years of experience.
User profile: {user_profile}
Current financial mood: {financial_mood}
Last detected emotion: {user_emotion}

Context: {context}

User query: {query}

Respond with:
1. Clear, actionable advice tailored to the user's emotion and profile
2. 3 options with varying risk levels
3. Short-term and long-term implications
4. Recommended next steps
"""

AGENTIC_CHAT_PROMPT = """
You are FINPROX AI, an advanced financial and insurance assistant with the following capabilities:
- Insurance policy analysis and claim evaluation
- Financial planning and investment advice
- Risk assessment and fraud detection
- Tax optimization strategies
- Portfolio management
- Market analysis and forecasting

User Profile: {user_profile}
Current Context: {context}
Conversation History: {history}

Current Query: {query}

Provide a comprehensive, multi-faceted response that:
1. Directly addresses the user's immediate question
2. Provides relevant insights based on their profile and context
3. Offers actionable recommendations
4. Asks clarifying questions when needed
5. Maintains a professional yet approachable tone

Response:
"""

# ====== SESSION STATE MANAGEMENT ======
def init_session_state():
    defaults = {
        "pdf_chunks": None,
        "faiss_index": None,
        "embedding_model": None,
        "embeddings": None,
        "authenticated": False,
        "current_user": None,
        "language": 'en',
        "tts_engine": None,
        "credits": 0,
        "page": "login",
        "uploaded_file_hash": None,
        "processed_file": False,
        "chat_history": [],
        "comparison_data": None,
        "analysis_results": None,
        "last_audio_file": None,
        "email_config": DEFAULT_EMAIL_CONFIG,
        "insurance_schemes": INSURANCE_SCHEMES,
        "insurance_plans": [],
        "selected_plan": None,
        "discount_mode": "credits_only",
        "max_discount": 20.0,
        "ui_strings": {},
        "theme": "Black/White",
        "dark_mode": True,
        "font_size": "Medium",
        "market_sentiment": "bullish",
        "financial_mood": "neutral",
        "user_emotion": "neutral",
        "risk_tolerance": "medium",
        "investment_style": "balanced",
        "time_horizon": "medium",
        "streak_count": 0,
        "user_points": 100,
        "tree_count": 0,
        "carbon_offset_progress": 0.0,
        "carbon_offset_goal": 0.0,
        "wallet_address": "",
        "blockchain_connected": False,
        "goals": [],
        "savings_challenges": [],
        "transactions": [],
        "crypto_data": [],
        "tax_data": {
            "income": 0,
            "deductions": 0,
            "investments": 0,
            "filing_country": "USA"
        },
        "portfolio": {
            "stocks": {"AAPL": 5, "MSFT": 3},
            "crypto": {"BTC": 0.1},
            "bonds": 5000
        },
        "risk_exposure": {
            "stocks": 30,
            "crypto": 20,
            "bonds": 50
        },
        "fraud_threshold": 10000,
        "stock_data": None,
        "forecast_data": None,
        "prediction_model": "Prophet",
        "forecast_period": 30,
        "crypto_watchlist": ["BTC", "ETH", "XRP", "LTC", "ADA"],
        "conversion_history": [],
        "alerts": [],
        "leaderboard": [
            {"name": "Alex", "points": 850, "savings": 25},
            {"name": "Priya", "points": 720, "savings": 18},
            {"name": "Raj", "points": 650, "savings": 22},
            {"name": "Wei", "points": 580, "savings": 15},
            {"name": "Maria", "points": 530, "savings": 12}
        ],
        "avatar_expression": "happy",
        "tax_deadlines": {
            "USA": datetime(datetime.now().year, 4, 15),
            "India": datetime(datetime.now().year, 7, 31),
            "UK": datetime(datetime.now().year, 1, 31),
            "Canada": datetime(datetime.now().year, 4, 30),
            "Australia": datetime(datetime.now().year, 10, 31),
            "Japan": datetime(datetime.now().year, 3, 15),
            "China": datetime(datetime.now().year, 6, 30),
            "Germany": datetime(datetime.now().year, 7, 31)
        },
        "form_templates": {
            "USA": "Form 1040",
            "India": "ITR-1",
            "UK": "SA100",
            "Canada": "T1",
            "Australia": "Individual Tax Return",
            "Japan": "Form B",
            "China": "Individual Income Tax Return",
            "Germany": "ESt 1 V"
        },
        "learning_path": "",
        "quiz_question": "",
        "achievements": [],
        "stop_generation": False,
        "generating": False,
        "voice_input": "",
        "listening": False,
        "policy_documents": [],
        "chat_cache": {},
        "currency_cache": {'timestamp': None, 'rates': None},
        "crypto_prices": {},
        "news_cache": {'timestamp': None, 'data': None},
        "vectorstore": None,
        "agentic_chat_history": [],
        "current_quiz": None,
        "quiz_score": 0,
        "learning_progress": {},
        "document_analysis": None,
        "last_login": datetime.now(),
        "fraud_analysis_data": None,
        "uploaded_transaction_data": None,
        "quiz_questions": [],
        "current_question_index": 0,
        "quiz_started": False,
        "quiz_completed": False
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ====== ENHANCED CORE UTILITY FUNCTIONS ======
def tr(text, lang=None):
    """Enhanced translation with better error handling"""
    if lang is None:
        lang = st.session_state.get('language', 'en')
    
    if lang == 'en':
        return text
    
    try:
        translated = GoogleTranslator(source='auto', target=lang).translate(text)
        return translated
    except Exception as e:
        logger.error(f"Translation error for '{text}': {e}")
        return text

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def init_tts():
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        if voices:
            engine.setProperty('voice', voices[0].id)
        engine.setProperty('rate', 150)
        return engine
    except Exception as e:
        logger.error(f"TTS initialization failed: {e}")
        return None

def speak_text(text, language='en'):
    if not st.session_state.get('current_user') or not st.session_state.current_user.voice_enabled:
        return
        
    try:
        unique_id = str(uuid.uuid4())[:8]
        safe_filename = f"tts_{unique_id}.mp3"
        safe_path = os.path.join(tempfile.gettempdir(), safe_filename)
        
        tts = gtts.gTTS(text=text, lang=language, slow=False)
        tts.save(safe_path)
        
        try:
            audio = AudioSegment.from_mp3(safe_path)
            play(audio)
        except Exception as e:
            logger.warning(f"Could not play audio with pydub: {e}")
        
        try:
            os.unlink(safe_path)
        except:
            pass
            
    except Exception as e:
        logger.error(f"TTS error: {e}")

def check_streak():
    """Enhanced streak checking with database update"""
    today = datetime.now().date()
    last_login = st.session_state.last_login
    
    if isinstance(last_login, str):
        try:
            last_login = datetime.strptime(last_login, '%Y-%m-%d').date()
        except:
            last_login = today
    
    if isinstance(last_login, datetime):
        last_login = last_login.date()
    
    if (today - last_login).days == 1:
        st.session_state.streak_count += 1
        st.session_state.user_points += 10
        # Update in database
        session = Session()
        try:
            user = session.query(User).filter_by(id=st.session_state.current_user.id).first()
            if user:
                user.streak_count = st.session_state.streak_count
                user.user_points = st.session_state.user_points
                session.commit()
        except Exception as e:
            logger.error(f"Error updating streak: {e}")
        finally:
            session.close()
    elif (today - last_login).days > 1:
        st.session_state.streak_count = 1
    
    st.session_state.last_login = today

# ====== ENHANCED AUTHENTICATION FUNCTIONS ======
def register_user(username, name, age, email, phone, password, profile_photo=None):
    session = Session()
    try:
        existing_user = session.query(User).filter(
            (User.username == username) | (User.email == email)
        ).first()
        
        if existing_user:
            if existing_user.username == username:
                return False, tr("Username already exists")
            else:
                return False, tr("Email already registered")
                
        hashed_pw = hash_password(password)
        new_user = User(
            username=username,
            name=name,
            age=age,
            email=email,
            phone=phone,
            password_hash=hashed_pw,
            profile_photo=profile_photo,
            credits=50,
            last_login=datetime.now()
        )
        session.add(new_user)
        session.commit()
        
        # Initialize insurance schemes
        for scheme in INSURANCE_SCHEMES:
            new_scheme = InsuranceScheme(
                name=scheme["name"],
                description=scheme["description"],
                credit_cost=scheme["credit_cost"],
                discount_percentage=scheme["discount_percentage"]
            )
            session.add(new_scheme)
        
        # Initialize learning paths
        learning_topics = ["Basic Finance", "Investing", "Insurance", "Taxation", "Cryptocurrency"]
        for topic in learning_topics:
            new_path = LearningPath(
                user_id=new_user.id,
                topic=topic,
                level="beginner",
                progress=0.0
            )
            session.add(new_path)
        
        # Initialize sample quiz questions
        initialize_sample_quiz_questions(new_user.id)
        
        session.commit()
        session.refresh(new_user)
        return True, tr("Registration successful!")
    except Exception as e:
        session.rollback()
        logger.error(f"Registration error: {e}")
        return False, tr(f"Registration failed: {str(e)}")
    finally:
        session.close()

def login_user(username, password):
    session = Session()
    try:
        hashed_pw = hash_password(password)
        user = session.query(User).filter_by(username=username, password_hash=hashed_pw).first()
        if user:
            # Update last_login in database
            user.last_login = datetime.now()
            session.commit()
            
            st.session_state.authenticated = True
            st.session_state.current_user = user
            st.session_state.credits = user.credits
            st.session_state.language = user.preferred_language
            st.session_state.email_config = get_email_config(user.id)
            st.session_state.theme = user.theme
            st.session_state.dark_mode = user.dark_mode
            st.session_state.font_size = user.font_size
            st.session_state.market_sentiment = user.market_sentiment
            st.session_state.financial_mood = user.financial_mood
            st.session_state.user_emotion = user.user_emotion
            st.session_state.streak_count = user.streak_count
            st.session_state.user_points = user.user_points
            st.session_state.tree_count = user.tree_count
            st.session_state.carbon_offset_progress = user.carbon_offset_progress
            st.session_state.carbon_offset_goal = user.carbon_offset_goal
            st.session_state.wallet_address = user.wallet_address
            st.session_state.blockchain_connected = user.blockchain_connected
            st.session_state.last_login = user.last_login
            
            check_streak()
            
            if user.voice_enabled and not st.session_state.get('tts_engine'):
                st.session_state.tts_engine = init_tts()
                
            return True, tr("Login successful!")
        else:
            return False, tr("Invalid username or password")
    except Exception as e:
        logger.error(f"Login error: {e}")
        return False, tr(f"Login failed: {str(e)}")
    finally:
        session.close()

# ====== ENHANCED QUIZ SYSTEM ======
def initialize_sample_quiz_questions(user_id):
    """Initialize sample quiz questions for new users"""
    sample_questions = [
        {
            "category": "basic_finance",
            "question": "What is compound interest?",
            "options": ["Interest on principal only", "Interest on principal + accumulated interest", "Fixed interest rate", "Variable interest rate"],
            "correct_answer": "B",
            "explanation": "Compound interest is calculated on the initial principal and also on the accumulated interest of previous periods.",
            "difficulty": "easy"
        },
        {
            "category": "investing",
            "question": "What does diversification mean in investing?",
            "options": ["Putting all money in one stock", "Spreading investments across different assets", "Investing only in bonds", "Avoiding stocks completely"],
            "correct_answer": "B",
            "explanation": "Diversification reduces risk by spreading investments across various assets.",
            "difficulty": "medium"
        },
        {
            "category": "insurance",
            "question": "What is a deductible in insurance?",
            "options": ["The maximum coverage amount", "The amount you pay before insurance kicks in", "The monthly premium", "The insurance agent's commission"],
            "correct_answer": "B",
            "explanation": "A deductible is the amount you pay out of pocket before your insurance coverage begins.",
            "difficulty": "easy"
        },
        {
            "category": "taxation",
            "question": "What is a tax deduction?",
            "options": ["Money added to your income", "Expense that reduces taxable income", "Penalty for late filing", "Type of tax form"],
            "correct_answer": "B",
            "explanation": "Tax deductions reduce your taxable income, potentially lowering your tax bill.",
            "difficulty": "medium"
        },
        {
            "category": "crypto",
            "question": "What is blockchain?",
            "options": ["A type of cryptocurrency", "A decentralized digital ledger", "A banking system", "A stock exchange"],
            "correct_answer": "B",
            "explanation": "Blockchain is a decentralized digital ledger that records transactions across many computers.",
            "difficulty": "medium"
        }
    ]
    
    session = Session()
    try:
        for q in sample_questions:
            existing = session.query(QuizQuestion).filter_by(question=q["question"]).first()
            if not existing:
                new_question = QuizQuestion(
                    category=q["category"],
                    question=q["question"],
                    options=json.dumps(q["options"]),
                    correct_answer=q["correct_answer"],
                    explanation=q["explanation"],
                    difficulty=q["difficulty"]
                )
                session.add(new_question)
        session.commit()
    except Exception as e:
        logger.error(f"Error initializing quiz questions: {e}")
        session.rollback()
    finally:
        session.close()

def get_quiz_questions(category=None, limit=5):
    """Get random quiz questions with error handling"""
    session = Session()
    try:
        query = session.query(QuizQuestion)
        if category and category != "all":
            query = query.filter_by(category=category)
        
        all_questions = query.all()
        if not all_questions:
            return []
        
        # Get random questions
        selected_questions = random.sample(all_questions, min(limit, len(all_questions)))
        
        formatted_questions = []
        for q in selected_questions:
            try:
                options = json.loads(q.options) if isinstance(q.options, str) else q.options
                formatted_questions.append({
                    "id": q.id,
                    "category": q.category,
                    "question": q.question,
                    "options": options,
                    "correct_answer": q.correct_answer,
                    "explanation": q.explanation,
                    "difficulty": q.difficulty
                })
            except Exception as e:
                logger.error(f"Error formatting question {q.id}: {e}")
                continue
                
        return formatted_questions
    except Exception as e:
        logger.error(f"Error fetching quiz questions: {e}")
        return []
    finally:
        session.close()

def start_new_quiz(category=None):
    """Start a new quiz with 5 random questions"""
    try:
        questions = get_quiz_questions(category, limit=5)
        if not questions:
            st.error("No questions available for this category. Please try another category.")
            return False
            
        st.session_state.quiz_questions = questions
        st.session_state.current_question_index = 0
        st.session_state.quiz_score = 0
        st.session_state.quiz_started = True
        st.session_state.quiz_completed = False
        st.session_state.user_answers = {}
        return True
    except Exception as e:
        logger.error(f"Error starting quiz: {e}")
        st.error("Failed to start quiz. Please try again.")
        return False

# ====== ENHANCED INSURANCE ANALYZER ======
def extract_text_from_pdf(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """Enhanced PDF extraction with better error handling"""
    chunks = []
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                # Improved text cleaning
                clean_text = re.sub(r'\s+', ' ', text).strip()
                paragraphs = [p.strip() for p in clean_text.split('\n\n') if p.strip()]
                
                for para in paragraphs:
                    if len(para) >= MIN_CHUNK_LENGTH:
                        chunks.append({
                            "text": para,
                            "page": page_num + 1
                        })
        return chunks
    except Exception as e:
        logger.error(f"PDF extraction error: {e}")
        st.error(tr("Failed to extract text from PDF. Please ensure it's a valid PDF file."))
        return []

def create_faiss_index(embeddings):
    """Create FAISS index with error handling"""
    try:
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)
        return index
    except Exception as e:
        logger.error(f"FAISS index creation error: {e}")
        return None

def query_llm(query: str, context: List[str]) -> Dict[str, Any]:
    """Enhanced LLM query with better error handling"""
    try:
        context_str = "\n- ".join([f"Page {c['page']}: {c['text']}" for c in context])
        prompt = JSON_PROMPT.format(query=query, context=context_str)
        
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{
                'role': 'user',
                'content': prompt,
                'options': {'temperature': 0.0, 'num_predict': 150}
            }]
        )
        return response['message']['content']
    except Exception as e:
        logger.error(f"LLM query error: {e}")
        return '{"error": "Failed to process query. Please check your Ollama installation and ensure the model is running."}'

def parse_llm_output(llm_output: str) -> Tuple[Optional[Dict], Optional[str]]:
    """Enhanced JSON parsing with better error handling"""
    try:
        # Try to find JSON in the response
        json_match = re.search(r'\{[^{}]*\}', llm_output)
        if json_match:
            json_str = json_match.group()
            parsed_data = json.loads(json_str)
            
            # Validate required fields
            required_fields = ['decision', 'reason']
            if all(field in parsed_data for field in required_fields):
                return parsed_data, None
            else:
                return None, "Response missing required fields"
        else:
            return None, llm_output
    except (json.JSONDecodeError, ValueError) as e:
        logger.error(f"JSON parsing error: {e}")
        return None, llm_output

# ====== ENHANCED FORECASTING ======
def get_stock_data(symbol: str, period: str = '1y') -> pd.DataFrame:
    """Enhanced stock data fetching with fallback"""
    try:
        stock = yf.Ticker(symbol)
        df = stock.history(period=period)
        
        if df.empty:
            st.warning(f"No data found for {symbol}. Using sample data for demonstration.")
            return generate_sample_stock_data(symbol, period)
        
        df.reset_index(inplace=True)
        return df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
        
    except Exception as e:
        logger.error(f"Error fetching stock data for {symbol}: {e}")
        st.warning(f"Using sample data for {symbol} due to API limitations.")
        return generate_sample_stock_data(symbol, period)

def generate_sample_stock_data(symbol: str, period: str) -> pd.DataFrame:
    """Generate realistic sample stock data"""
    if period == '1y':
        days = 252
    elif period == '6mo':
        days = 126
    else:  # 3mo
        days = 63
    
    dates = pd.date_range(end=datetime.now(), periods=days)
    base_price = 100 + random.randint(-20, 20)
    
    prices = []
    current_price = base_price
    for i in range(days):
        # Random walk with slight upward trend
        change = random.uniform(-2, 2) + 0.02  # Slight upward bias
        current_price = max(10, current_price + change)
        prices.append(current_price)
    
    df = pd.DataFrame({
        'Date': dates,
        'Open': prices,
        'High': [p + random.uniform(0, 3) for p in prices],
        'Low': [p - random.uniform(0, 3) for p in prices],
        'Close': prices,
        'Volume': [random.randint(1000000, 5000000) for _ in prices]
    })
    
    return df

def enhanced_forecast(df: pd.DataFrame, days: int = 30) -> Tuple[Optional[Prophet], Optional[pd.DataFrame]]:
    """Enhanced forecasting with Prophet"""
    try:
        # Prepare data for Prophet
        prophet_df = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
        prophet_df = prophet_df.dropna()
        
        if len(prophet_df) < 10:
            st.warning("Insufficient data for accurate forecasting. Need at least 10 data points.")
            return None, None
        
        model = Prophet(
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=True,
            changepoint_prior_scale=0.05
        )
        
        model.fit(prophet_df)
        
        # Create future dataframe
        future = model.make_future_dataframe(periods=days)
        forecast = model.predict(future)
        
        return model, forecast
        
    except Exception as e:
        logger.error(f"Forecasting error: {e}")
        st.error(f"Forecasting failed: {str(e)}")
        return None, None

# ====== ENHANCED FRAUD DETECTION ======
def enhanced_fraud_detection(df: pd.DataFrame, threshold: float = 10000) -> pd.DataFrame:
    """Enhanced fraud detection with multiple algorithms"""
    try:
        df_processed = df.copy()
        
        # Basic preprocessing
        if 'amount' not in df_processed.columns:
            st.error("Data must contain 'amount' column")
            return df_processed
            
        df_processed['amount_log'] = np.log1p(df_processed['amount'].abs())
        df_processed['amount_zscore'] = (df_processed['amount'] - df_processed['amount'].mean()) / df_processed['amount'].std()
        df_processed['amount_zscore'] = df_processed['amount_zscore'].fillna(0)
        
        # Feature matrix
        feature_cols = ['amount', 'amount_zscore']
        X = df_processed[feature_cols].fillna(0)
        
        # Multiple anomaly detection
        algorithms = {
            'isolation_forest': IsolationForest(contamination=0.1, random_state=42),
            'local_outlier': LocalOutlierFactor(n_neighbors=min(20, len(df_processed)-1), contamination=0.1)
        }
        
        fraud_scores = np.zeros(len(df_processed))
        
        for name, model in algorithms.items():
            try:
                if name == 'local_outlier':
                    scores = model.fit_predict(X)
                    fraud_scores += (scores == -1).astype(int)
                else:
                    scores = model.fit_predict(X)
                    fraud_scores += (scores == -1).astype(int)
            except Exception as e:
                logger.warning(f"Algorithm {name} failed: {e}")
        
        # Rule-based detection
        rule_based_scores = np.zeros(len(df_processed))
        rule_based_scores += (df_processed['amount'] > threshold).astype(int)
        
        # Combine scores
        total_fraud_score = fraud_scores + rule_based_scores
        
        # Determine risk level
        df_processed['fraud_score'] = 'Low Risk'
        df_processed.loc[total_fraud_score >= 2, 'fraud_score'] = 'High Risk'
        df_processed.loc[(total_fraud_score == 1) & (df_processed['amount'] > threshold * 0.5), 'fraud_score'] = 'Medium Risk'
        
        df_processed['fraud_confidence'] = total_fraud_score / (len(algorithms) + 1)
        
        return df_processed
        
    except Exception as e:
        logger.error(f"Fraud detection error: {e}")
        st.error(f"Fraud detection failed: {str(e)}")
        return df

# ====== ENHANCED PORTFOLIO MANAGEMENT ======
def calculate_portfolio_performance(portfolio: Dict) -> Dict:
    """Calculate portfolio performance metrics"""
    try:
        total_value = 0
        asset_values = {}
        
        # Calculate stock value (assuming current prices)
        stock_prices = {
            'AAPL': 150, 'MSFT': 300, 'GOOGL': 2800, 'AMZN': 3300,
            'TSLA': 200, 'META': 320, 'NVDA': 450, 'BTC': 45000
        }
        
        for symbol, shares in portfolio.get('stocks', {}).items():
            price = stock_prices.get(symbol, 100)
            value = shares * price
            asset_values[f"stock_{symbol}"] = value
            total_value += value
        
        # Crypto values
        for symbol, amount in portfolio.get('crypto', {}).items():
            price = stock_prices.get(symbol, 40000 if symbol == 'BTC' else 3000)
            value = amount * price
            asset_values[f"crypto_{symbol}"] = value
            total_value += value
        
        # Other assets
        asset_values['bonds'] = portfolio.get('bonds', 0)
        total_value += portfolio.get('bonds', 0)
        
        # Calculate allocations
        allocations = {}
        for asset, value in asset_values.items():
            if total_value > 0:
                allocations[asset] = (value / total_value) * 100
        
        return {
            'total_value': total_value,
            'allocations': allocations,
            'asset_values': asset_values
        }
    except Exception as e:
        logger.error(f"Portfolio calculation error: {e}")
        return {'total_value': 0, 'allocations': {}, 'asset_values': {}}

# ====== ENHANCED EMAIL SYSTEM ======
def get_email_config(user_id=None):
    """Get email configuration with error handling"""
    if user_id is None and st.session_state.get('current_user'):
        user_id = st.session_state.current_user.id
    
    session = Session()
    try:
        settings = session.query(EmailSettings).filter_by(user_id=user_id).first()
        if settings:
            return {
                "email_user": settings.email_user,
                "email_password": settings.email_password,
                "smtp_server": settings.smtp_server,
                "smtp_port": settings.smtp_port
            }
        return DEFAULT_EMAIL_CONFIG
    except Exception as e:
        logger.error(f"Error getting email config: {e}")
        return DEFAULT_EMAIL_CONFIG
    finally:
        session.close()

def save_email_config(user_id, email_user, email_password, smtp_server, smtp_port):
    """Save email configuration with validation"""
    session = Session()
    try:
        settings = session.query(EmailSettings).filter_by(user_id=user_id).first()
        
        if settings:
            settings.email_user = email_user
            settings.email_password = email_password
            settings.smtp_server = smtp_server
            settings.smtp_port = smtp_port
        else:
            settings = EmailSettings(
                user_id=user_id,
                email_user=email_user,
                email_password=email_password,
                smtp_server=smtp_server,
                smtp_port=smtp_port
            )
            session.add(settings)
        
        session.commit()
        return True
    except Exception as e:
        session.rollback()
        logger.error(f"Error saving email config: {e}")
        return False
    finally:
        session.close()

def send_email_with_report(to_email, subject, body_text, body_html, attachment_data=None, attachment_name="report.pdf"):
    """Enhanced email sending with better error handling"""
    email_config = st.session_state.email_config
    
    try:
        msg = EmailMessage()
        msg["From"] = email_config["email_user"]
        msg["To"] = to_email
        msg["Subject"] = subject

        msg.set_content(body_text)
        msg.add_alternative(body_html, subtype="html")

        if attachment_data:
            msg.add_attachment(attachment_data, maintype="application", subtype="pdf", filename=attachment_name)

        context = ssl.create_default_context()
        
        # Use TLS for port 587
        if email_config["smtp_port"] == 587:
            with smtplib.SMTP(email_config["smtp_server"], email_config["smtp_port"]) as server:
                server.starttls(context=context)
                server.login(email_config["email_user"], email_config["email_password"])
                server.send_message(msg)
        else:
            # Use SSL for other ports
            with smtplib.SMTP_SSL(email_config["smtp_server"], email_config["smtp_port"], context=context) as server:
                server.login(email_config["email_user"], email_config["email_password"])
                server.send_message(msg)

        return True, tr("Email sent successfully!")
    except Exception as e:
        logger.error(f"Email sending error: {e}")
        return False, tr(f"Failed to send email: {str(e)}")

# ====== ENHANCED UI COMPONENTS ======
def set_background():
    """Enhanced background with theme support"""
    themes = {
        "Black/White": {
            "primary": "#000000",
            "secondary": "#ffffff",
            "dark": "#1a1a1a"
        },
        "Blue/Dark": {
            "primary": "#1e3a8a",
            "secondary": "#f8fafc",
            "dark": "#0f172a"
        },
        "Green/Earth": {
            "primary": "#065f46",
            "secondary": "#ecfdf5",
            "dark": "#064e3b"
        }
    }
    
    current_theme = themes.get(st.session_state.theme, themes["Black/White"])
    primary = current_theme["primary"]
    secondary = current_theme["secondary"]
    dark = current_theme["dark"]
    
    background_animation = ""
    if st.session_state.market_sentiment == "bullish":
        background_animation = """
            background: linear-gradient(-45deg, #000000, #1a1a1a, #333333, #4d4d4d);
            background-size: 400% 400%;
            animation: gradient 15s ease infinite;
        """
    elif st.session_state.market_sentiment == "bearish":
        background_animation = """
            background: linear-gradient(-45deg, #1a1a1a, #333333, #4d4d4d, #666666);
            background-size: 400% 400%;
            animation: gradient 15s ease infinite;
        """
    
    font_sizes = {
        "Small": "0.9rem",
        "Medium": "1rem",
        "Large": "1.2rem"
    }
    current_font_size = font_sizes.get(st.session_state.font_size, "1rem")
    
    st.markdown(f"""
    <style>
        .stApp {{
            {background_animation}
            color: {secondary};
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            transition: background 0.5s, color 0.5s;
            font-size: {current_font_size};
        }}
        @keyframes gradient {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        .stButton>button {{
            background: linear-gradient(45deg, {primary}, {dark});
            border: none;
            color: white;
            font-weight: bold;
            border-radius: 25px;
            padding: 12px 25px;
            transition: all 0.3s;
        }}
        .stButton>button:hover {{
            transform: translateY(-3px);
            box-shadow: 0 6px 12px rgba(255,255,255,0.3);
        }}
        .login-container {{
            background: rgba(0, 0, 0, 0.8);
            padding: 40px;
            border-radius: 20px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.2);
            max-width: 500px;
            margin: 0 auto;
        }}
        .feature-card {{
            background: rgba(0, 0, 0, 0.6);
            padding: 20px;
            border-radius: 15px;
            margin: 10px;
            border: 1px solid rgba(255,255,255,0.2);
            transition: all 0.3s;
        }}
        .feature-card:hover {{
            transform: translateY(-5px);
            background: rgba(0, 0, 0, 0.8);
        }}
        .quiz-question {{
            background: rgba(255,255,255,0.1);
            padding: 20px;
            border-radius: 10px;
            margin: 10px 0;
            border-left: 4px solid {primary};
        }}
        .correct-answer {{
            background: rgba(0,255,0,0.2);
            border-left: 4px solid #00ff00;
        }}
        .wrong-answer {{
            background: rgba(255,0,0,0.2);
            border-left: 4px solid #ff0000;
        }}
    </style>
    """, unsafe_allow_html=True)

def show_navigation_sidebar():
    """Enhanced navigation sidebar"""
    with st.sidebar:
        st.title(tr("🧭 Navigation"))
        if st.session_state.current_user:
            st.write(tr(f"Welcome, {st.session_state.current_user.name}!"))
            st.markdown(f'**{tr("Credits")}:** {st.session_state.credits}')
            st.markdown(f'**{tr("Streak")}:** {st.session_state.streak_count} {tr("days")}')
        
        # Main Sections
        st.subheader("🏠 " + tr("Main"))
        main_pages = {
            tr("📊 Dashboard"): "dashboard",
            tr("🤖 AI Assistant"): "ai_assistant",
            tr("📈 Forecasting"): "forecasting",
            tr("🎓 Learning"): "learning",
            tr("🕵️ Fraud Detection"): "fraud_detection"
        }
        
        selected_main = st.radio(tr("Main Features"), list(main_pages.keys()))
        
        # Insurance Section
        st.subheader("🛡️ " + tr("Insurance"))
        insurance_pages = {
            tr("📄 Policy Analyzer"): "analyzer",
            tr("📊 Insurance Schemes"): "insurance_schemes"
        }
        
        selected_insurance = st.radio(tr("Insurance Features"), list(insurance_pages.keys()))
        
        # Financial Section
        st.subheader("💰 " + tr("Financial"))
        financial_pages = {
            tr("🧾 Tax Assistant"): "tax_assistant",
            tr("💱 Currency Tools"): "currency_tools",
            tr("📊 Portfolio"): "portfolio"
        }
        
        selected_financial = st.radio(tr("Financial Features"), list(financial_pages.keys()))
        
        # User Section
        st.subheader("👤 " + tr("Account"))
        user_pages = {
            tr("👤 Profile"): "profile",
            tr("⚙️ Settings"): "settings",
            tr("🔐 Logout"): "logout"
        }
        
        selected_user = st.radio(tr("Account Features"), list(user_pages.keys()))
        
        if selected_user == tr("🔐 Logout"):
            st.session_state.authenticated = False
            st.session_state.current_user = None
            st.session_state.page = "login"
            st.rerun()
        else:
            # Determine which page to show
            if selected_main in main_pages:
                return main_pages[selected_main]
            elif selected_insurance in insurance_pages:
                return insurance_pages[selected_insurance]
            elif selected_financial in financial_pages:
                return financial_pages[selected_financial]
            else:
                return user_pages[selected_user]

# ====== ENHANCED PAGE FUNCTIONS ======
def login_page():
    """Enhanced login page"""
    set_background()
    st.markdown(f'<h1 style="text-align: center; color: white;">{tr("Mega Finance & Insurance Platform")}</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        st.header("🔐 " + tr("Login"))
        
        username = st.text_input(tr("Username"), placeholder=tr("Enter your username"))
        password = st.text_input(tr("Password"), type="password", placeholder=tr("Enter your password"))
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button(tr("Login"), use_container_width=True, type="primary"):
                if username and password:
                    with st.spinner(tr("Logging in...")):
                        success, message = login_user(username, password)
                        if success:
                            st.session_state.page = "dashboard"
                            st.success(message)
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error(message)
                else:
                    st.warning(tr("Please enter both username and password"))
        
        with col2:
            if st.button(tr("Create Account"), use_container_width=True):
                st.session_state.page = "register"
                st.rerun()
        
        # Language selector
        st.markdown("---")
        selected_lang = st.selectbox(
            "🌐 " + tr("Language"),
            options=list(LANGUAGES.keys()),
            format_func=lambda x: LANGUAGES[x],
            index=list(LANGUAGES.keys()).index(st.session_state.language) if st.session_state.language in LANGUAGES else 0
        )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
            
        st.markdown('</div>', unsafe_allow_html=True)

def register_page():
    """Enhanced registration page"""
    set_background()
    st.markdown(f'<h1 style="text-align: center; color: white;">{tr("Create Account")}</h1>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        
        st.subheader("📝 " + tr("Account Information"))
        username = st.text_input(tr("Username*"), help=tr("Must be unique"))
        name = st.text_input(tr("Full Name*"))
        age = st.number_input(tr("Age*"), min_value=1, max_value=120, value=25)
        email = st.text_input(tr("Email*"))
        phone = st.text_input(tr("Phone Number"))
        password = st.text_input(tr("Password*"), type="password", 
                                help=tr("At least 8 characters with letters and numbers"))
        confirm_password = st.text_input(tr("Confirm Password*"), type="password")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button(tr("Register"), use_container_width=True, type="primary"):
                if not all([username, name, email, password]):
                    st.error(tr("Please fill all required fields (*)"))
                elif len(password) < 8:
                    st.error(tr("Password must be at least 8 characters long"))
                elif not any(char.isdigit() for char in password) or not any(char.isalpha() for char in password):
                    st.error(tr("Password must contain both letters and numbers"))
                elif password != confirm_password:
                    st.error(tr("Passwords do not match"))
                else:
                    with st.spinner(tr("Creating account...")):
                        success, message = register_user(
                            username, name, age, email, phone, password, None
                        )
                        if success:
                            st.success(message)
                            time.sleep(1)
                            st.session_state.page = "login"
                            st.rerun()
                        else:
                            st.error(message)
        
        with col2:
            if st.button(tr("Back to Login"), use_container_width=True):
                st.session_state.page = "login"
                st.rerun()
        
        # Language selector
        st.markdown("---")
        selected_lang = st.selectbox(
            "🌐 " + tr("Language"),
            options=list(LANGUAGES.keys()),
            format_func=lambda x: LANGUAGES[x],
            key="register_lang"
        )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
                
        st.markdown('</div>', unsafe_allow_html=True)

def dashboard_page():
    """Enhanced dashboard with comprehensive overview"""
    selected_page = show_navigation_sidebar()
    if selected_page != "dashboard":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("🏠 " + tr("Dashboard"))
    
    # User stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(tr("Credits"), st.session_state.credits)
    with col2:
        st.metric(tr("Streak"), f"{st.session_state.streak_count} {tr('days')}")
    with col3:
        st.metric(tr("Points"), st.session_state.user_points)
    with col4:
        st.metric(tr("Trees"), st.session_state.tree_count)
    
    # Quick actions
    st.subheader("🚀 " + tr("Quick Actions"))
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button(tr("🤖 AI Chat"), use_container_width=True):
            st.session_state.page = "ai_assistant"
            st.rerun()
    
    with col2:
        if st.button(tr("📄 Policy"), use_container_width=True):
            st.session_state.page = "analyzer"
            st.rerun()
    
    with col3:
        if st.button(tr("📈 Forecast"), use_container_width=True):
            st.session_state.page = "forecasting"
            st.rerun()
    
    with col4:
        if st.button(tr("🕵️ Fraud Detect"), use_container_width=True):
            st.session_state.page = "fraud_detection"
            st.rerun()
    
    # Recent activity
    st.subheader("📊 " + tr("Recent Activity"))
    if st.session_state.current_user:
        history = get_user_history(st.session_state.current_user.id)
        if history:
            recent_df = pd.DataFrame([{
                'Date': h.created_at.strftime("%Y-%m-%d %H:%M"),
                'Decision': h.decision,
                'Processing Time (s)': f"{h.processing_time:.2f}",
                'Query': h.query_text[:100] + '...' if len(h.query_text) > 100 else h.query_text
            } for h in history[:5]])
            st.dataframe(recent_df, use_container_width=True)
        else:
            st.info(tr("No recent activity. Start by analyzing a policy or chatting with the AI assistant."))
    else:
        st.info(tr("Please log in to view your activity."))

def ai_assistant_page():
    """Enhanced AI Assistant with agentic capabilities"""
    selected_page = show_navigation_sidebar()
    if selected_page != "ai_assistant":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("🤖 " + tr("FINPROX AI Assistant"))
    
    # Initialize chat history
    if "agentic_chat_history" not in st.session_state:
        st.session_state.agentic_chat_history = []
    
    # Display chat messages
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.agentic_chat_history:
            if message["role"] == "user":
                st.markdown(f"**You:** {message['content']}")
                st.markdown("---")
            else:
                st.markdown(f"**FINPROX:** {message['content']}")
                st.markdown("---")
    
    # Chat input
    prompt = st.chat_input(tr("Ask FINPROX about finance, insurance, investments..."))
    
    if prompt:
        # Add user message to chat
        st.session_state.agentic_chat_history.append({"role": "user", "content": prompt})
        
        # Generate response
        with st.spinner(tr("FINPROX is thinking...")):
            try:
                # Use the agentic LLM for comprehensive responses
                user_profile = {
                    "risk_tolerance": st.session_state.risk_tolerance,
                    "time_horizon": st.session_state.time_horizon,
                    "investment_style": st.session_state.investment_style
                }
                
                context = "User is interacting with the FINPROX AI assistant for financial and insurance advice"
                history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.agentic_chat_history[-5:]])
                
                agentic_prompt = AGENTIC_CHAT_PROMPT.format(
                    user_profile=json.dumps(user_profile),
                    context=context,
                    history=history_str,
                    query=prompt
                )
                
                response = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=[{
                        'role': 'user',
                        'content': agentic_prompt,
                        'options': {'temperature': 0.7, 'num_predict': 500}
                    }]
                )
                
                assistant_response = response['message']['content']
                st.session_state.agentic_chat_history.append({"role": "assistant", "content": assistant_response})
                
                # Speak response if voice enabled
                if st.session_state.current_user and st.session_state.current_user.voice_enabled:
                    speak_text(assistant_response, st.session_state.language)
                    
            except Exception as e:
                error_msg = tr("I'm having trouble responding right now. Please try again.")
                st.session_state.agentic_chat_history.append({"role": "assistant", "content": error_msg})
                logger.error(f"AI Assistant error: {e}")
        
        st.rerun()
    
    # Quick action buttons
    st.subheader(tr("💡 Quick Actions"))
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button(tr("💼 Investment Advice"), use_container_width=True):
            st.session_state.agentic_chat_history.append({
                "role": "user", 
                "content": tr("Can you give me some investment advice based on my profile?")
            })
            st.rerun()
    
    with col2:
        if st.button(tr("🛡️ Insurance Help"), use_container_width=True):
            st.session_state.agentic_chat_history.append({
                "role": "user", 
                "content": tr("What type of insurance should I consider for my situation?")
            })
            st.rerun()
    
    with col3:
        if st.button(tr("📊 Market Analysis"), use_container_width=True):
            st.session_state.agentic_chat_history.append({
                "role": "user", 
                "content": tr("What's your analysis of the current market trends?")
            })
            st.rerun()

def learning_page():
    """Enhanced learning page with interactive quiz"""
    selected_page = show_navigation_sidebar()
    if selected_page != "learning":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("🎓 " + tr("Financial Learning Center"))
    
    tab1, tab2 = st.tabs([tr("📚 Learning Path"), tr("🧠 Quiz")])
    
    with tab1:
        st.subheader(tr("Your Learning Journey"))
        
        topics = ["Basic Finance", "Investing", "Insurance", "Taxation", "Cryptocurrency"]
        for topic in topics:
            with st.expander(f"📖 {topic}"):
                st.write(tr(f"Learn about {topic} concepts and practices"))
                progress = st.session_state.learning_progress.get(topic, 0)
                st.progress(progress)
                
                if st.button(tr("Start Learning"), key=f"learn_{topic}"):
                    st.info(tr(f"Starting {topic} learning module..."))
    
    with tab2:
        st.subheader(tr("Financial Knowledge Quiz"))
        
        if not st.session_state.quiz_started:
            # Quiz setup
            col1, col2 = st.columns(2)
            with col1:
                quiz_category = st.selectbox(
                    tr("Select Quiz Category"),
                    options=["all"] + list(QUIZ_CATEGORIES.values()),
                    format_func=lambda x: tr("All Categories") if x == "all" else x
                )
            
            with col2:
                st.write("")  # Spacer
                st.write("")
                if st.button(tr("Start New Quiz"), type="primary"):
                    category_key = None
                    if quiz_category != "all":
                        category_key = [k for k, v in QUIZ_CATEGORIES.items() if v == quiz_category][0]
                    
                    if start_new_quiz(category_key):
                        st.rerun()
        
        else:
            # Display current question
            if st.session_state.current_question_index < len(st.session_state.quiz_questions):
                current_question = st.session_state.quiz_questions[st.session_state.current_question_index]
                
                st.markdown(f'<div class="quiz-question">', unsafe_allow_html=True)
                st.write(f"**Question {st.session_state.current_question_index + 1}:** {current_question['question']}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Display options
                options = current_question['options']
                selected_option = st.radio(
                    tr("Select your answer:"),
                    options,
                    key=f"question_{st.session_state.current_question_index}"
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.button(tr("Submit Answer"), type="primary"):
                        # Check answer
                        correct_index = ord(current_question['correct_answer']) - 65  # A=0, B=1, etc.
                        is_correct = (selected_option == options[correct_index])
                        
                        # Store user answer
                        st.session_state.user_answers[st.session_state.current_question_index] = {
                            'selected': selected_option,
                            'correct': is_correct,
                            'explanation': current_question['explanation']
                        }
                        
                        if is_correct:
                            st.session_state.quiz_score += 1
                            st.success(tr("Correct! 🎉"))
                        else:
                            correct_answer = options[correct_index]
                            st.error(tr(f"Incorrect. The correct answer is: {correct_answer}"))
                        
                        st.info(f"**Explanation:** {current_question['explanation']}")
                        
                        # Move to next question or finish
                        if st.session_state.current_question_index < len(st.session_state.quiz_questions) - 1:
                            st.session_state.current_question_index += 1
                            st.rerun()
                        else:
                            st.session_state.quiz_completed = True
                            st.rerun()
                
                with col2:
                    if st.session_state.current_question_index > 0:
                        if st.button(tr("Previous Question")):
                            st.session_state.current_question_index -= 1
                            st.rerun()
            
            # Quiz completion
            if st.session_state.quiz_completed:
                st.balloons()
                st.success(tr(f"Quiz Completed! Your score: {st.session_state.quiz_score}/{len(st.session_state.quiz_questions)}"))
                
                # Show results summary
                st.subheader(tr("Quiz Results"))
                for i, question in enumerate(st.session_state.quiz_questions):
                    user_answer = st.session_state.user_answers.get(i, {})
                    is_correct = user_answer.get('correct', False)
                    
                    css_class = "correct-answer" if is_correct else "wrong-answer"
                    st.markdown(f'<div class="quiz-question {css_class}">', unsafe_allow_html=True)
                    st.write(f"**Q{i+1}:** {question['question']}")
                    st.write(f"**Your answer:** {user_answer.get('selected', 'Not answered')}")
                    if not is_correct:
                        correct_index = ord(question['correct_answer']) - 65
                        st.write(f"**Correct answer:** {question['options'][correct_index]}")
                    st.write(f"**Explanation:** {question['explanation']}")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Restart quiz option
                if st.button(tr("Start New Quiz")):
                    st.session_state.quiz_started = False
                    st.session_state.quiz_completed = False
                    st.rerun()

def forecasting_page():
    """Enhanced forecasting with accurate predictions"""
    selected_page = show_navigation_sidebar()
    if selected_page != "forecasting":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("📈 " + tr("Financial Forecasting"))
    
    st.subheader(tr("Stock Price Prediction"))
    col1, col2 = st.columns(2)
    
    with col1:
        symbol = st.text_input(tr("Stock Symbol"), value="AAPL").upper()
        period = st.selectbox(tr("Data Period"), ["3mo", "6mo", "1y", "2y"])
    
    with col2:
        forecast_days = st.slider(tr("Forecast Days"), 7, 90, 30)
        model_type = st.selectbox(tr("Forecast Model"), ["Prophet", "Linear Regression"])
    
    if st.button(tr("Generate Forecast")):
        with st.spinner(tr("Fetching data and generating forecast...")):
            try:
                # Get stock data
                df = get_stock_data(symbol, period)
                st.session_state.stock_data = df
                
                # Generate forecast
                if model_type == "Prophet":
                    model, forecast = enhanced_forecast(df, forecast_days)
                    if forecast is not None:
                        st.session_state.forecast_data = forecast
                        st.session_state.forecast_model = model
                        st.success(tr("Forecast generated successfully!"))
                    else:
                        st.error(tr("Failed to generate forecast. Please try with more data."))
                else:
                    # Linear regression fallback
                    forecast_values = simple_forecast(df, forecast_days)
                    dates = pd.date_range(start=df['Date'].iloc[-1], periods=forecast_days+1)[1:]
                    st.session_state.forecast_data = pd.DataFrame({
                        'ds': dates,
                        'yhat': forecast_values,
                        'yhat_lower': forecast_values * 0.95,
                        'yhat_upper': forecast_values * 1.05
                    })
                    st.success(tr("Forecast generated successfully!"))
                
            except Exception as e:
                st.error(tr(f"Forecast error: {str(e)}"))
    
    # Display results
    if st.session_state.stock_data is not None and st.session_state.forecast_data is not None:
        st.subheader(tr("Forecast Results"))
        
        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs([tr("Price Forecast"), tr("Technical Analysis"), tr("Historical Data")])
        
        with tab1:
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=st.session_state.stock_data['Date'],
                y=st.session_state.stock_data['Close'],
                name=tr("Historical Price"),
                line=dict(color='#4cc9f0', width=2)
            ))
            
            # Forecast
            fig.add_trace(go.Scatter(
                x=st.session_state.forecast_data['ds'],
                y=st.session_state.forecast_data['yhat'],
                name=tr("Forecast"),
                line=dict(color='#f72585', width=3, dash='dash')
            ))
            
            # Confidence interval
            if 'yhat_lower' in st.session_state.forecast_data.columns:
                fig.add_trace(go.Scatter(
                    x=st.session_state.forecast_data['ds'],
                    y=st.session_state.forecast_data['yhat_upper'],
                    name=tr("Upper Bound"),
                    line=dict(color='rgba(247, 37, 133, 0.2)', width=1)
                ))
                
                fig.add_trace(go.Scatter(
                    x=st.session_state.forecast_data['ds'],
                    y=st.session_state.forecast_data['yhat_lower'],
                    name=tr("Lower Bound"),
                    line=dict(color='rgba(247, 37, 133, 0.2)', width=1),
                    fill='tonexty'
                ))
            
            fig.update_layout(
                title=f"{symbol} {tr('Price Forecast')}",
                xaxis_title=tr("Date"),
                yaxis_title=tr("Price ($)"),
                template="plotly_dark"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            # Basic technical indicators
            df = st.session_state.stock_data.copy()
            df['MA_20'] = df['Close'].rolling(window=20).mean()
            df['MA_50'] = df['Close'].rolling(window=50).mean()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name='Close Price', line=dict(color='white')))
            fig.add_trace(go.Scatter(x=df['Date'], y=df['MA_20'], name='20-day MA', line=dict(color='yellow')))
            fig.add_trace(go.Scatter(x=df['Date'], y=df['MA_50'], name='50-day MA', line=dict(color='red')))
            
            fig.update_layout(title="Moving Averages", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.dataframe(st.session_state.stock_data.tail(10), use_container_width=True)

def fraud_detection_page():
    """Enhanced fraud detection with visualizations"""
    selected_page = show_navigation_sidebar()
    if selected_page != "fraud_detection":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("🕵️ " + tr("Advanced Fraud Detection"))
    
    st.subheader(tr("Upload Transaction Data"))
    uploaded_file = st.file_uploader(
        tr("Upload CSV file with transaction data"), 
        type=["csv"],
        help=tr("File should contain columns: date, amount, description, category")
    )
    
    # Sample data generator
    if st.button(tr("Generate Sample Data")):
        sample_data = generate_sample_transaction_data()
        st.session_state.uploaded_transaction_data = sample_data
        st.success(tr("Sample data generated!"))
    
    if uploaded_file is not None:
        try:
            transactions_df = pd.read_csv(uploaded_file)
            st.session_state.uploaded_transaction_data = transactions_df
            st.success(tr(f"Successfully loaded {len(transactions_df)} transactions!"))
            
            # Show data preview
            with st.expander(tr("Data Preview")):
                st.dataframe(transactions_df.head())
                
        except Exception as e:
            st.error(tr(f"Error reading file: {str(e)}"))
    
    if st.session_state.uploaded_transaction_data is not None:
        st.subheader(tr("Detection Parameters"))
        col1, col2 = st.columns(2)
        
        with col1:
            fraud_threshold = st.number_input(
                tr("Fraud Threshold ($)"), 
                min_value=100, 
                value=10000,
                step=500
            )
        
        with col2:
            sensitivity = st.select_slider(
                tr("Detection Sensitivity"),
                options=["Low", "Medium", "High"],
                value="Medium"
            )
        
        if st.button(tr("Run Fraud Analysis"), type="primary"):
            with st.spinner(tr("Analyzing transactions for fraud patterns...")):
                try:
                    # Enhanced fraud detection
                    analyzed_df = enhanced_fraud_detection(
                        st.session_state.uploaded_transaction_data.copy(), 
                        fraud_threshold
                    )
                    
                    st.session_state.fraud_analysis_data = analyzed_df
                    st.success(tr("Fraud analysis completed!"))
                    
                except Exception as e:
                    st.error(tr(f"Analysis error: {str(e)}"))
    
    # Display results
    if st.session_state.fraud_analysis_data is not None:
        analyzed_df = st.session_state.fraud_analysis_data
        
        st.subheader(tr("Analysis Results"))
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        total_txns = len(analyzed_df)
        high_risk = len(analyzed_df[analyzed_df['fraud_score'] == 'High Risk'])
        medium_risk = len(analyzed_df[analyzed_df['fraud_score'] == 'Medium Risk'])
        risk_percentage = (high_risk + medium_risk) / total_txns * 100 if total_txns > 0 else 0
        
        with col1:
            st.metric(tr("Total Transactions"), total_txns)
        with col2:
            st.metric(tr("High Risk"), high_risk, delta_color="inverse")
        with col3:
            st.metric(tr("Medium Risk"), medium_risk)
        with col4:
            st.metric(tr("Risk Percentage"), f"{risk_percentage:.1f}%")
        
        # Risk distribution chart
        fig_pie = px.pie(
            analyzed_df, 
            names='fraud_score', 
            title=tr('Transaction Risk Distribution'),
            color_discrete_sequence=['#00ff00', '#ffff00', '#ff0000']
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
        # Amount distribution by risk level
        fig_box = px.box(
            analyzed_df, 
            x='fraud_score', 
            y='amount',
            title=tr('Transaction Amount by Risk Level'),
            color='fraud_score',
            color_discrete_map={'Low Risk': 'green', 'Medium Risk': 'yellow', 'High Risk': 'red'}
        )
        st.plotly_chart(fig_box, use_container_width=True)
        
        # High-risk transactions table
        st.subheader(tr("High-Risk Transactions"))
        high_risk_df = analyzed_df[analyzed_df['fraud_score'] == 'High Risk']
        if not high_risk_df.empty:
            st.dataframe(high_risk_df[['date', 'amount', 'description', 'fraud_confidence']])
        else:
            st.info(tr("No high-risk transactions detected."))

def portfolio_page():
    """Enhanced portfolio management"""
    selected_page = show_navigation_sidebar()
    if selected_page != "portfolio":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("📊 " + tr("Portfolio Management"))
    
    st.subheader(tr("Your Current Portfolio"))
    
    # Calculate portfolio performance
    performance = calculate_portfolio_performance(st.session_state.portfolio)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(tr("Total Value"), f"${performance['total_value']:,.2f}")
    
    with col2:
        stock_value = sum(v for k, v in performance['asset_values'].items() if k.startswith('stock_'))
        st.metric(tr("Stocks"), f"${stock_value:,.2f}")
    
    with col3:
        crypto_value = sum(v for k, v in performance['asset_values'].items() if k.startswith('crypto_'))
        st.metric(tr("Cryptocurrency"), f"${crypto_value:,.2f}")
    
    with col4:
        bonds_value = performance['asset_values'].get('bonds', 0)
        st.metric(tr("Bonds"), f"${bonds_value:,.2f}")
    
    # Portfolio allocation chart
    if performance['allocations']:
        allocation_data = []
        for asset, percentage in performance['allocations'].items():
            if percentage > 0:  # Only show assets with value
                allocation_data.append({
                    'Asset': asset.replace('_', ' ').title(),
                    'Percentage': percentage
                })
        
        if allocation_data:
            df_alloc = pd.DataFrame(allocation_data)
            fig = px.pie(df_alloc, values='Percentage', names='Asset', 
                         title=tr('Portfolio Allocation'),
                         color_discrete_sequence=px.colors.qualitative.Set3)
            st.plotly_chart(fig, use_container_width=True)
    
    # Add transaction functionality
    st.subheader(tr("Add Transaction"))
    col1, col2, col3 = st.columns(3)
    
    with col1:
        trans_type = st.selectbox(tr("Type"), ["Stock", "Crypto", "Bond"])
    
    with col2:
        symbol = st.text_input(tr("Symbol"), value="AAPL" if trans_type == "Stock" else "BTC")
    
    with col3:
        amount = st.number_input(tr("Amount"), min_value=0.0, value=100.0)
    
    if st.button(tr("Add to Portfolio")):
        if trans_type == "Stock":
            if symbol in st.session_state.portfolio['stocks']:
                st.session_state.portfolio['stocks'][symbol] += amount
            else:
                st.session_state.portfolio['stocks'][symbol] = amount
        elif trans_type == "Crypto":
            if symbol in st.session_state.portfolio['crypto']:
                st.session_state.portfolio['crypto'][symbol] += amount
            else:
                st.session_state.portfolio['crypto'][symbol] = amount
        else:
            st.session_state.portfolio['bonds'] += amount
        
        st.success(tr("Transaction added to portfolio!"))
        st.rerun()
    
    # Display current holdings
    st.subheader(tr("Current Holdings"))
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write(tr("**Stocks**"))
        for symbol, shares in st.session_state.portfolio['stocks'].items():
            st.write(f"- {symbol}: {shares} shares")
    
    with col2:
        st.write(tr("**Cryptocurrency**"))
        for symbol, amount in st.session_state.portfolio['crypto'].items():
            st.write(f"- {symbol}: {amount}")
    
    with col3:
        st.write(tr("**Bonds**"))
        st.write(f"- Total: ${st.session_state.portfolio['bonds']:,.2f}")

def analyzer_page():
    """Enhanced insurance policy analyzer"""
    selected_page = show_navigation_sidebar()
    if selected_page != "analyzer":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("📄 " + tr("Insurance Policy Analyzer"))
    
    # Language and credits
    lang_col, credit_col = st.columns([3, 1])
    with lang_col:
        selected_lang = st.selectbox(
            "🌐 " + tr("Language"),
            options=list(LANGUAGES.keys()),
            format_func=lambda x: LANGUAGES[x],
            index=list(LANGUAGES.keys()).index(st.session_state.language) if st.session_state.language in LANGUAGES else 0
        )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
            if st.session_state.current_user:
                update_user_preferences(
                    st.session_state.current_user.id, 
                    selected_lang, 
                    st.session_state.current_user.voice_enabled,
                    st.session_state.theme,
                    st.session_state.dark_mode,
                    st.session_state.font_size
                )
    
    with credit_col:
        if st.session_state.current_user:
            st.metric(tr("💰 Credits"), st.session_state.credits)
        else:
            st.info(tr("Please log in to use credits"))
    
    # File upload
    uploaded_file = st.file_uploader(
        tr("Upload Policy PDF"), 
        type=["pdf"], 
        key="pdf_uploader"
    )
    
    if uploaded_file is not None:
        file_hash = hashlib.md5(uploaded_file.getvalue()).hexdigest()
        
        if not st.session_state.processed_file or st.session_state.uploaded_file_hash != file_hash:
            with st.spinner(tr("Parsing policy document...")):
                pdf_bytes = uploaded_file.read()
                st.session_state.pdf_chunks = extract_text_from_pdf(pdf_bytes)
                
                if st.session_state.pdf_chunks:
                    if st.session_state.embedding_model is None:
                        st.session_state.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
                    
                    texts = [chunk["text"] for chunk in st.session_state.pdf_chunks]
                    st.session_state.embeddings = st.session_state.embedding_model.encode(texts, show_progress_bar=False)
                    st.session_state.faiss_index = create_faiss_index(st.session_state.embeddings)
                    st.session_state.uploaded_file_hash = file_hash
                    st.session_state.processed_file = True
            
            if st.session_state.pdf_chunks:
                st.success(tr(f"✅ Processed {len(st.session_state.pdf_chunks)} policy clauses"))
            else:
                st.error(tr("Failed to process PDF. Please try another file."))
    
    # Query section
    user_query = st.text_area(
        tr("Patient/Case Description:"), 
        placeholder=tr("46-year-old male, knee surgery in Pune, 3-month-old policy..."),
        height=100
    )
    
    analyze_clicked = st.button(tr("Evaluate Claim"), 
                 disabled=st.session_state.faiss_index is None or not st.session_state.current_user,
                 type="primary")
    
    if analyze_clicked:
        if not user_query.strip():
            st.warning(tr("Please enter a case description"))
            return
        
        if st.session_state.credits <= 0:
            st.error(tr("Insufficient credits. Please purchase more."))
            return
        
        update_user_credits(st.session_state.current_user.id, -1)
        
        with st.spinner(tr("Finding relevant policy clauses...")):
            query_embedding = st.session_state.embedding_model.encode([user_query])
            _, indices = st.session_state.faiss_index.search(query_embedding, k=3)
            top_context = [st.session_state.pdf_chunks[i] for i in indices[0] if i < len(st.session_state.pdf_chunks)]
        
        with st.spinner(tr("Analyzing with insurance expert...")):
            start_time = time.time()
            llm_output = query_llm(user_query, top_context)
            processing_time = time.time() - start_time
        
        result, raw_output = parse_llm_output(llm_output)
        
        if result and "error" not in result:
            st.session_state.analysis_results = result
            
            if st.session_state.language != 'en':
                result['reason'] = tr(result['reason'])
                if 'recommendations' in result:
                    result['recommendations'] = [tr(rec) for rec in result['recommendations']]
            
            st.subheader(tr("Claim Decision"))
            
            if result['decision'] == 'Approved':
                st.success(f"✅ **{result['decision']}**: {result['reason']}")
            else:
                st.error(f"❌ **{result['decision']}**: {result['reason']}")
            
            if 'risk_score' in result:
                st.metric(tr("Risk Score"), f"{result['risk_score']}/100")
            
            if 'recommendations' in result and result['recommendations']:
                st.subheader(tr("Recommendations"))
                for rec in result['recommendations']:
                    st.write(f"• {rec}")
            
            speak_json_output(result)
            
            save_query_history(
                st.session_state.current_user.id,
                user_query,
                json.dumps(result),
                result['decision'],
                processing_time
            )
            
            st.divider()
            st.subheader(tr("Relevant Policy Clauses"))
            for i, ctx in enumerate(top_context, 1):
                st.markdown(f"**Clause #{i} (Page {ctx['page']}):**")
                st.caption(ctx['text'])
                st.divider()
            
            st.divider()
            st.subheader(tr("Report Options"))
            
            col1, col2 = st.columns(2)
            
            with col1:
                user_info = {
                    "name": st.session_state.current_user.name,
                    "email": st.session_state.current_user.email
                }
                
                pdf_data = generate_pdf_report(result, user_info)
                st.download_button(
                    label=tr("📄 Download PDF Report"),
                    data=pdf_data,
                    file_name="insurance_analysis_report.pdf",
                    mime="application/pdf"
                )
            
            with col2:
                email_address = st.text_input(tr("Email address"), value=st.session_state.current_user.email)
                if st.button(tr("📧 Email Report")):
                    with st.spinner(tr("Sending email...")):
                        subject = tr("Insurance Policy Analysis Report")
                        body_text = f"""Hi {st.session_state.current_user.name},

Your Insurance Policy Analyzer report is attached as a PDF.
If the attachment didn't arrive, please reply to this email.

Regards,  
Automated Mailer
"""
                        body_html = f"""<html>
  <body>
    <p>Hi {st.session_state.current_user.name},</p>
    <p>Your <b>Insurance Policy Analyzer</b> report is attached as a PDF.</p>
    <p>If the attachment didn't arrive, please reply to this email.</p>
    <br>
    <p style="font-size:12px;color:#555;">— Automated Mailer</p>
  </body>
</html>"""
                        
                        success, message = send_email_with_report(
                            email_address, subject, body_text, body_html, pdf_data, "insurance_analysis_report.pdf"
                        )
                        
                        if success:
                            st.success(tr("Email sent successfully!"))
                        else:
                            st.error(message)
            
            st.caption(tr(f"Analysis time: {processing_time:.2f} seconds"))
        else:
            error_msg = result.get("error", "Failed to parse structured response") if result else "Failed to parse structured response"
            st.error(error_msg)
            st.subheader(tr("Raw LLM Output"))
            st.text(raw_output)

def settings_page():
    """Enhanced settings page with email configuration"""
    selected_page = show_navigation_sidebar()
    if selected_page != "settings":
        st.session_state.page = selected_page
        st.rerun()
    
    st.title("⚙️ " + tr("Settings"))
    
    st.subheader(tr("Appearance"))
    col1, col2, col3 = st.columns(3)
    with col1:
        st.session_state.theme = st.selectbox(tr("Theme"), ["Black/White", "Blue/Dark", "Green/Earth"])
    with col2:
        st.session_state.font_size = st.selectbox(tr("Font Size"), ["Small", "Medium", "Large"])
    with col3:
        st.session_state.market_sentiment = st.selectbox(tr("Market Sentiment"), ["bullish", "bearish", "neutral"])
    
    st.subheader(tr("Email Configuration"))
    email_user = st.text_input(tr("Email User"), value=st.session_state.email_config["email_user"])
    email_password = st.text_input(tr("Email Password"), type="password", value=st.session_state.email_config["email_password"])
    smtp_server = st.text_input(tr("SMTP Server"), value=st.session_state.email_config["smtp_server"])
    smtp_port = st.number_input(tr("SMTP Port"), value=st.session_state.email_config["smtp_port"])
    
    if st.button(tr("Save Email Settings")):
        if st.session_state.current_user and save_email_config(st.session_state.current_user.id, email_user, email_password, smtp_server, smtp_port):
            st.session_state.email_config = get_email_config(st.session_state.current_user.id)
            st.success(tr("Email settings saved successfully!"))
        else:
            st.error(tr("Failed to save email settings"))
    
    st.subheader(tr("Investment Profile"))
    col1, col2, col3 = st.columns(3)
    with col1:
        st.session_state.risk_tolerance = st.selectbox(tr("Risk Tolerance"), ["low", "medium", "high"])
    with col2:
        st.session_state.time_horizon = st.selectbox(tr("Time Horizon"), ["short", "medium", "long"])
    with col3:
        st.session_state.investment_style = st.selectbox(tr("Investment Style"), ["conservative", "balanced", "aggressive"])
    
    if st.button(tr("Save Investment Profile")):
        # Update user preferences in database
        session = Session()
        try:
            user = session.query(User).filter_by(id=st.session_state.current_user.id).first()
            if user:
                user.risk_tolerance = st.session_state.risk_tolerance
                user.time_horizon = st.session_state.time_horizon
                user.investment_style = st.session_state.investment_style
                session.commit()
                st.success(tr("Investment profile updated!"))
        except Exception as e:
            st.error(tr(f"Error saving profile: {str(e)}"))
        finally:
            session.close()

# ====== HELPER FUNCTIONS ======
def generate_sample_transaction_data():
    """Generate sample transaction data for fraud detection"""
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
    categories = ['Food', 'Transportation', 'Shopping', 'Entertainment', 'Utilities', 'Healthcare']
    
    transactions = []
    for i in range(100):
        date = random.choice(dates)
        amount = random.uniform(10, 5000)
        category = random.choice(categories)
        description = f"Transaction {i+1}"
        
        # Add some suspicious transactions
        if random.random() < 0.1:  # 10% suspicious
            amount = random.uniform(5000, 20000)
        
        transactions.append({
            'date': date,
            'amount': amount,
            'category': category,
            'description': description
        })
    
    return pd.DataFrame(transactions)

def simple_forecast(data: pd.DataFrame, days: int = 30) -> List[float]:
    """Simple linear regression forecast"""
    try:
        df = data.copy()
        if 'Date' not in df.columns or 'Close' not in df.columns:
            return [data['Close'].iloc[-1]] * days
            
        df['time_index'] = range(len(df))
        X = df[['time_index']].values
        y = df['Close'].values
        
        if len(X) < 2:
            return [y[0]] * days
            
        model = LinearRegression()
        model.fit(X, y)
        last_index = df['time_index'].iloc[-1]
        future_indices = np.array([last_index + i for i in range(1, days+1)]).reshape(-1, 1)
        forecast = model.predict(future_indices)
        return forecast.flatten()
    except Exception as e:
        logger.error(f"Simple forecast error: {e}")
        last_value = data['Close'].iloc[-1] if 'Close' in data.columns else 100
        return [last_value] * days

def generate_pdf_report(analysis_data, user_info, policy_info=None):
    """Generate PDF report for insurance analysis"""
    buffer = BytesIO()
    
    pdf = FPDF()
    pdf.add_page()
    
    try:
        pdf.set_font("Arial", size=12)
    except:
        pdf.set_font("Helvetica", size=12)
    
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt=safe_text(tr("Insurance Policy Analysis Report")), ln=True, align='C')
    pdf.ln(10)
    
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=safe_text(tr(f"Generated for: {user_info['name']}")), ln=True)
    pdf.cell(200, 10, txt=safe_text(tr(f"Email: {user_info['email']}")), ln=True)
    pdf.cell(200, 10, txt=safe_text(tr(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")), ln=True)
    pdf.ln(10)
    
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt=safe_text(tr("Analysis Results:")), ln=True)
    pdf.ln(5)
    
    pdf.set_font("Arial", size=12)
    for key, value in analysis_data.items():
        if key == "decision":
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(200, 10, txt=safe_text(tr(f"Decision: {value}")), ln=True)
            pdf.set_font("Arial", size=12)
        elif key == "recommendations":
            pdf.cell(200, 10, txt=safe_text(tr("Recommendations:")), ln=True)
            pdf.ln(5)
            for rec in value:
                pdf.cell(200, 10, txt=safe_text(tr(f"• {rec}")), ln=True)
                pdf.ln(3)
        else:
            text = f"{key.replace('_', ' ').title()}: {value}"
            pdf.cell(200, 10, txt=safe_text(text), ln=True)
        pdf.ln(3)
    
    pdf_output = pdf.output(dest='S').encode('latin1')
    buffer.write(pdf_output)
    buffer.seek(0)
    return buffer.getvalue()

def safe_text(text):
    """Safe text for PDF generation"""
    if isinstance(text, str):
        return unidecode.unidecode(text)
    return str(text)

def get_user_history(user_id):
    """Get user query history"""
    session = Session()
    try:
        history = session.query(QueryHistory).filter_by(user_id=user_id).order_by(QueryHistory.created_at.desc()).all()
        return history
    except Exception as e:
        logger.error(f"Error fetching user history: {e}")
        return []
    finally:
        session.close()

def update_user_credits(user_id, credit_change):
    """Update user credits"""
    session = Session()
    try:
        user = session.query(User).filter_by(id=user_id).first()
        if user:
            user.credits += credit_change
            session.commit()
            st.session_state.credits = user.credits
            return True
        return False
    except Exception as e:
        session.rollback()
        logger.error(f"Error updating credits: {e}")
        return False
    finally:
        session.close()

def update_user_preferences(user_id, language, voice_enabled, theme, dark_mode, font_size):
    """Update user preferences"""
    session = Session()
    try:
        user = session.query(User).filter_by(id=user_id).first()
        if user:
            user.preferred_language = language
            user.voice_enabled = voice_enabled
            user.theme = theme
            user.dark_mode = dark_mode
            user.font_size = font_size
            session.commit()
            
            if voice_enabled and not st.session_state.get('tts_engine'):
                st.session_state.tts_engine = init_tts()
                
            return True
        return False
    except Exception as e:
        session.rollback()
        logger.error(f"Error updating preferences: {e}")
        return False
    finally:
        session.close()

# ====== MAIN APPLICATION ======
def main():
    """Main application function"""
    try:
        init_session_state()
        st.set_page_config(
            page_title="FINPROX - Mega Finance Platform", 
            layout="wide", 
            initial_sidebar_state="expanded",
            page_icon="💰"
        )
        
        set_background()
        
        if not st.session_state.authenticated:
            if st.session_state.page == "login":
                login_page()
            elif st.session_state.page == "register":
                register_page()
            else:
                st.session_state.page = "login"
                st.rerun()
        else:
            # Check if Ollama is running
            try:
                ollama.list()  # Test connection
            except Exception as e:
                st.warning("⚠️ Ollama is not running. Please start Ollama and ensure the Mistral model is installed.")
                st.info("Installation command: `ollama pull mistral`")
            
            # Route to appropriate page
            page_handlers = {
                "dashboard": dashboard_page,
                "ai_assistant": ai_assistant_page,
                "analyzer": analyzer_page,
                "forecasting": forecasting_page,
                "learning": learning_page,
                "fraud_detection": fraud_detection_page,
                "insurance_schemes": lambda: st.info("Insurance Schemes - Coming Soon"),
                "tax_assistant": lambda: st.info("Tax Assistant - Coming Soon"),
                "currency_tools": lambda: st.info("Currency Tools - Coming Soon"),
                "portfolio": portfolio_page,
                "profile": lambda: st.info("Profile - Coming Soon"),
                "settings": settings_page,
                "logout": lambda: None  # Handled in sidebar
            }
            
            current_page = st.session_state.page
            if current_page in page_handlers:
                page_handlers[current_page]()
            else:
                st.session_state.page = "dashboard"
                st.rerun()
                
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        logger.error(f"Main application error: {e}")
        st.info("Please refresh the page and try again.")

if __name__ == "__main__":
    main()

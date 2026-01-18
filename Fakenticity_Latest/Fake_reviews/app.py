"""
Two-Step Review Detector:
1. Check sentiment-rating mismatch → If mismatch = FAKE
2. If match, analyze text for AI vs Human patterns
"""

import streamlit as st
import pickle
import numpy as np
from pathlib import Path
from textblob import TextBlob
import re

st.set_page_config(
    page_title="Review Detector",
    page_icon="🔍",
    layout="wide"
)

MODEL_DIR = Path("models")

@st.cache_resource
def load_model():
    """Load the trained model."""
    try:
        with open(MODEL_DIR / "reviewdetector_model.pkl", "rb") as f:
            return pickle.load(f)
    except:
        return None

def analyze_sentiment_rating_match(text, rating):
    """
    STEP 1: Check if sentiment matches rating.
    Returns: (is_mismatch, reason, sentiment_score)
    """
    blob = TextBlob(text)
    sentiment = blob.sentiment.polarity  # -1 to 1
    
    # Define expected sentiment ranges for each rating
    expected_ranges = {
        1: (-1.0, -0.3),   # Very negative
        2: (-0.5, 0.0),    # Negative  
        3: (-0.2, 0.2),    # Neutral
        4: (0.0, 0.5),     # Positive
        5: (0.3, 1.0)      # Very positive
    }
    
    expected_min, expected_max = expected_ranges[rating]
    
    # Check for mismatch
    if sentiment < expected_min:
        if rating >= 4:
            return (True, f"Negative sentiment ({sentiment:.2f}) with high rating ({rating}⭐) - FAKE!", sentiment)
        else:
            return (False, "", sentiment)
    elif sentiment > expected_max:
        if rating <= 2:
            return (True, f"Positive sentiment ({sentiment:.2f}) with low rating ({rating}⭐) - FAKE!", sentiment)
        else:
            return (False, "", sentiment)
    
    # Check for contradictory words
    text_lower = text.lower()
    positive_words = ['good', 'great', 'excellent', 'amazing', 'love', 'best', 'perfect', 'awesome', 'fantastic', 'wonderful']
    negative_words = ['bad', 'terrible', 'awful', 'worst', 'hate', 'horrible', 'poor', 'disappointing', 'useless', 'waste']
    
    positive_count = sum(1 for word in positive_words if word in text_lower)
    negative_count = sum(1 for word in negative_words if word in text_lower)
    
    if rating <= 2 and positive_count >= 3:
        return (True, f"Found {positive_count} positive words in {rating}⭐ review - FAKE!", sentiment)
    
    if rating >= 4 and negative_count >= 3:
        return (True, f"Found {negative_count} negative words in {rating}⭐ review - FAKE!", sentiment)
    
    return (False, "", sentiment)

def extract_ai_human_patterns(text):
    """
    STEP 2: Analyze text for AI vs Human patterns.
    Returns: dictionary of pattern scores
    """
    text_lower = text.lower()
    words = text.split()
    word_count = max(len(words), 1)
    
    patterns = {}
    
    # AI INDICATORS (higher = more likely AI-generated)
    ai_formal_phrases = [
        'satisfactory', 'functional requirements', 'user experience',
        'advertised description', 'acceptable level', 'general usage',
        'observed results', 'viable option', 'individuals seeking',
        'standard functionality', 'intended', 'consistent with',
        'performed as expected', 'meets expectations', 'overall experience',
        'purchase decision', 'highly recommend'
    ]
    patterns['ai_formal_score'] = sum(1 for phrase in ai_formal_phrases if phrase in text_lower)
    
    # Passive voice (AI loves passive voice)
    passive_markers = ['was ', 'were ', 'been ', 'is ', 'are ']
    patterns['passive_voice'] = sum(text_lower.count(m) for m in passive_markers)
    
    # Perfect grammar indicators
    patterns['avg_word_length'] = np.mean([len(w) for w in words])
    patterns['long_words'] = sum(1 for w in words if len(w) > 8)
    
    # HUMAN INDICATORS (higher = more likely human-written)
    
    # Personal pronouns - humans use "I", "my", "me"
    personal_pronouns = [' i ', 'my ', 'me ', "i'm", "i've", "i'd"]
    patterns['personal_pronouns'] = sum(text_lower.count(p) for p in personal_pronouns)
    
    # Contractions - humans use them, AI avoids
    contractions = ["don't", "can't", "won't", "isn't", "wasn't", "haven't", 
                   "didn't", "wouldn't", "couldn't", "it's", "that's", "i'm"]
    patterns['contractions'] = sum(text_lower.count(c) for c in contractions)
    
    # Spelling mistakes / typos (rough approximation)
    # Count words with unusual letter patterns
    unusual_patterns = ['rly', 'probly', 'tho', 'alot', 'definately', 'recieved']
    patterns['typos'] = sum(1 for pattern in unusual_patterns if pattern in text_lower)
    
    # Casual language
    casual_words = ['really', 'pretty', 'kinda', 'sorta', 'totally', 'definitely', 
                   'actually', 'literally', 'basically', 'honestly', 'lol', 'omg', 'yeah']
    patterns['casual_language'] = sum(1 for word in casual_words if word in text_lower)
    
    # Exclamations and emotions
    patterns['exclamations'] = text.count('!')
    patterns['questions'] = text.count('?')
    patterns['all_caps_words'] = sum(1 for w in words if w.isupper() and len(w) > 1)
    
    return patterns

def calculate_ai_score(patterns):
    """Calculate overall AI probability (0-100%)"""
    # AI indicators (positive contribution)
    ai_score = 0
    ai_score += patterns['ai_formal_score'] * 15  # Strong indicator
    ai_score += min(patterns['passive_voice'] * 3, 20)
    ai_score += min((patterns['avg_word_length'] - 4) * 5, 15) if patterns['avg_word_length'] > 4 else 0
    ai_score += min(patterns['long_words'] * 2, 15)
    
    # Human indicators (negative contribution to AI score)
    human_score = 0
    human_score += patterns['personal_pronouns'] * 5
    human_score += patterns['contractions'] * 8  # Strong human indicator
    human_score += patterns['typos'] * 10
    human_score += patterns['casual_language'] * 6
    human_score += patterns['exclamations'] * 2
    
    # Final AI probability
    final_score = max(0, min(100, ai_score - human_score + 50))
    return final_score

# Load model
model = load_model()

st.title("🔍 Two-Step Review Detector")
st.markdown("**Step 1:** Check sentiment-rating match | **Step 2:** Analyze AI vs Human patterns")
st.markdown("---")

tab1, tab2 = st.tabs(["Single Review", "Batch Analysis"])

with tab1:
    st.header("Analyze a Single Review")
    
    review_text = st.text_area(
        "Paste your review here:",
        height=200,
        placeholder="Enter a review to analyze..."
    )
    
    rating = st.selectbox(
        "⭐ Star Rating (required for sentiment-rating check):",
        options=[1, 2, 3, 4, 5],
        index=2
    )
    
    if st.button("🔍 Analyze Review", type="primary", use_container_width=True):
        if not review_text.strip():
            st.warning("⚠️ Please enter a review to analyze.")
        else:
            st.markdown("---")
            
            # STEP 1: Sentiment-Rating Check
            st.subheader("📊 Step 1: Sentiment-Rating Analysis")
            
            is_mismatch, mismatch_reason, sentiment = analyze_sentiment_rating_match(review_text, rating)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Text Sentiment", f"{sentiment:.2f}", help="-1 (negative) to +1 (positive)")
            with col2:
                st.metric("Star Rating", f"{rating}⭐")
            with col3:
                if is_mismatch:
                    st.metric("Match Status", "🚨 MISMATCH")
                else:
                    st.metric("Match Status", "✅ Aligned")
            
            if is_mismatch:
                st.error(f"🚨 **FAKE REVIEW DETECTED**")
                st.markdown(f"**Reason:** {mismatch_reason}")
                st.markdown("**Verdict:** Review sentiment does not match the star rating - clear sign of a fake review.")
            else:
                st.success("✅ Sentiment matches rating - proceeding to Step 2...")
                
                # STEP 2: AI vs Human Pattern Analysis
                st.markdown("---")
                st.subheader("🤖 Step 2: AI vs Human Pattern Analysis")
                
                patterns = extract_ai_human_patterns(review_text)
                ai_probability = calculate_ai_score(patterns)
                
                # Display overall verdict
                if ai_probability >= 70:
                    st.error("🤖 **AI-GENERATED (FAKE)**")
                    confidence_color = "red"
                elif ai_probability >= 40:
                    st.warning("⚠️ **SUSPICIOUS - Possibly AI-Generated**")
                    confidence_color = "orange"
                else:
                    st.success("✅ **HUMAN-WRITTEN (GENUINE)**")
                    confidence_color = "green"
                
                st.metric("AI Probability", f"{ai_probability:.0f}%")
                
                # Show pattern breakdown
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**🚩 AI Indicators (Red Flags)**")
                    st.metric("Formal/Corporate Phrases", patterns['ai_formal_score'])
                    st.metric("Passive Voice Usage", patterns['passive_voice'])
                    st.metric("Average Word Length", f"{patterns['avg_word_length']:.1f} chars")
                    st.metric("Long Words (>8 chars)", patterns['long_words'])
                    
                    if patterns['ai_formal_score'] >= 3:
                        st.error("⚠️ High formal language - typical of AI")
                    if patterns['passive_voice'] >= 4:
                        st.error("⚠️ Excessive passive voice - AI pattern")
                
                with col2:
                    st.markdown("**✅ Human Indicators (Good Signs)**")
                    st.metric("Personal Pronouns (I, my, me)", patterns['personal_pronouns'])
                    st.metric("Contractions (don't, can't)", patterns['contractions'])
                    st.metric("Casual Language", patterns['casual_language'])
                    st.metric("Exclamations (!)", patterns['exclamations'])
                    
                    if patterns['contractions'] == 0 and len(review_text.split()) > 15:
                        st.warning("⚠️ No contractions - AI often writes formally")
                    if patterns['personal_pronouns'] == 0:
                        st.warning("⚠️ No personal pronouns - lacks human touch")
                
                # Detailed explanation
                st.markdown("---")
                st.markdown("### 💡 Analysis Explanation")
                
                if ai_probability >= 70:
                    st.markdown("""
                    **Why this is likely AI-generated:**
                    - Uses hyperformal/corporate language rarely found in real reviews
                    - Perfect grammar with no contractions or casual tone
                    - Lacks personal pronouns and emotional expressions
                    - Reads like a product description, not a personal experience
                    """)
                elif ai_probability >= 40:
                    st.markdown("""
                    **Mixed signals detected:**
                    - Some AI patterns present (formal language, passive voice)
                    - But also has some human characteristics
                    - Could be a well-written human review or edited AI text
                    """)
                else:
                    st.markdown("""
                    **Why this is likely human-written:**
                    - Uses contractions and casual language naturally
                    - Contains personal pronouns (I, my, me)
                    - Has emotional expressions and personal tone
                    - Reads like authentic personal experience
                    """)

with tab2:
    st.header("Batch Analysis")
    st.info("📁 Upload a CSV file with 'text_' and 'rating' columns")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        import pandas as pd
        
        try:
            df = pd.read_csv(uploaded_file)
            
            if 'text_' not in df.columns or 'rating' not in df.columns:
                st.error("❌ CSV must contain both 'text_' and 'rating' columns.")
            else:
                st.write(f"📊 Loaded {len(df)} reviews")
                
                if st.button("🔍 Analyze All Reviews", type="primary"):
                    with st.spinner("Analyzing reviews..."):
                        results = []
                        
                        for idx, row in df.iterrows():
                            text = row['text_']
                            rating = row['rating']
                            
                            # Step 1: Sentiment-rating check
                            is_mismatch, reason, sentiment = analyze_sentiment_rating_match(str(text), int(rating))
                            
                            if is_mismatch:
                                results.append({
                                    'text_': text,
                                    'rating': rating,
                                    'prediction': 'FAKE',
                                    'reason': 'Sentiment-Rating Mismatch',
                                    'details': reason,
                                    'ai_probability': 100
                                })
                            else:
                                # Step 2: AI pattern analysis
                                patterns = extract_ai_human_patterns(str(text))
                                ai_prob = calculate_ai_score(patterns)
                                
                                if ai_prob >= 70:
                                    verdict = 'FAKE (AI-Generated)'
                                elif ai_prob >= 40:
                                    verdict = 'SUSPICIOUS'
                                else:
                                    verdict = 'GENUINE'
                                
                                results.append({
                                    'text_': text,
                                    'rating': rating,
                                    'prediction': verdict,
                                    'reason': 'AI Pattern Analysis',
                                    'details': f"AI Probability: {ai_prob:.0f}%",
                                    'ai_probability': ai_prob
                                })
                        
                        results_df = pd.DataFrame(results)
                        
                        st.success("✅ Analysis complete!")
                        
                        # Summary
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Reviews", len(results_df))
                        with col2:
                            fake_count = results_df['prediction'].str.contains('FAKE').sum()
                            st.metric("Fake Reviews", fake_count)
                        with col3:
                            genuine_count = (results_df['prediction'] == 'GENUINE').sum()
                            st.metric("Genuine Reviews", genuine_count)
                        
                        # Show results
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Download
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            "📥 Download Results",
                            csv,
                            "review_analysis_results.csv",
                            "text/csv",
                            use_container_width=True
                        )
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

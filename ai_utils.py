# ai_utils.py
# Groq AI integration for PersonaTrip
# Handles: Smart Match Explanation, Trip Itinerary (Day 2)

import os
import json
from groq import Groq

# Initialize client — set GROQ_API_KEY in your environment or .env
client = Groq(api_key=os.getenv("GROQ_API_KEY", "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"))

MODEL = "llama-3.3-70b-versatile"   # Fast, free, great quality


# ─────────────────────────────────────────────────────────────
#  FEATURE 1: Smart AI Match Explanation
#  Called from recommend.py for each top destination
# ─────────────────────────────────────────────────────────────

def generate_smart_explanation(destination, state, personality, user_input, match_score):
    """
    Generates a natural, personalised explanation for why a destination
    suits this specific user based on their OCEAN traits and preferences.
    Returns a plain string (1-2 sentences).
    """

    # Build readable personality summary
    trait_labels = {
        "openness":          ("low", "high"),
        "conscientiousness": ("spontaneous", "highly organised"),
        "extraversion":      ("introverted", "extroverted"),
        "agreeableness":     ("independent", "cooperative"),
        "neuroticism":       ("emotionally stable", "stress-sensitive"),
    }

    personality_desc = []
    if personality:
        for trait, (low_lbl, high_lbl) in trait_labels.items():
            score = personality.get(trait, 0.5)
            if score >= 0.65:
                personality_desc.append(f"{high_lbl} ({trait})")
            elif score <= 0.35:
                personality_desc.append(f"{low_lbl} ({trait})")

    # Build selected preferences summary
    selected_prefs = []
    pref_labels = {
        "Climate_Warm": "warm climate", "Climate_Cold": "cold climate",
        "Climate_Moderate": "moderate climate",
        "Budget_Low": "budget travel", "Budget_Medium": "mid-range budget",
        "Budget_High": "luxury travel",
        "Solo": "solo travel", "Couple": "couple travel",
        "Family": "family trips", "Group": "group travel",
        "Beaches": "beaches", "Culture": "cultural experiences",
        "Food": "food exploration", "History": "historical sites",
        "Nature": "nature", "Nightlife": "nightlife",
        "Photography": "photography", "Relaxation": "relaxation",
        "Adventure": "adventure activities", "Trekking": "trekking",
        "Sightseeing": "sightseeing", "Shopping": "shopping",
        "Safari": "safari", "Spiritual": "spiritual experiences",
    }
    for key, label in pref_labels.items():
        if user_input.get(key, 0) == 1:
            selected_prefs.append(label)

    score_pct = int(match_score * 100)

    prompt = f"""You are a friendly, knowledgeable travel advisor for an AI travel app called PersonaTrip.

Write exactly 2 sentences explaining why {destination} ({state}) is a {score_pct}% personality match for this traveller.

Their personality traits: {", ".join(personality_desc) if personality_desc else "balanced personality"}
Their travel preferences: {", ".join(selected_prefs[:6]) if selected_prefs else "general travel"}

Rules:
- Be specific to {destination} — mention something real about the place
- Connect their personality/preferences to what makes this destination perfect
- Sound warm and enthusiastic, not robotic
- NO bullet points, NO lists — just 2 flowing sentences
- Do NOT start with "I" or mention PersonaTrip
- Keep it under 60 words total"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0.75,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Groq error - explanation] {e}")
        # Graceful fallback to rule-based explanation
        if selected_prefs:
            return f"{destination} perfectly aligns with your love of {', '.join(selected_prefs[:3])}. Your personality profile makes this an ideal match for your travel style."
        return f"{destination} is a strong match for your unique personality and travel preferences."


# ─────────────────────────────────────────────────────────────
#  FEATURE 2: AI Trip Itinerary Generator  (Day 2 feature)
#  Route: /itinerary/<destination>
# ─────────────────────────────────────────────────────────────

def generate_itinerary(destination, state, personality, user_input, days=3):
    """
    Generates a day-by-day travel itinerary personalised to the user.
    Returns a dict with structured day plans.
    """

    # Build context
    budget = "budget" if user_input.get("Budget_Low") else ("luxury" if user_input.get("Budget_High") else "mid-range")
    travel_types = [t for t in ["Solo", "Couple", "Family", "Group"] if user_input.get(t)]
    travel_type = travel_types[0] if travel_types else "Solo"

    interests = [k for k in ["Beaches","Culture","Food","History","Nature","Nightlife",
                              "Photography","Relaxation","Adventure","Trekking",
                              "Sightseeing","Shopping","Spiritual"] if user_input.get(k)]

    openness = personality.get("openness", 0.5) if personality else 0.5
    extraversion = personality.get("extraversion", 0.5) if personality else 0.5

    pace = "relaxed and unhurried" if openness < 0.5 else "adventurous and packed"
    social = "quiet, off-the-beaten-path spots" if extraversion < 0.4 else "vibrant local experiences and social spaces"

    prompt = f"""You are an expert travel planner. Create a {days}-day personalised itinerary for {destination}, {state}, India.

Traveller profile:
- Budget: {budget}
- Travel type: {travel_type}
- Interests: {", ".join(interests[:5]) if interests else "general sightseeing"}
- Personality: prefers {pace} travel, enjoys {social}

Return ONLY valid JSON in this exact format (no extra text, no markdown):
{{
  "destination": "{destination}",
  "duration": "{days} Days",
  "summary": "one sentence about why this trip suits them",
  "days": [
    {{
      "day": 1,
      "title": "Day title",
      "morning": "Morning activity with specific place names",
      "afternoon": "Afternoon activity with specific place names",
      "evening": "Evening activity with specific place names",
      "tip": "One personalised insider tip for this day"
    }}
  ]
}}"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1200,
            temperature=0.7,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown code blocks if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except Exception as e:
        print(f"[Groq error - itinerary] {e}")
        return None


# ─────────────────────────────────────────────────────────────
#  FEATURE 3: Destination Chatbot  (Day 2 feature)
#  Single-turn Q&A about a destination
# ─────────────────────────────────────────────────────────────

def destination_chat(destination, state, question, personality=None):
    """
    Answers a traveller's question about a specific destination.
    Returns a plain string answer.
    """

    context = ""
    if personality:
        openness = personality.get("openness", 0.5)
        extraversion = personality.get("extraversion", 0.5)
        context = f"The traveller has {'high' if openness > 0.6 else 'moderate'} openness and is {'extroverted' if extraversion > 0.6 else 'more introverted'}."

    prompt = f"""You are a knowledgeable and friendly travel guide for PersonaTrip AI.

The traveller is asking about: {destination}, {state}
{context}

Their question: {question}

Answer in 2-4 sentences. Be specific, practical, and warm. If you mention prices, note they are approximate.
Do not use bullet points. Speak directly to the traveller."""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Groq error - chatbot] {e}")
        return "I'm having trouble connecting right now. Please try again in a moment!"
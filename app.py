"""
FitNut Copilot - AI-powered Fitness and Nutrition Planning
Production-ready Streamlit application using Google Gemini
"""

import os
import json
import io
from typing import List, Optional, Dict, Any
from datetime import datetime

import streamlit as st
import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# PYDANTIC MODELS FOR VALIDATION
# ============================================================================

class ExerciseBlock(BaseModel):
    name: str
    sets: Optional[int] = None
    reps_or_time: str
    notes: str = ""
    equipment: str = ""

class WorkoutDay(BaseModel):
    day: int = Field(ge=1, le=7)
    focus: str
    warmup: str
    blocks: List[ExerciseBlock]
    cooldown: str
    substitutions: str = ""
    contraindications: str = ""

class Ingredient(BaseModel):
    item: str
    qty: str
    unit: str

class Macros(BaseModel):
    protein_g: float
    carbs_g: float
    fat_g: float

class Meal(BaseModel):
    type: str
    title: str
    kcal: int
    macros: Macros
    ingredients: List[Ingredient]
    steps: List[str]
    prep_time_min: int
    difficulty: str
    pantry_matches: List[str] = Field(default_factory=list)
    substitutes: List[str] = Field(default_factory=list)

class MealDay(BaseModel):
    day: int = Field(ge=1, le=7)
    meals: List[Meal]

class ShoppingItem(BaseModel):
    item: str
    qty: str
    unit: str
    reason: str = ""

class FitnessPlan(BaseModel):
    workout_plan: List[WorkoutDay]
    meals_plan: List[MealDay]
    shopping_list: List[ShoppingItem]
    rationale: List[str]

# ============================================================================
# GEMINI CLIENT INITIALIZATION
# ============================================================================

def get_gemini_client():
    """Initialize Gemini client with API key from environment"""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        st.error("⚠️ GEMINI_API_KEY not found. Please add it to your environment variables.")
        st.stop()
    return genai.Client(api_key=api_key)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def init_session_state():
    """Initialize all session state variables"""
    if "page" not in st.session_state:
        st.session_state.page = "landing"
    if "profile" not in st.session_state:
        st.session_state.profile = {}
    if "plan" not in st.session_state:
        st.session_state.plan = None
    if "generating" not in st.session_state:
        st.session_state.generating = False

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def calculate_tdee(gender: str, age: int, height_cm: float, weight_kg: float, activity_level: str) -> int:
    """Calculate Total Daily Energy Expenditure using Mifflin-St Jeor equation"""
    # BMR calculation
    if gender.lower() in ["male", "m"]:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    
    # Activity multipliers
    activity_multipliers = {
        "Sedentary": 1.2,
        "Lightly active": 1.375,
        "Moderately active": 1.55,
        "Very active": 1.725
    }
    
    multiplier = activity_multipliers.get(activity_level, 1.2)
    tdee = bmr * multiplier
    
    return int(tdee)

def convert_height_to_cm(value: float, unit: str) -> float:
    """Convert height to centimeters"""
    if unit == "in":
        return value * 2.54
    return value

def convert_weight_to_kg(value: float, unit: str) -> float:
    """Convert weight to kilograms"""
    if unit == "lb":
        return value * 0.453592
    return value

def validate_required_fields(profile: dict) -> bool:
    """Check if all required fields are filled"""
    required = [
        "gender", "age", "height_value", "height_unit", "weight_value", "weight_unit",
        "goal", "activity_level", "days_per_week", "minutes_per_workout",
        "dietary_style", "kitchen_access", "meal_prep_time", "safety_acknowledged"
    ]
    return all(profile.get(field) for field in required) and profile.get("safety_acknowledged", False)

# ============================================================================
# GEMINI PLAN GENERATION
# ============================================================================

def generate_plan_with_gemini(profile: dict) -> Optional[FitnessPlan]:
    """Generate fitness and nutrition plan using Gemini AI"""
    client = get_gemini_client()
    
    # Build user profile JSON
    user_profile = {
        "demographics": {
            "gender": profile.get("gender"),
            "age": profile.get("age"),
            "height_cm": convert_height_to_cm(profile.get("height_value", 0), profile.get("height_unit", "cm")),
            "weight_kg": convert_weight_to_kg(profile.get("weight_value", 0), profile.get("weight_unit", "kg")),
            "goal": profile.get("goal"),
            "activity_level": profile.get("activity_level"),
            "medical_conditions": profile.get("medical_conditions", [])
        },
        "equipment": {
            "cardio": profile.get("cardio_equipment", []),
            "strength": profile.get("strength_equipment", []),
            "days_per_week": profile.get("days_per_week"),
            "minutes_per_workout": profile.get("minutes_per_workout")
        },
        "nutrition": {
            "dietary_style": profile.get("dietary_style"),
            "allergies": profile.get("allergies", []),
            "dislikes": profile.get("dislikes", ""),
            "kitchen_access": profile.get("kitchen_access"),
            "meal_prep_time": profile.get("meal_prep_time"),
            "pantry_items": profile.get("pantry_items", "")
        }
    }
    
    # Construct the prompt
    prompt = f"""You are a certified fitness and nutrition planning assistant. Given the USER_PROFILE below, return STRICT JSON only matching the OUTPUT_SCHEMA.

Constraints:
- Generate exactly 7 days for both workout and meal plans
- Respect equipment availability and medical constraints
- Use pantry items opportunistically; suggest substitutes when missing
- Create realistic volumes; beginner-safe unless profile suggests advanced
- Meals: balanced, simple, aligned to dietary style; include accurate macros and calories
- For medical conditions like joint pain: emphasize low-impact exercises
- For pregnant/postpartum: avoid high-risk movements and include medical clearance note
- If no equipment: generate purely bodyweight exercises
- If microwave only: restrict cooking steps to simple heating/assembly
- If allergies conflict with pantry items: exclude automatically and explain
- NO extra prose; return ONLY valid JSON

USER_PROFILE:
{json.dumps(user_profile, indent=2)}

OUTPUT_SCHEMA:
{{
  "workout_plan": [
    {{
      "day": 1,
      "focus": "Upper Body Strength",
      "warmup": "5-10 min description",
      "blocks": [
        {{
          "name": "Exercise name",
          "sets": 3,
          "reps_or_time": "10 reps" or "30 seconds",
          "notes": "Form cues or modifications",
          "equipment": "Dumbbells" or "Bodyweight"
        }}
      ],
      "cooldown": "5 min description",
      "substitutions": "Alternative exercises if equipment unavailable",
      "contraindications": "Warnings for medical conditions"
    }}
  ],
  "meals_plan": [
    {{
      "day": 1,
      "meals": [
        {{
          "type": "Breakfast",
          "title": "Recipe name",
          "kcal": 450,
          "macros": {{"protein_g": 25, "carbs_g": 50, "fat_g": 15}},
          "ingredients": [{{"item": "Eggs", "qty": "2", "unit": "whole"}}],
          "steps": ["Step 1", "Step 2"],
          "prep_time_min": 15,
          "difficulty": "Easy",
          "pantry_matches": ["Eggs"],
          "substitutes": ["Can use egg whites instead"]
        }}
      ]
    }}
  ],
  "shopping_list": [
    {{"item": "Chicken breast", "qty": "1.5", "unit": "kg", "reason": "For lunches day 1-4"}}
  ],
  "rationale": [
    "Point explaining why workout plan matches user goals",
    "Point explaining nutrition strategy"
  ]
}}

Return ONLY the JSON object, no additional text."""

    try:
        # First attempt with structured output
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                response_mime_type="application/json"
            )
        )
        
        if not response.text:
            st.error("Empty response from Gemini")
            return None
        
        # Parse and validate JSON
        plan_data = json.loads(response.text)
        plan = FitnessPlan(**plan_data)
        return plan
        
    except json.JSONDecodeError as e:
        st.warning(f"JSON parsing error: {e}. Retrying with lower temperature...")
        
        # Retry with even lower temperature
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json"
                )
            )
            
            if response.text:
                plan_data = json.loads(response.text)
                plan = FitnessPlan(**plan_data)
                return plan
        except Exception as retry_error:
            st.error(f"Failed to generate valid plan: {retry_error}")
            return None
            
    except Exception as e:
        st.error(f"Error generating plan: {e}")
        return None

# ============================================================================
# PAGE RENDERING FUNCTIONS
# ============================================================================

def render_navbar():
    """Render top navigation bar"""
    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    
    with col1:
        st.markdown("### 🏋️ FitNut Copilot")
    
    with col2:
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.page = "landing"
            st.rerun()
    
    with col3:
        if st.button("📋 Plan", use_container_width=True):
            st.session_state.page = "questionnaire"
            st.rerun()
    
    with col4:
        disabled = st.session_state.plan is None
        if st.button("📊 Results", use_container_width=True, disabled=disabled):
            st.session_state.page = "results"
            st.rerun()
    
    st.divider()

def render_landing():
    """Render landing page with hero section"""
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Hero section - centered
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align: center;'>
            <h1 style='font-size: 3em; margin-bottom: 0.2em;'>🏋️ FitNut Copilot</h1>
            <h3 style='color: #666; font-weight: 400; margin-bottom: 2em;'>
                Your AI Copilot that adapts to your fitness and nutrition goals.
            </h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Primary CTA button
        if st.button("🚀 Join / Log in", type="primary", use_container_width=True):
            st.session_state.page = "questionnaire"
            st.rerun()
        
        st.markdown("<div style='text-align: center; margin-top: 1em;'>", unsafe_allow_html=True)
        if st.button("Continue as guest", use_container_width=False):
            st.session_state.page = "questionnaire"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

def render_profile_snapshot(profile: dict):
    """Render live-updating profile snapshot card"""
    st.markdown("#### 📸 Profile Snapshot")
    
    with st.container():
        st.markdown("""
        <style>
        .snapshot-card {
            background-color: #f0f2f6;
            padding: 1em;
            border-radius: 0.5em;
            margin-bottom: 1em;
        }
        </style>
        """, unsafe_allow_html=True)
        
        if profile.get("gender"):
            st.write(f"**Gender:** {profile['gender']}")
        if profile.get("age"):
            st.write(f"**Age:** {profile['age']} years")
        if profile.get("height_value"):
            st.write(f"**Height:** {profile['height_value']} {profile.get('height_unit', 'cm')}")
        if profile.get("weight_value"):
            st.write(f"**Weight:** {profile['weight_value']} {profile.get('weight_unit', 'kg')}")
        if profile.get("goal"):
            st.write(f"**Goal:** {profile['goal']}")
        if profile.get("dietary_style"):
            st.write(f"**Diet:** {profile['dietary_style']}")
        if profile.get("days_per_week"):
            st.write(f"**Workout Frequency:** {profile['days_per_week']} days/week")
        if profile.get("minutes_per_workout"):
            st.write(f"**Session Length:** {profile['minutes_per_workout']} min")
        
        # Show equipment summary
        equip_count = len(profile.get("cardio_equipment", [])) + len(profile.get("strength_equipment", []))
        if equip_count > 0:
            st.write(f"**Equipment:** {equip_count} items selected")
        
        # Show dietary restrictions
        allergies = profile.get("allergies", [])
        if allergies and "None" not in allergies:
            st.write(f"**Allergies:** {', '.join(allergies)}")

def render_questionnaire():
    """Render comprehensive questionnaire with two-column layout"""
    st.markdown("### 📋 Your Fitness & Nutrition Profile")
    st.write("Fill out the form below to generate your personalized 7-day plan.")
    
    # Two-column layout: Left = inputs, Right = snapshot
    left_col, right_col = st.columns([2, 1])
    
    with left_col:
        # PROFILE SECTION
        with st.expander("👤 Profile", expanded=True):
            st.session_state.profile["gender"] = st.selectbox(
                "Gender",
                ["", "Female", "Male", "Non-binary", "Prefer not to say"],
                index=0 if not st.session_state.profile.get("gender") else 
                      ["", "Female", "Male", "Non-binary", "Prefer not to say"].index(st.session_state.profile["gender"])
            )
            
            st.session_state.profile["age"] = st.number_input(
                "Age (years)",
                min_value=18,
                max_value=90,
                value=st.session_state.profile.get("age", 30),
                help="Your age helps calculate calorie needs"
            )
            
            col_h1, col_h2 = st.columns([2, 1])
            with col_h1:
                st.session_state.profile["height_value"] = st.number_input(
                    "Height",
                    min_value=0.0,
                    max_value=300.0,
                    value=st.session_state.profile.get("height_value", 170.0),
                    step=1.0
                )
            with col_h2:
                st.session_state.profile["height_unit"] = st.selectbox(
                    "Unit",
                    ["cm", "in"],
                    index=0 if st.session_state.profile.get("height_unit", "cm") == "cm" else 1,
                    key="height_unit_select"
                )
            
            col_w1, col_w2 = st.columns([2, 1])
            with col_w1:
                st.session_state.profile["weight_value"] = st.number_input(
                    "Weight",
                    min_value=0.0,
                    max_value=500.0,
                    value=st.session_state.profile.get("weight_value", 70.0),
                    step=0.1
                )
            with col_w2:
                st.session_state.profile["weight_unit"] = st.selectbox(
                    "Unit",
                    ["kg", "lb"],
                    index=0 if st.session_state.profile.get("weight_unit", "kg") == "kg" else 1,
                    key="weight_unit_select"
                )
            
            st.session_state.profile["goal"] = st.selectbox(
                "Primary Goal",
                ["", "Fat loss", "Muscle gain", "General fitness", "Endurance", "Recomp"],
                index=0 if not st.session_state.profile.get("goal") else 
                      ["", "Fat loss", "Muscle gain", "General fitness", "Endurance", "Recomp"].index(st.session_state.profile["goal"])
            )
            
            st.session_state.profile["activity_level"] = st.selectbox(
                "Activity Level",
                ["", "Sedentary", "Lightly active", "Moderately active", "Very active"],
                index=0 if not st.session_state.profile.get("activity_level") else 
                      ["", "Sedentary", "Lightly active", "Moderately active", "Very active"].index(st.session_state.profile["activity_level"]),
                help="Sedentary: desk job, little exercise | Lightly active: 1-3 days/week | Moderately: 3-5 days/week | Very: 6-7 days/week"
            )
            
            st.write("**Medical Conditions** (select all that apply)")
            conditions = ["Hypertension", "Type 2 Diabetes", "PCOS", "Thyroid Issues", 
                         "High Cholesterol", "Joint Pain/Arthritis", "Pregnant/Postpartum"]
            selected_conditions = []
            for condition in conditions:
                if st.checkbox(condition, key=f"med_{condition}"):
                    selected_conditions.append(condition)
            
            other_condition = st.text_input("Other condition (specify)", key="med_other")
            if other_condition:
                selected_conditions.append(other_condition)
            
            st.session_state.profile["medical_conditions"] = selected_conditions
        
        # EQUIPMENT SECTION
        with st.expander("🏋️ Equipment Availability", expanded=True):
            st.write("**Cardio Equipment**")
            cardio_options = ["Treadmill", "Elliptical", "Stationary Bike", "Rowing Machine", "None"]
            selected_cardio = []
            for option in cardio_options:
                if st.checkbox(option, key=f"cardio_{option}"):
                    selected_cardio.append(option)
            st.session_state.profile["cardio_equipment"] = selected_cardio
            
            st.write("**Strength Equipment**")
            strength_options = ["Dumbbells (light/med/heavy)", "Kettlebells", "Barbells", 
                              "Resistance Bands", "Pull-up Bar", "Cable Machine", 
                              "Machines", "Bodyweight only"]
            selected_strength = []
            for option in strength_options:
                if st.checkbox(option, key=f"strength_{option}"):
                    selected_strength.append(option)
            st.session_state.profile["strength_equipment"] = selected_strength
            
            st.session_state.profile["days_per_week"] = st.slider(
                "Days per week available for workouts",
                min_value=2,
                max_value=7,
                value=st.session_state.profile.get("days_per_week", 4),
                help="How many days per week can you commit to working out?"
            )
            
            st.session_state.profile["minutes_per_workout"] = st.slider(
                "Minutes per workout",
                min_value=20,
                max_value=90,
                value=st.session_state.profile.get("minutes_per_workout", 45),
                step=5,
                help="Typical workout session length"
            )
        
        # DIET & PANTRY SECTION
        with st.expander("🥗 Diet & Pantry", expanded=True):
            st.session_state.profile["dietary_style"] = st.selectbox(
                "Dietary Style",
                ["", "Omnivore", "Vegetarian", "Vegan", "Pescatarian", "Mediterranean", 
                 "High-Protein", "Low-Carb", "Low-Glycemic"],
                index=0 if not st.session_state.profile.get("dietary_style") else 
                      ["", "Omnivore", "Vegetarian", "Vegan", "Pescatarian", "Mediterranean", 
                       "High-Protein", "Low-Carb", "Low-Glycemic"].index(st.session_state.profile["dietary_style"])
            )
            
            st.write("**Allergies** (select all that apply)")
            allergy_options = ["Peanuts", "Tree Nuts", "Dairy", "Eggs", "Soy", "Gluten", "Shellfish", "None"]
            selected_allergies = []
            for allergy in allergy_options:
                if st.checkbox(allergy, key=f"allergy_{allergy}"):
                    selected_allergies.append(allergy)
            st.session_state.profile["allergies"] = selected_allergies
            
            st.session_state.profile["dislikes"] = st.text_area(
                "Foods you dislike (comma-separated)",
                value=st.session_state.profile.get("dislikes", ""),
                placeholder="e.g., mushrooms, cilantro, anchovies"
            )
            
            st.session_state.profile["kitchen_access"] = st.selectbox(
                "Kitchen Access",
                ["", "Full kitchen", "Microwave only", "No cooking"],
                index=0 if not st.session_state.profile.get("kitchen_access") else 
                      ["", "Full kitchen", "Microwave only", "No cooking"].index(st.session_state.profile["kitchen_access"])
            )
            
            st.session_state.profile["meal_prep_time"] = st.slider(
                "Meal Prep Time (minutes per meal)",
                min_value=5,
                max_value=60,
                value=st.session_state.profile.get("meal_prep_time", 20),
                step=5,
                help="Average time you can spend preparing each meal"
            )
            
            st.session_state.profile["pantry_items"] = st.text_area(
                "Pantry / Fridge On-Hand (comma-separated ingredients)",
                value=st.session_state.profile.get("pantry_items", ""),
                placeholder="e.g., rice, chicken breast, eggs, spinach, olive oil, beans",
                help="List ingredients you already have - the plan will prioritize using these"
            )
        
        # PRIVACY & SAFETY SECTION
        with st.expander("⚠️ Privacy & Safety", expanded=True):
            st.session_state.profile["safety_acknowledged"] = st.checkbox(
                "I acknowledge that this is not medical advice. I will consult a professional for personalized care.",
                value=st.session_state.profile.get("safety_acknowledged", False)
            )
        
        # GENERATE BUTTON
        st.markdown("<br>", unsafe_allow_html=True)
        can_generate = validate_required_fields(st.session_state.profile)
        
        if st.button("🎯 Generate Plan", type="primary", disabled=not can_generate, use_container_width=True):
            st.session_state.generating = True
            with st.spinner("🔮 Generating your personalized plan... This may take 30-60 seconds."):
                plan = generate_plan_with_gemini(st.session_state.profile)
                if plan:
                    st.session_state.plan = plan
                    st.session_state.page = "results"
                    st.success("✅ Plan generated successfully!")
                    st.rerun()
                else:
                    st.error("Failed to generate plan. Please try again.")
            st.session_state.generating = False
        
        if not can_generate:
            st.warning("⚠️ Please fill all required fields and acknowledge the safety disclaimer to generate your plan.")
    
    with right_col:
        render_profile_snapshot(st.session_state.profile)

def render_results():
    """Render plan output page with workout and meal tabs"""
    if not st.session_state.plan:
        st.warning("No plan generated yet. Please complete the questionnaire first.")
        if st.button("Go to Questionnaire"):
            st.session_state.page = "questionnaire"
            st.rerun()
        return
    
    plan: FitnessPlan = st.session_state.plan
    profile = st.session_state.profile
    
    st.markdown("### 🎉 Your Personalized 7-Day Plan")
    
    # Summary chips
    st.markdown("#### Plan Summary")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Goal", profile.get("goal", "N/A"))
    with col2:
        st.metric("Days/Week", f"{profile.get('days_per_week', 0)}")
    with col3:
        st.metric("Min/Workout", f"{profile.get('minutes_per_workout', 0)}")
    with col4:
        equip_count = len(profile.get("cardio_equipment", [])) + len(profile.get("strength_equipment", []))
        st.metric("Equipment", f"{equip_count} items")
    with col5:
        st.metric("Diet", profile.get("dietary_style", "N/A"))
    
    st.divider()
    
    # Calculate TDEE and compare with plan
    height_cm = convert_height_to_cm(profile.get("height_value", 170), profile.get("height_unit", "cm"))
    weight_kg = convert_weight_to_kg(profile.get("weight_value", 70), profile.get("weight_unit", "kg"))
    tdee = calculate_tdee(
        profile.get("gender", "Female"),
        profile.get("age", 30),
        height_cm,
        weight_kg,
        profile.get("activity_level", "Moderately active")
    )
    
    # Calculate average daily calories from plan
    total_calories = 0
    meal_count = 0
    for day in plan.meals_plan:
        for meal in day.meals:
            total_calories += meal.kcal
            meal_count += 1
    
    avg_daily_calories = total_calories / 7 if meal_count > 0 else 0
    calorie_delta = avg_daily_calories - tdee
    delta_percent = (calorie_delta / tdee * 100) if tdee > 0 else 0
    
    # Display calorie comparison banner
    if abs(delta_percent) > 15:
        st.warning(f"⚠️ Plan calories ({int(avg_daily_calories)}/day) differ from TDEE ({tdee}/day) by {abs(delta_percent):.1f}%. Consider adjusting portion sizes.")
    else:
        st.info(f"✅ Daily calories: ~{int(avg_daily_calories)} (TDEE: {tdee})")
    
    # Main content tabs
    tab1, tab2 = st.tabs(["🏋️ Workout Plan", "🍽️ Meals Plan"])
    
    with tab1:
        st.markdown("### 7-Day Workout Plan")
        
        for workout in plan.workout_plan:
            with st.expander(f"**Day {workout.day}: {workout.focus}**", expanded=False):
                st.write(f"**Warm-up ({workout.warmup.split()[0] if workout.warmup else '5-10'} min):** {workout.warmup}")
                
                st.write("**Main Workout:**")
                for block in workout.blocks:
                    sets_info = f"{block.sets}x " if block.sets else ""
                    equip_info = f" ({block.equipment})" if block.equipment else ""
                    st.write(f"- **{block.name}**: {sets_info}{block.reps_or_time}{equip_info}")
                    if block.notes:
                        st.write(f"  *{block.notes}*")
                
                st.write(f"**Cool-down:** {workout.cooldown}")
                
                if workout.substitutions:
                    st.info(f"**Substitutions:** {workout.substitutions}")
                
                if workout.contraindications:
                    st.warning(f"**⚠️ Important:** {workout.contraindications}")
    
    with tab2:
        st.markdown("### 7-Day Meal Plan")
        
        for meal_day in plan.meals_plan:
            with st.expander(f"**Day {meal_day.day}**", expanded=False):
                for meal in meal_day.meals:
                    st.markdown(f"#### {meal.type}: {meal.title}")
                    
                    col_cal, col_pro, col_carb, col_fat, col_time = st.columns(5)
                    with col_cal:
                        st.metric("Calories", meal.kcal)
                    with col_pro:
                        st.metric("Protein", f"{meal.macros.protein_g}g")
                    with col_carb:
                        st.metric("Carbs", f"{meal.macros.carbs_g}g")
                    with col_fat:
                        st.metric("Fat", f"{meal.macros.fat_g}g")
                    with col_time:
                        st.metric("Prep", f"{meal.prep_time_min}m")
                    
                    st.write(f"**Difficulty:** {meal.difficulty}")
                    
                    st.write("**Ingredients:**")
                    for ing in meal.ingredients:
                        st.write(f"- {ing.qty} {ing.unit} {ing.item}")
                    
                    st.write("**Steps:**")
                    for i, step in enumerate(meal.steps, 1):
                        st.write(f"{i}. {step}")
                    
                    if meal.pantry_matches:
                        st.success(f"✅ Using from pantry: {', '.join(meal.pantry_matches)}")
                    
                    if meal.substitutes:
                        st.info(f"**Substitutes:** {', '.join(meal.substitutes)}")
                    
                    st.divider()
        
        # Shopping List
        st.markdown("### 🛒 Shopping List")
        if plan.shopping_list:
            shopping_df = pd.DataFrame([
                {
                    "Item": item.item,
                    "Quantity": f"{item.qty} {item.unit}",
                    "Reason": item.reason
                }
                for item in plan.shopping_list
            ])
            st.dataframe(shopping_df, use_container_width=True, hide_index=True)
        else:
            st.info("No additional items needed - you have everything in your pantry!")
    
    # Right column: Rationale
    st.markdown("### 💡 Why This Plan?")
    for point in plan.rationale:
        st.write(f"- {point}")
    
    st.divider()
    
    # Export buttons
    col_export1, col_export2 = st.columns(2)
    
    with col_export1:
        # CSV Export
        csv_data = export_plan_as_csv(plan)
        st.download_button(
            label="📥 Download as CSV",
            data=csv_data,
            file_name=f"fitnut_plan_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col_export2:
        # Markdown Export
        md_data = export_plan_as_markdown(plan, profile)
        st.download_button(
            label="📋 Copy as Markdown",
            data=md_data,
            file_name=f"fitnut_plan_{datetime.now().strftime('%Y%m%d')}.md",
            mime="text/markdown",
            use_container_width=True
        )
    
    # Weekly macro summary
    st.markdown("### 📊 Weekly Nutrition Summary")
    daily_macros = []
    for meal_day in plan.meals_plan:
        day_protein = sum(meal.macros.protein_g for meal in meal_day.meals)
        day_carbs = sum(meal.macros.carbs_g for meal in meal_day.meals)
        day_fat = sum(meal.macros.fat_g for meal in meal_day.meals)
        day_kcal = sum(meal.kcal for meal in meal_day.meals)
        daily_macros.append({
            "Day": meal_day.day,
            "Calories": int(day_kcal),
            "Protein (g)": round(day_protein, 1),
            "Carbs (g)": round(day_carbs, 1),
            "Fat (g)": round(day_fat, 1)
        })
    
    macro_df = pd.DataFrame(daily_macros)
    
    # Add weekly totals
    totals = {
        "Day": "Weekly Avg",
        "Calories": int(macro_df["Calories"].mean()),
        "Protein (g)": round(macro_df["Protein (g)"].mean(), 1),
        "Carbs (g)": round(macro_df["Carbs (g)"].mean(), 1),
        "Fat (g)": round(macro_df["Fat (g)"].mean(), 1)
    }
    
    macro_df = pd.concat([macro_df, pd.DataFrame([totals])], ignore_index=True)
    st.dataframe(macro_df, use_container_width=True, hide_index=True)

def export_plan_as_csv(plan: FitnessPlan) -> str:
    """Export plan as CSV format"""
    output = io.StringIO()
    
    # Workout plan
    output.write("WORKOUT PLAN\n")
    output.write("Day,Focus,Warmup,Exercise,Sets,Reps/Time,Notes,Equipment,Cooldown\n")
    for workout in plan.workout_plan:
        for i, block in enumerate(workout.blocks):
            warmup = workout.warmup if i == 0 else ""
            cooldown = workout.cooldown if i == len(workout.blocks) - 1 else ""
            output.write(f"{workout.day},{workout.focus},{warmup},{block.name},{block.sets or ''},{block.reps_or_time},{block.notes},{block.equipment},{cooldown}\n")
    
    output.write("\n")
    
    # Meal plan
    output.write("MEAL PLAN\n")
    output.write("Day,Meal Type,Recipe,Calories,Protein(g),Carbs(g),Fat(g),Prep Time(min),Difficulty\n")
    for meal_day in plan.meals_plan:
        for meal in meal_day.meals:
            output.write(f"{meal_day.day},{meal.type},{meal.title},{meal.kcal},{meal.macros.protein_g},{meal.macros.carbs_g},{meal.macros.fat_g},{meal.prep_time_min},{meal.difficulty}\n")
    
    output.write("\n")
    
    # Shopping list
    output.write("SHOPPING LIST\n")
    output.write("Item,Quantity,Unit,Reason\n")
    for item in plan.shopping_list:
        output.write(f"{item.item},{item.qty},{item.unit},{item.reason}\n")
    
    return output.getvalue()

def export_plan_as_markdown(plan: FitnessPlan, profile: dict) -> str:
    """Export plan as Markdown format"""
    output = io.StringIO()
    
    output.write(f"# FitNut Copilot - Your Personalized 7-Day Plan\n\n")
    output.write(f"**Generated:** {datetime.now().strftime('%B %d, %Y')}\n\n")
    
    output.write(f"## Profile Summary\n\n")
    output.write(f"- **Goal:** {profile.get('goal', 'N/A')}\n")
    output.write(f"- **Dietary Style:** {profile.get('dietary_style', 'N/A')}\n")
    output.write(f"- **Workout Frequency:** {profile.get('days_per_week', 0)} days/week\n")
    output.write(f"- **Session Length:** {profile.get('minutes_per_workout', 0)} minutes\n\n")
    
    output.write(f"## 7-Day Workout Plan\n\n")
    for workout in plan.workout_plan:
        output.write(f"### Day {workout.day}: {workout.focus}\n\n")
        output.write(f"**Warm-up:** {workout.warmup}\n\n")
        output.write(f"**Main Workout:**\n\n")
        for block in workout.blocks:
            sets_info = f"{block.sets}x " if block.sets else ""
            output.write(f"- **{block.name}**: {sets_info}{block.reps_or_time}")
            if block.equipment:
                output.write(f" ({block.equipment})")
            output.write(f"\n")
            if block.notes:
                output.write(f"  - *{block.notes}*\n")
        output.write(f"\n**Cool-down:** {workout.cooldown}\n\n")
    
    output.write(f"## 7-Day Meal Plan\n\n")
    for meal_day in plan.meals_plan:
        output.write(f"### Day {meal_day.day}\n\n")
        for meal in meal_day.meals:
            output.write(f"#### {meal.type}: {meal.title}\n\n")
            output.write(f"- **Calories:** {meal.kcal} | **Protein:** {meal.macros.protein_g}g | **Carbs:** {meal.macros.carbs_g}g | **Fat:** {meal.macros.fat_g}g\n")
            output.write(f"- **Prep Time:** {meal.prep_time_min} min | **Difficulty:** {meal.difficulty}\n\n")
            output.write(f"**Ingredients:**\n\n")
            for ing in meal.ingredients:
                output.write(f"- {ing.qty} {ing.unit} {ing.item}\n")
            output.write(f"\n**Steps:**\n\n")
            for i, step in enumerate(meal.steps, 1):
                output.write(f"{i}. {step}\n")
            output.write(f"\n")
    
    output.write(f"## Shopping List\n\n")
    for item in plan.shopping_list:
        output.write(f"- {item.qty} {item.unit} {item.item}")
        if item.reason:
            output.write(f" - *{item.reason}*")
        output.write(f"\n")
    
    output.write(f"\n## Why This Plan?\n\n")
    for point in plan.rationale:
        output.write(f"- {point}\n")
    
    return output.getvalue()

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application entry point"""
    st.set_page_config(
        page_title="FitNut Copilot",
        page_icon="🏋️",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Initialize session state
    init_session_state()
    
    # Render navigation bar (except on landing page)
    if st.session_state.page != "landing":
        render_navbar()
    
    # Route to appropriate page
    if st.session_state.page == "landing":
        render_landing()
    elif st.session_state.page == "questionnaire":
        render_questionnaire()
    elif st.session_state.page == "results":
        render_results()

if __name__ == "__main__":
    main()

# FitNut Copilot

## Overview

FitNut Copilot is an AI-powered fitness and nutrition planning application built with Streamlit and Google Gemini. The application generates personalized workout plans and meal recommendations based on user inputs, leveraging generative AI to create structured, validated fitness and nutrition data.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit for rapid web UI development
- **Design Pattern**: Single-page application with interactive forms and dynamic content rendering
- **Rationale**: Streamlit provides quick prototyping and deployment for data-driven applications with minimal frontend code, making it ideal for AI-powered tools that focus on content generation rather than complex UI interactions

### Backend Architecture
- **Language**: Python 3.x
- **Structure**: Monolithic application (app.py as main entry point)
- **Data Validation**: Pydantic models for type-safe data structures
- **Rationale**: Python's rich ecosystem for AI/ML integration combined with Pydantic's runtime validation ensures data integrity when handling AI-generated content

### AI Integration
- **Provider**: Google Gemini (via google.genai SDK)
- **Purpose**: Generate structured workout plans and nutrition recommendations
- **Structured Output**: Uses Pydantic models to enforce schema compliance for AI responses
- **Rationale**: Gemini provides advanced language understanding for personalized fitness/nutrition advice, while structured outputs ensure consistent, parseable data format

### Data Models
The application uses strongly-typed Pydantic models for:
- **WorkoutDay**: Represents daily workout structure with validation (days 1-7)
- **ExerciseBlock**: Individual exercise details with sets, reps, equipment
- **Ingredient**: Meal components with quantities and units
- **Macros**: Nutritional macronutrient tracking (protein, carbs, fat)

**Design Decision**: Pydantic validation prevents malformed AI outputs and ensures data consistency across the application. Field validators (e.g., `ge=1, le=7` for days) enforce business rules at the model level.

### Configuration Management
- **Method**: Environment variables via python-dotenv
- **Purpose**: Secure API key management and configuration separation
- **Rationale**: Keeps sensitive credentials out of source code and allows different configurations across environments

## External Dependencies

### Third-Party Services
- **Google Gemini API**: Core AI service for generating fitness and nutrition plans
  - Requires API key configuration via environment variables
  - Used for natural language understanding and structured content generation

### Python Libraries
- **streamlit**: Web application framework
- **pandas**: Data manipulation for displaying workout/meal plans in tabular format
- **google-genai**: Official Google Generative AI SDK
- **pydantic**: Data validation and settings management
- **python-dotenv**: Environment variable management

### Data Storage
- No persistent database currently implemented
- Session-based storage via Streamlit's session state (in-memory)
- **Future Consideration**: May require database integration (e.g., PostgreSQL) for user history, saved plans, or progress tracking
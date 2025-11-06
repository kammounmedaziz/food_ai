"""
AI Sport Activity Recommender
Generates a personalized list of safe exercises based on:
- Age
- Fitness goal
- Health condition(s)

Then scrapes YouTube for video tutorials demonstrating each exercise.
Uses Qwen 7B Instruct through LM Studio API.
"""

from llm_client import LLMClient
from scraping.youtube_scraper import search_youtube_videos
from ai.data_processing import DataProcessor
import json
import re

def generate_exercise_plan(age: int, goal: str, condition: str, max_videos: int = 2):
    """
    Generate personalized exercise recommendations with YouTube tutorials.
    Now includes comprehensive data processing for safety and personalization.

    Args:
        age (int): User's age
        goal (str): Fitness goal (e.g., "lose weight", "build muscle")
        condition (str): Health conditions (e.g., "arthritis", "none")
        max_videos (int): Number of YouTube videos per exercise

    Returns:
        str: Markdown-formatted exercise plan with video links
    """
    print(f"🏋️ Processing exercise plan request - Age: {age}, Goal: {goal}, Condition: {condition}")

    # Initialize data processor
    processor = DataProcessor()

    # Process all inputs through data pipeline
    try:
        processed_goal = processor.process_text(goal)
        processed_condition = processor.process_text(condition)
        processed_age = processor.process_numerical(age)

        # Enhanced age categorization using processed data
        age_num = processed_age['original']
        if age_num < 18:
            age_category = "youth"
            safety_notes = "Focus on bodyweight exercises and proper form development. Avoid heavy weights."
            risk_level = "low"
        elif age_num < 40:
            age_category = "young adult"
            safety_notes = "Can handle moderate to high intensity exercises. Balance strength and cardio."
            risk_level = "medium"
        elif age_num < 60:
            age_category = "middle-aged adult"
            safety_notes = "Balance strength training with flexibility and joint care. Include recovery days."
            risk_level = "medium"
        else:
            age_category = "senior"
            safety_notes = "Prioritize low-impact exercises and fall prevention. Focus on functional movements."
            risk_level = "high"

        print(f"✅ Data processed - Age category: {age_category}, Risk level: {risk_level}")

    except ValueError as e:
        return f"❌ **Data Processing Error**: {e}"

    llm = LLMClient()
    prompt = f"""You are a certified physiotherapist and personal trainer with expertise in adaptive fitness.

CLIENT PROFILE (processed and validated):
- Age: {processed_age['original']} years old ({age_category})
- Primary Goal: {processed_goal['cleaned_text']}
- Health Condition(s): {processed_condition['cleaned_text']}
- Safety Priority: {safety_notes}
- Risk Level: {risk_level}

DATA QUALITY ASSURANCE:
- Goal validated: {processed_goal['processing_steps']}
- Condition safety-checked: {processed_condition['processing_steps']}
- Age normalized: {processed_age['normalized']:.3f} (0-1 scale)

TASK: Create a personalized exercise program with 5 exercises.

REQUIREMENTS:
1. Consider the client's age ({age_category}) and health condition for safety
2. Choose exercises that directly support their goal: {processed_goal['cleaned_text']}
3. Include a mix of: strength, flexibility, and cardiovascular exercises
4. Provide specific exercise names (not just categories)
5. Explain WHY each exercise is suitable for THIS specific person

OUTPUT FORMAT (strictly follow this JSON structure):
[
  {{
    "name": "Specific Exercise Name",
    "reason": "Detailed explanation of why this exercise is safe and effective for a {processed_age['original']}-year-old {age_category} with {processed_condition['cleaned_text']} who wants to {processed_goal['cleaned_text']}",
    "sets_reps": "Recommended sets and repetitions or duration - adjusted for {age_category} safety",
    "difficulty": "Beginner/Intermediate/Advanced - appropriate for {age_category}"
  }}
]

SAFETY RULES (dynamically adjusted for risk level: {risk_level}):
{'- NO high-impact exercises for seniors or those with joint problems' if risk_level == 'high' else '- Low-impact exercises preferred' if risk_level == 'medium' else '- Moderate intensity exercises suitable'}
- NO heavy lifting for those with heart conditions or {processed_condition['cleaned_text']}
- NO exercises that could aggravate the stated health condition: {processed_condition['cleaned_text']}
- Focus on functional movements that improve daily life for {age_category}

Provide ONLY the JSON array, no additional text."""

    try:
        response = llm.ask(prompt, max_tokens=800, temperature=0.6)
        print(f"✅ LLM response received")
    except Exception as e:
        return f"❌ **Error contacting AI model**: {str(e)}"

    # Try to extract structured JSON
    exercises = []
    try:
        # Find JSON array in response
        json_match = re.search(r'\[[\s\S]*\]', response)
        if json_match:
            json_text = json_match.group(0)
            exercises = json.loads(json_text)
            print(f"✅ Parsed {len(exercises)} exercises from JSON")
        else:
            raise ValueError("No JSON array found")
    except Exception as e:
        print(f"⚠️ JSON parsing failed, using fallback: {str(e)}")
        # Fallback: parse lines manually
        lines = response.split('\n')
        for line in lines:
            # Look for lines with exercise patterns
            if any(keyword in line.lower() for keyword in ['exercise', 'workout', 'stretch', 'walk', 'squat', 'plank', 'push', 'pull', 'yoga', 'swim']):
                # Clean up the line
                clean_line = re.sub(r'^\d+[\.\)]\s*|\*\*|["\']', '', line).strip()
                if len(clean_line) > 3 and len(clean_line) < 100:
                    exercises.append({
                        "name": clean_line,
                        "reason": f"Recommended for {age_category} seeking to {processed_goal['cleaned_text']}",
                        "sets_reps": "As comfortable",
                        "difficulty": "Moderate"
                    })

        # Limit to 5 exercises
        exercises = exercises[:5]
        print(f"✅ Extracted {len(exercises)} exercises using fallback parsing")

    if not exercises:
        return "❌ **Error**: Could not generate exercise recommendations. Please try again with more specific information."

    # Attach YouTube videos for each exercise
    print(f"🔍 Fetching YouTube videos for {len(exercises)} exercises...")
    for ex in exercises:
        # Simplified search query for better results - just exercise name
        search_query = f"{ex['name']} exercise tutorial"
        ex["videos"] = search_youtube_videos(search_query, limit=max_videos)

    # Format final markdown output with enhanced structure
    md = f"## 💪 Your Personalized Exercise Plan\n\n"
    md += f"**Profile Summary (Processed & Validated)**\n"
    md += f"- 👤 Age: {processed_age['original']} years ({age_category})\n"
    md += f"- 🎯 Goal: {processed_goal['cleaned_text']}\n"
    md += f"- 🏥 Health Status: {processed_condition['cleaned_text']}\n"
    md += f"- ⚠️ Safety Focus: {safety_notes}\n"
    md += f"- 📊 Risk Level: {risk_level}\n\n"
    md += "---\n\n"

    for i, ex in enumerate(exercises, 1):
        difficulty_emoji = {"Beginner": "🟢", "Intermediate": "🟡", "Advanced": "🔴"}.get(ex.get("difficulty", "Moderate"), "🟡")

        md += f"### {i}. {ex['name']} {difficulty_emoji}\n\n"
        md += f"**Why this exercise?**\n{ex.get('reason', 'Recommended for your profile')}\n\n"

        if ex.get("sets_reps"):
            md += f"**📋 Recommended**: {ex['sets_reps']}\n\n"

        if ex.get("videos"):
            md += "**📺 Video Tutorials:**\n"
            for vid in ex["videos"]:
                duration = vid.get("duration", "")
                duration_text = f" ({duration})" if duration else ""
                md += f"- [{vid['title']}]({vid['link']}){duration_text}\n"
        else:
            md += "*No videos found - search YouTube manually*\n"
        md += "\n"

    md += "---\n\n"
    md += "## 💡 Important Guidelines\n\n"
    md += "**Before You Start:**\n"
    md += "- ✅ Warm up for 5-10 minutes before exercising\n"
    md += "- ✅ Stay hydrated throughout your workout\n"
    md += "- ✅ Use proper form - watch the tutorial videos carefully\n"
    md += "- ✅ Start with lower intensity and gradually progress\n\n"
    md += "**Safety First:**\n"
    md += "- 🛑 Stop immediately if you feel pain (not just discomfort)\n"
    md += "- 🛑 Consult your doctor before starting, especially with health conditions\n"
    md += "- 🛑 Skip any exercise that feels unsafe for your body\n"
    md += "- 🛑 Cool down and stretch after your workout\n\n"

    if processed_age['original'] >= 60 or "arthritis" in processed_condition['cleaned_text'].lower() or "joint" in processed_condition['cleaned_text'].lower():
        md += "**Special Note for Your Profile:**\n"
        md += "- Consider exercising with a partner for safety\n"
        md += "- Use supportive equipment (chair, wall) when needed\n"
        md += "- Focus on balance and stability exercises\n"
        md += "- Allow adequate rest days between sessions\n\n"

    md += f"*Plan generated on: {age_category} fitness protocol | Goal: {processed_goal['cleaned_text']} | Processed with safety validation*\n"

    print(f"✅ Exercise plan generated successfully with {len(exercises)} exercises")
    return md

from llm_client import LLMClient
from ai.data_processing import DataProcessor

def get_recipe_suggestion(ingredients: str, condition: str, age: int = 30) -> str:
    """
    Suggests healthy recipes based on available ingredients and health condition.
    Now includes comprehensive data processing for safety and quality.

    Args:
        ingredients (str): List of available ingredients.
        condition (str): User's health condition.
        age (int): User's age for personalization.

    Returns:
        str: Formatted recipe suggestions with nutritional facts.
    """
    print(f"👨‍🍳 Processing recipe request - Age: {age}, Condition: {condition}")

    # Initialize data processor
    processor = DataProcessor()

    # Process all inputs through data pipeline
    try:
        processed_ingredients = processor.process_text(ingredients)
        processed_condition = processor.process_text(condition)
        processed_age = processor.process_numerical(age)

        print(f"✅ Data processed - Ingredients: {processed_ingredients['word_count']} words, Age: {processed_age['original']}")

    except ValueError as e:
        return f"❌ **Data Processing Error**: {e}"

    # Enhanced prompt using processed data
    client = LLMClient()
    prompt = f"""You are a professional nutritionist and chef. Create healthy recipes using these processed inputs:

**INGREDIENTS** (processed and cleaned): {processed_ingredients['cleaned_text']}
**HEALTH CONDITION** (processed): {processed_condition['cleaned_text']}
**AGE GROUP**: {processed_age['original']} years old ({'senior' if processed_age['original'] >= 60 else 'adult' if processed_age['original'] >= 18 else 'youth'})

**DATA QUALITY INFO**:
- Ingredients validated: {processed_ingredients['processing_steps']}
- Condition safety-checked: {processed_condition['processing_steps']}
- Age normalized: {processed_age['normalized']:.3f}

Please provide 2 healthy, safe recipes that:
1. Use primarily the listed ingredients
2. Are nutritionally balanced for a {processed_age['original']}-year-old
3. Account for the health condition: {processed_condition['cleaned_text']}
4. Include approximate nutritional information per serving
5. List any additional ingredients needed (keep minimal)

Format your response as:
## Recipe 1: [Name]
**Ingredients:** [list]
**Instructions:** [step-by-step]
**Nutrition (per serving):** [calories, protein, carbs, fat]
**Notes:** [health considerations for {processed_age['original']}-year-old with {processed_condition['cleaned_text']}]

## Recipe 2: [Name]
[Same format]"""

    try:
        result = client.ask(prompt)
        print("✅ Recipe suggestions generated successfully")
        return result
    except Exception as e:
        print(f"❌ LLM Error: {e}")
        return f"❌ **Error generating recipes**: {e}"
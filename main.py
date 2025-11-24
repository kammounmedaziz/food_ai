import gradio as gr
from ai.cooking_advisor import get_recipe_suggestion
from ai.meal_analyzer import analyze_meal

def cook_tab(ingredients, condition, age):
    return get_recipe_suggestion(ingredients, condition, int(age) if age else 30)

def analyze_tab(meal, image, age, condition, goal):
    return analyze_meal(meal, image, age, condition, goal)


with gr.Blocks(title="AI Nutrition Assistant") as demo:
    gr.Markdown("# 🍱 AI Health & Fitness Assistant")
    
    with gr.Tab("🧑‍🍳 What Can I Cook?"):
        ingredients = gr.Textbox(label="Ingredients or fridge items")
        condition = gr.Textbox(label="Health condition")
        cook_age = gr.Number(label="Your Age (optional)", value=30, minimum=1, maximum=120)
        output = gr.Markdown()
        btn = gr.Button("Generate Recipes")
        btn.click(fn=cook_tab, inputs=[ingredients, condition, cook_age], outputs=output)
    
    with gr.Tab("🍽️ Is My Meal Healthy?"):
        gr.Markdown("### Analyze your meal's nutritional value")
        gr.Markdown("**Both description and image are required**")
        
        with gr.Row():
            with gr.Column():
                meal = gr.Textbox(
                    label="Meal Description (Required)", 
                    placeholder="e.g., Grilled chicken with rice and vegetables",
                    lines=3
                )
                image = gr.Image(label="Upload meal image (Required)", type="pil")
            with gr.Column():
                age = gr.Number(label="Your Age", value=30, minimum=1, maximum=120)
                condition = gr.Textbox(
                    label="Health Condition(s)", 
                    placeholder="e.g., diabetes, high blood pressure, none"
                )
                goal = gr.Textbox(
                    label="Your Goal", 
                    placeholder="e.g., lose weight, build muscle, maintain health"
                )
        
        output2 = gr.Markdown()
        btn2 = gr.Button("Analyze Meal", variant="primary")
        btn2.click(fn=analyze_tab, inputs=[meal, image, age, condition, goal], outputs=output2)

if __name__ == "__main__":
    demo.launch()
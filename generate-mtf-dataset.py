import openai
import pandas as pd
import argparse
import os
import time


def generate_female_samples( model: str, api_key: str):

    client = openai.OpenAI(api_key=api_key)
    
    all_posts = []
    
    try:
        prompt = f"""
Based on these examples of male-authored Arabic Reddit histories, generate an equivalent history that resembles the given one but in FEMALE voice.

CONTEXT:
- Maintain topic and content of the given post, just change the language and pronouns to feminine
- Focus on female language patterns: use feminine pronouns (أنتي, هي), feminine verb endings, and pronouns

Male Post:
{post}

Generate exactly equivalent that sounds like it was written by a female instead of male. Focus on:
- Show subtle depression symptoms
- Female language patterns and pronouns
- Topics and interests of given post

Output only the generated history, without numbers or formatting.
"""        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert in Arabic language and social media content generation."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_completion_tokens=3000
        )
        
        generated_text = response.choices[0].message.content.strip()
        if generated_text:
            all_posts.append(generated_text)
            print(f"✓ Generated sample")
       
            
        # Small delay to avoid rate limiting
        time.sleep(1)
        
    except Exception as e:
        print(f"❌ Unexpected error generating sample: {e}")
    
    # Create output DataFrame
    if all_posts:
        output_df = pd.DataFrame({
            'text': all_posts,
            'gender': 'F',
            'source': 'generated'
        })
        
        # Save results
        output_file = f"female-posts-{model}-{len(all_posts)}.csv"
        output_df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"✓ Successfully generated {len(all_posts)} female posts saved to {output_file}")
        
        # Print samples
        print("\nSample generated posts:")
        for i, post in enumerate(all_posts[:3]):
            print(f"{i+1}. {post}")
    else:
        print("❌ No posts were successfully generated")

def main():
    
    df = pd.read_csv("data/ann-carma.csv")
    males = df[df["gender"] == "M"]
    # loop through males
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        return
    
    generate_female_samples(api_key)

if __name__ == "__main__":
    main()
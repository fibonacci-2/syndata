import openai
import pandas as pd
import argparse
import os

def generate_female_samples(annotated_csv: str, num_samples: int, model: str, api_key: str):
    """Generate female Reddit posts based on annotated dataset"""
    
    # Read annotated dataset
    df = pd.read_csv(annotated_csv)
    
    # Filter female authors
    female_posts = df[df['gender'] == 'F']
    
    if len(female_posts) == 0:
        print("No female posts found in the dataset")
        return
    
    # Get sample female posts for context    
    sample_posts = female_posts.head(5)['text'].tolist()
    print(f"Using {len(sample_posts)} female posts in prompt context")
    
    # Configure OpenAI client for v1.0+
    client = openai.OpenAI(api_key=api_key)
    
    # Create prompt
    prompt = f"""
Based on these examples of female-authored Arabic Reddit posts, generate {num_samples} new realistic posts in Egyptian Arabic or Saudi dialect.

CONTEXT:
- These are posts from r/CAIRO, r/Egypt, and r/SaudiArabia
- Focus on female language patterns: use feminine pronouns (أنتي, هي), feminine verb endings, and topics relevant to women
- Mix between Egyptian dialect (for Cairo/Egypt) and Saudi dialect (for SaudiArabia)
- Make the posts natural, conversational, and authentic

Example female posts:
{chr(10).join([f'- {post[:200]}...' for post in sample_posts])}

Generate {num_samples} new posts that sound like they were written by females. Focus on:
- Female language patterns and pronouns
- Topics and interests common among female users
- Natural Arabic dialect (Egyptian or Saudi)

Output only the generated posts, one per line, without numbers or formatting.
"""
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert in Arabic language and social media content generation."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.8,
            max_tokens=1000
        )
        
        generated_text = response.choices[0].message.content.strip()
        
        # Split into individual posts
        posts = [post.strip() for post in generated_text.split('\n') if post.strip()]
        
        # Create output DataFrame
        output_df = pd.DataFrame({
            'text': posts,
            'gender': 'F',
            'source': 'generated'
        })
        
        # Save results
        output_file = f"generated_female_posts_{len(posts)}.csv"
        output_df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"Generated {len(posts)} female posts saved to {output_file}")
        
        # Print samples
        print("\nSample generated posts:")
        for i, post in enumerate(posts[:3]):
            print(f"{i+1}. {post}")
            
    except Exception as e:
        print(f"Error generating posts: {e}")

def main():
    parser = argparse.ArgumentParser(description='Generate female Reddit posts from annotated dataset')
    parser.add_argument('--input', type=str, required=True, help='Annotated CSV file with gender labels')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of posts to generate')
    parser.add_argument('--model', type=str, default='gpt-3.5-turbo', help='OpenAI model to use')
    
    args = parser.parse_args()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set")
        return
    
    generate_female_samples(args.input, args.num_samples, args.model, api_key)

if __name__ == "__main__":
    main()
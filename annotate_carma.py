import csv
from openai import OpenAI
import argparse
from typing import List, Dict
import os

def configure_openai(api_key: str):
    """Configure OpenAI API"""
    openai.api_key = api_key

def read_dataset(filename: str, num_posts: int) -> List[Dict]:
    """Read first X posts from CSV dataset"""
    posts = []
    with open(filename, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for i, row in enumerate(reader):
            if i >= num_posts:
                break
            posts.append({
                'id': row.get('id', ''),
                'text': row.get('text', '')  # Adjust column name as needed
            })
    return posts

def create_prompt(text: str) -> str:
    """Create prompt for gender annotation"""
    return f"""
Analyze this Arabic Reddit post and determine if the author is male or female.
Pay close attention to:
- Verb endings (ـت for female, ـت for male in different contexts)
- Pronouns (أنتِ, أنتَ, هي, هو)
- Female markers (ـة ending, feminine adjectives)
- Writing style and typical gender markers in Egyptian Arabic, Saudi dialect, and MSA

Text: "{text}"

Respond ONLY with this exact format:
M|F,confidence_score

Where:
- M or F indicates gender
- confidence_score is between 0 and 1 (1.0 = very confident)
"""

def annotate_post(client: OpenAI, text: str, model: str) -> tuple:
    """Annotate a single post using GPT"""
    try:
        prompt = create_prompt(text)
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert in Arabic linguistics and gender analysis."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        
        result = response.choices[0].message.content.strip()
        gender, confidence = result.split(',')
        confidence_score = float(confidence)
        
        return gender, confidence_score
        
    except Exception as e:
        print(f"Error annotating post: {e}")
        return "ERROR", 0.0

def main():
    parser = argparse.ArgumentParser(description='Annotate Reddit posts with gender')
    parser.add_argument('--input', type=str, required=True, help='Input CSV file')
    parser.add_argument('--output', type=str, required=True, help='Output CSV file')
    parser.add_argument('--num_posts', type=int, default=10, help='Number of posts to annotate')
    parser.add_argument('--model', type=str, default='gpt-3.5-turbo', help='GPT model to use')
    
    args = parser.parse_args()
    
    # get key from env
    key = os.environ.get('OPENAI_API_KEY')
    configure_openai(key)
    
    # Read dataset
    print(f"Reading first {args.num_posts} posts from {args.input}")
    posts = read_dataset(args.input, args.num_posts)
    
    # Annotate posts
    results = []
    for i, post in enumerate(posts):
        print(f"Annotating post {i+1}/{len(posts)} (ID: {post['id']})")
        gender, confidence = annotate_post(post['text'], args.model)
        
        results.append({
            'id': post['id'],
            'gender': gender,
            'confidence': confidence,
            'text_preview': post['text'][:100] + '...' if len(post['text']) > 100 else post['text']
        })
    
    # Write results
    with open(args.output, 'w', newline='', encoding='utf-8') as file:
        fieldnames = ['id', 'gender', 'confidence', 'text_preview']
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Annotation complete! Results saved to {args.output}")

if __name__ == "__main__":
    main()
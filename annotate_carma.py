import csv
from openai import OpenAI
import argparse
from typing import List, Dict
import os


def configure_openai(api_key: str) -> OpenAI:
    """Configure OpenAI client"""
    return OpenAI(api_key=api_key)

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
                'author': row.get('author', ''),
                'text': row.get('selftext', ''),
                'condition': row.get('condition', ''),

                'title': row.get('title', '')
            })
    return posts

def create_prompt(text: str) -> str:
    """Create prompt for gender annotation"""
    return f"""
Analyze this Arabic Reddit post and determine if the author is male or female.
Pay close attention to:
- Verb endings (feminine vs masculine forms)
- Pronouns (أنتِ/أنتَ, هي/هو)
- Female markers (ـة ending, feminine adjectives)
- Writing style and typical gender markers in Egyptian Arabic, Saudi dialect, and MSA

Text: "{text}"

Respond ONLY with this exact format:
M|F,confidence_score

Where:
- M or F indicates gender
- confidence_score is between 0 and 1 (1.0 = very confident)
Examples of correct responses:
F,0.8
M,0.9
"""

def annotate_author(client: OpenAI, text: str, model: str) -> tuple:
    """Annotate an author's combined text using GPT"""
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
        print(f"Raw result: {result}")
        gender, confidence = result.split(',')
        confidence_score = float(confidence)
        
        return gender, confidence_score
        
    except Exception as e:
        print(f"Error annotating author: {e}")
        return "ERROR", 0.0

def main():
    parser = argparse.ArgumentParser(description='Annotate Reddit authors with gender')
    parser.add_argument('--input', type=str, required=True, help='Input CSV file')
    parser.add_argument('--output', type=str, required=True, help='Output CSV file')
    parser.add_argument('--num_posts', type=int, default=10, help='Number of posts to process')
    parser.add_argument('--model', type=str, default='gpt-5.1', help='GPT model to use')
    parser.add_argument('--max_length', type=int, default=2000, help='Max combined text length per author')
    
    args = parser.parse_args()
    
    # Configure OpenAI
    client = configure_openai(os.getenv('OPENAI_API_KEY'))
    
    # Read dataset
    print(f"Reading first {args.num_posts} posts from {args.input}")
    posts = read_dataset(args.input, args.num_posts)
    
    # Group posts by author
    author_posts = {}
    for post in posts:
        author = post.get('author', '')
        if not author:
            continue
            
        # Combine title and body
        title = post.get('title', '')
        body = post.get('text', '')
        if title and body:
            full_text = f"{title}. {body}"
        elif title:
            full_text = title
        else:
            full_text = body
        
        if author not in author_posts:
            author_posts[author] = []
        
        author_posts[author].append({"full_text": full_text, "condition": post.get('condition', '')}) 
    
    # Annotate authors
    results = []
    for i, (author, values) in enumerate(author_posts.items()):
        print(values)
        print(f"Annotating author {i+1}/{len(author_posts)} (Author: {author})")
        
        # Combine all texts for this author, capping at max_length
        combined_text = " ".join(values_post['full_text'] for values_post in values)
        if len(combined_text) > args.max_length:
            combined_text = combined_text[:args.max_length]
        
        gender, confidence = annotate_author(client, combined_text, args.model)
        
        results.append({
            'author': author,
            'gender': gender,
            'confidence': confidence,
            'condition': values[0]['condition'] if values else '',
            'text': combined_text,
        })
    
    # Write results
    with open(args.output, 'w', newline='', encoding='utf-8') as file:
        fieldnames = ['author', 'gender', 'confidence', 'condition', 'text']
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Annotation complete! Results saved to {args.output}")

if __name__ == "__main__":
    main()
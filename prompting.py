import openai
import pandas as pd
import argparse
import os

SAMPLES = [
    {"text": "مش عارفه انا مرة جربت انزل حسيت بتوتر ومقدرتش اروح تاني بس هو فعلا مكان حلو والرياضه بتخليني احس اني احسن ف ممكن اضرب نفسي قلمين وانزل كده وابطل خوف", "label": "depression"},
        {"text": "مافي ولا عمر حسيت اني مع اللي بعمري، يعني لما كنت صغيره الكل يقول اكبر من عمرك وتفكيرك واعي وووو، وحسيت اني غريبه عن اقراني وبعد غريب، ولما كبرت الكل استقر بحياته وانا الآن ادور عن نفسي ومتوتره وخايفه وكأني ابي ارجع طفله", "label": "depression"},
    {"text": "سوء اخلاق العرب بخزو وبعرو الا من رحم ربي.. ما الهم دخل بالاسلام .. بس بالاسم .. الشباب معقد ووقح ووهمجي,", "label": "depression"},
    {"text": "الاكل في الهواء الطلق بدون غطا ع الوجه. الاحساس بالامان مع الام او الاب,", "label": "control"},
    {"text": "اللي بعمله بلوك هنا مينفعش اشيله تاني ولا ايه عشان بلكت واحد حبيبي بالغلط وانا ببلك كم علق", "label": "control"},

]
def generate_female_samples(num_samples: int, model: str, api_key: str):

    # Get sample female posts for context    
    print(f"Using {len(SAMPLES)} female posts in prompt context")
    
    # Configure OpenAI client for v1.0+
    client = openai.OpenAI(api_key=api_key)
    
    # Create prompt
    prompt = f"""
Based on these examples of female-authored Arabic Reddit posts, generate {num_samples} new realistic posts that resembe the depressed category.

CONTEXT:
- Posts are either labeled "depression" or "control"
- Focus on female language patterns: use feminine pronouns (أنتي, هي), feminine verb endings, and topics relevant to women
- Generate ONLY depressed posts which show through sublte use of language, tone, affect, etc. without explicitly mentioning depression
- Make the posts natural, conversational, and authentic

Example female posts:
{"\n".join([f'- Post: {post.title}\n  Category: {post.label}...' for post in SAMPLES])}

Generate {num_samples} new posts that sound like they were written by females. Focus on:
- Shwong subtly depression symptomes
- Female language patterns and pronouns
- Topics and interests common among female users
- Natural Arabic dialect (Egyptian or MSA)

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
    parser.add_argument('--num_samples', type=int, default=10, help='Number of posts to generate')
    parser.add_argument('--model', type=str, default='gpt-3.5-turbo', help='OpenAI model to use')
    
    args = parser.parse_args()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set")
        return
    
    generate_female_samples(args.num_samples, args.model, api_key)

if __name__ == "__main__":
    main()
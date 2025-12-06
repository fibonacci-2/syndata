import openai
import pandas as pd
import argparse
import os
import time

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
    
    all_posts = []
    
    for i in range(num_samples):
        try:
            # Create prompt for single sample
            prompt = f"""
Based on these examples of female-authored Arabic Reddit histories, generate exactly 1 new realistic history that resembles the depressed category. Ensure the history spans multiple posts or comments.

CONTEXT:
- Posts are either labeled "depression" or "control". Control given for reference only.
- Focus on female language patterns: use feminine pronouns (أنتي, هي), feminine verb endings, and topics relevant to women
- Generate ONLY depressed posts which show through subtle use of language, tone, affect, etc. without explicitly mentioning depression
- Make the posts natural, conversational, and authentic

Example female posts:
{"\n".join([f'- Post: {post.get("text")}\n  Category: {post.get("label")}...' for post in SAMPLES])}

Generate exactly 1 new history that sounds like it was written by a female. Focus on:
- Show subtle depression symptoms
- Female language patterns and pronouns
- Topics and interests common among female users
- Natural Arabic dialect (Egyptian or MSA)
- A history contains multiple contributions of posts and or comments

Output only the generated history, without numbers or formatting. Separate between each contribution with '|' 
"""
            
            print(f"Generating sample {i+1}/{num_samples}...")
            
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an expert in Arabic language and social media content generation."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,
                max_completion_tokens=3000
            )
            
            generated_text = response.choices[0].message.content.strip()
            print(response)
            if generated_text:
                all_posts.append(generated_text)
                print(f"✓ Generated sample {i+1}/{num_samples}")
            else:
                print(f"⚠ Empty response for sample {i+1}, skipping...")
                
            # Small delay to avoid rate limiting
            time.sleep(1)
            
        except openai.APIError as e:
            print(f"❌ OpenAI API error for sample {i+1}: {e}")
            continue
        except openai.APIConnectionError as e:
            print(f"❌ OpenAI connection error for sample {i+1}: {e}")
            continue
        except openai.RateLimitError as e:
            print(f"❌ OpenAI rate limit exceeded for sample {i+1}: {e}")
            print("Waiting 10 seconds before retry...")
            time.sleep(10)
            continue
        except openai.AuthenticationError as e:
            print(f"❌ OpenAI authentication error: {e}")
            return
        except Exception as e:
            print(f"❌ Unexpected error generating sample {i+1}: {e}")
            continue
    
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
    parser = argparse.ArgumentParser(description='Generate female Reddit posts from annotated dataset')
    parser.add_argument('--num_samples', type=int, default=127, help='Number of posts to generate')
    parser.add_argument('--model', type=str, default='gpt-5.1', help='OpenAI model to use')
    
    args = parser.parse_args()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        return
    
    generate_female_samples(args.num_samples, args.model, api_key)

if __name__ == "__main__":
    main()
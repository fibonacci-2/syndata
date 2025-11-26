import openai
import pandas as pd
import json
import time
import random
from typing import List, Dict, Any
import argparse
from datetime import datetime
import re

# Configuration
CONFIG = {
    'openai_api_key': 'your-api-key-here',
    'model': 'gpt-4',  # or 'gpt-3.5-turbo' for cost efficiency
    'subreddits': ['r/CAIRO', 'r/SaudiArabia', 'r/Egypt', 'r/arabs', 'r/Dubai'],
    'samples_per_subreddit': 50,
    'max_retries': 3,
    'delay_between_requests': 1,
    'temperature': 0.8,
    'max_tokens': 512,
}

# Comprehensive Arabic Few-Shot Examples
FEW_SHOT_EXAMPLES = {
    'r/CAIRO': [
        {
            "text": "دا انت هتتفضح دا هيطلعوك في الاعلام والشاب اللي حارب بلده عشان يظهر ميوله وكدا ويقعدو يتكلمو عن الحريات متفكرش بالسهوله دي,",
            "title": "أماكن شغل في المعادي",
        },
        {
            "text": "اي احسن منطقه في مصر ياشباب للسكن  مثلا المعادي   التجمع  دمياط الجديده  المنصوره سمعت انها هادئه وجميله  عارف أن فيه زايد  ومدينتي والرحاب والتجمع بس ايجارهم هيبقي غالي  انا بتكلم علي ايجار مش ملك",
            "title": "مناطق",
        },
        {
            "text": "والله انا بكتب كده و انا مبقاش عندي حل و عمال اقصر في حق ربنا في كل حاجة و مش عارف اعمل ايه و غيري هيعملوا ايه هما كمان",
            "title": "الحلال صعب و اهلي هيصعبوه عليا,",
        }
    ],
    'r/SaudiArabia': [
        {
            "text": "اليوم في الرياض الجو حار جدا وتصل درجة الحرارة ل٤٥ مئوية. نصيحة للجماعة لا تخرجوا إلا للضرورة واشربوا ماي كتير. السلامة للجميع.",
            "title": "تنبيه من حرارة الرياض",
        },
        {
            "text": "حد يعرف أماكن ترفيهية مناسبة للعائلة في جدة؟ بدور على مكان جديد غير الأماكن المعتادة علشان نهاية الأسبوع الجاية.",
            "title": "اقتراحات لأماكن عائلية في جدة",
        },
        {
            "text": "شفت إعلان لوظيفة في شركة تقنية بالرياض والمرتب كويس. حد عنده خبرة مع مقابلات الشركات التقنية في السعودية؟ أبغى نصائح علشان أستعد.",
            "title": "استفسار عن مقابلات العمل في الرياض",
        }
    ],
    'r/Egypt': [
        {
            "text": "حد جرب يشتري لاب توب من سوق السيدة عائشة؟ عايز أعرف الأسعار معقولة ولا فيه نصب. بدور على ديل مناسب للبرمجة.",
            "title": "سوق السيدة عائشة للاب توب",
        },
        {
            "text": "اليوم في مباراة الأهلي والزمالك وكل الشارع معمي. أنا مشجع للأهلي من صغري وأتمنى الفوز. بس المهم نبقى أصدقاء بعد المباراة يا جماعة.",
            "title": "توقعات مباراة النادي الأهلي والزمالك",
        }
    ]
}

class ArabicSubredditGenerator:
    def __init__(self, config):
        self.config = config
        openai.api_key = config['openai_api_key']
        
    def create_dynamic_prompt(self, subreddit: str, num_examples: int = 3) -> str:
        """Create a comprehensive Arabic prompt for subreddit post generation"""
        
        examples = self.config.get('few_shot_examples', FEW_SHOT_EXAMPLES).get(subreddit, [])
        examples = examples[:num_examples]
        
        prompt = f"""أنت مساعد خبير في إنشاء محتوى عربي طبيعي ومناسب لموقع ريديت. مهمتك هي إنشاء منشورات عربية أصلية تشبه المنشورات الحقيقية في سب ريديت {subreddit}.

المتطلبات:
1. النص يجب أن يكون باللغة العربية العامية أو الفصحى المناسبة للموضوع
2. المحتوى يجب أن يكون واقعياً وطبيعياً ويمثل اهتمامات المجتمع العربي
3. كل منشور يجب أن يحتوي على نص و标题 وتعليقات وأصوات
4. تجنب المحتوى المسيء أو السياسي الحساس
5. ركز على مواضيع الحياة اليومية، الاستفسارات، النصائح، والأخبار المحلية

أمثلة من {subreddit}:
{json.dumps(examples, ensure_ascii=False, indent=2)}

الآن، قم بإنشاء {self.config['samples_per_subreddit']} منشور جديد ومتنوع لـ {subreddit}. يجب أن تكون المنشورات:
- واقعية وطبيعية
- باللغة العربية السليمة
- متنوعة في المواضيع (استفسارات، نصائح، أخبار محلية، تجارب شخصية)
- مناسبة للثقافة العربية

قم بإخراج النتائج بصيغة JSON فقط بدون أي نص إضافي:
{{
    "generated_posts": [
        {{
            "selftext": "نص المنشور بالعربية هنا...",
            "title": "عنوان المنشور",
            "score": عدد,
            "subreddit": "{subreddit}",
        }}
    ]
}}
"""
        return prompt

    def generate_posts(self, subreddit: str) -> List[Dict[str, Any]]:
        """Generate posts for a specific subreddit"""
        
        prompt = self.create_dynamic_prompt(subreddit)
        
        for attempt in range(self.config['max_retries']):
            try:
                response = openai.ChatCompletion.create(
                    model=self.config['model'],
                    messages=[
                        {"role": "system", "content": "أنت مساعد متخصص في إنشاء محتوى عربي واقعي لريديت. قم دائمًا بإرجاع JSON صالح فقط."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.config['temperature'],
                    max_tokens=self.config['max_tokens'],
                    request_timeout=60
                )
                
                content = response.choices[0].message.content.strip()
                
                # Clean the response - sometimes GPT adds markdown or extra text
                content = self.clean_json_response(content)
                
                result = json.loads(content)
                return result.get('generated_posts', [])
                
            except json.JSONDecodeError as e:
                print(f"JSON decode error (attempt {attempt + 1}): {e}")
                if attempt < self.config['max_retries'] - 1:
                    time.sleep(2)
                    continue
                else:
                    print(f"Failed to parse JSON for {subreddit} after {self.config['max_retries']} attempts")
                    return []
                    
            except Exception as e:
                print(f"Error generating posts for {subreddit} (attempt {attempt + 1}): {e}")
                if attempt < self.config['max_retries'] - 1:
                    time.sleep(2)
                    continue
                else:
                    return []
            
            time.sleep(self.config['delay_between_requests'])
    
    def clean_json_response(self, text: str) -> str:
        """Clean the response to extract valid JSON"""
        # Remove markdown code blocks
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        
        # Find JSON object
        start = text.find('{')
        end = text.rfind('}') + 1
        
        if start != -1 and end != 0:
            return text[start:end]
        
        return text.strip()
    
    def validate_post(self, post: Dict[str, Any]) -> bool:
        """Validate generated post meets requirements"""
        required_fields = ['text', 'title', 'upvotes', 'comments', 'subreddit']
        
        for field in required_fields:
            if field not in post:
                return False
        
        # Check if text is in Arabic
        if not self.contains_arabic(post['text']):
            return False
            
        # Basic sanity checks
        if len(post['text']) < 10 or len(post['title']) < 5:
            return False
            
        return True
    
    def contains_arabic(self, text: str) -> bool:
        """Check if text contains Arabic characters"""
        arabic_pattern = re.compile('[\u0600-\u06FF]')
        return bool(arabic_pattern.search(text))
    
    def generate_all_posts(self) -> pd.DataFrame:
        """Generate posts for all subreddits"""
        all_posts = []
        
        for subreddit in self.config['subreddits']:
            print(f"Generating posts for {subreddit}...")
            
            posts = self.generate_posts(subreddit)
            
            # Validate and add metadata
            valid_posts = []
            for post in posts:
                if self.validate_post(post):
                    post['id'] = f"{subreddit}_{len(valid_posts) + 1}"
                    post['created_utc'] = self.generate_random_timestamp()
                    valid_posts.append(post)
            
            print(f"Generated {len(valid_posts)} valid posts for {subreddit}")
            all_posts.extend(valid_posts)
            
            # Be nice to the API
            time.sleep(self.config['delay_between_requests'])
        
        return pd.DataFrame(all_posts)
    
    def generate_random_timestamp(self) -> int:
        """Generate a random timestamp from the past year"""
        now = datetime.now()
        random_days = random.randint(1, 365)
        random_date = now.replace(day=now.day - random_days)
        return int(random_date.timestamp())
    
    def save_results(self, df: pd.DataFrame, filename: str = None):
        """Save results to CSV and JSON"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"arabic_subreddit_data_{timestamp}"
        
        # Save to CSV
        csv_filename = f"{filename}.csv"
        df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
        print(f"Saved {len(df)} posts to {csv_filename}")
        
        # Save to JSON
        json_filename = f"{filename}.json"
        df.to_json(json_filename, orient='records', force_ascii=False, indent=2)
        print(f"Saved {len(df)} posts to {json_filename}")
        
        return csv_filename, json_filename

def main():
    parser = argparse.ArgumentParser(description='Generate Arabic subreddit posts using OpenAI')
    parser.add_argument('--api-key', type=str, required=True, help='OpenAI API key')
    parser.add_argument('--subreddits', type=str, nargs='+', help='Subreddits to generate posts for')
    parser.add_argument('--samples', type=int, help='Number of samples per subreddit')
    parser.add_argument('--model', type=str, choices=['gpt-4', 'gpt-3.5-turbo'], help='OpenAI model to use')
    
    args = parser.parse_args()
    
    # Update config with command line arguments
    config = CONFIG.copy()
    config['openai_api_key'] = args.api_key
    
    if args.subreddits:
        config['subreddits'] = args.subreddits
    if args.samples:
        config['samples_per_subreddit'] = args.samples
    if args.model:
        config['model'] = args.model
    
    # Initialize generator
    generator = ArabicSubredditGenerator(config)
    
    try:
        # Generate all posts
        df = generator.generate_all_posts()
        
        if len(df) > 0:
            # Save results
            csv_file, json_file = generator.save_results(df)
            
            # Print summary
            print(f"\n=== Generation Summary ===")
            print(f"Total posts generated: {len(df)}")
            for subreddit in config['subreddits']:
                count = len(df[df['subreddit'] == subreddit])
                print(f"{subreddit}: {count} posts")
            print(f"Files saved: {csv_file}, {json_file}")
        else:
            print("No posts were generated. Please check your API key and configuration.")
            
    except Exception as e:
        print(f"Error during generation: {e}")

if __name__ == "__main__":
    # Example usage without command line arguments
    if True:  # Set to False to use command line
        config = CONFIG.copy()
        config['openai_api_key'] = 'your-actual-api-key-here'  # Replace with your key
        config['samples_per_subreddit'] = 10  # Start small for testing
        
        generator = ArabicSubredditGenerator(config)
        df = generator.generate_all_posts()
        
        if len(df) > 0:
            generator.save_results(df)
            print("Sample generated posts:")
            print(df[['subreddit', 'title', 'text']].head())
        else:
            print("No posts generated. Please check your configuration.")
    else:
        main()
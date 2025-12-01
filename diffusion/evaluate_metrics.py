import sys
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu
import nltk

# Download required NLTK data
nltk.download('punkt', quiet=True)

def evaluate_files(hyp_file, ref_file):
    with open(hyp_file, 'r', encoding='utf-8') as f:
        hypotheses = [line.strip() for line in f]
    with open(ref_file, 'r', encoding='utf-8') as f:
        references = [[line.strip()] for line in f]
    
    # ROUGE scores
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'])
    rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    
    for hyp, ref in zip(hypotheses, references):
        scores = scorer.score(ref[0], hyp)
        for key in rouge_scores:
            rouge_scores[key].append(scores[key].fmeasure)
    
    # BLEU score
    bleu_scores = []
    for hyp, ref in zip(hypotheses, references):
        hyp_tokens = nltk.word_tokenize(hyp)
        ref_tokens = [nltk.word_tokenize(ref[0])]
        bleu = sentence_bleu(ref_tokens, hyp_tokens)
        bleu_scores.append(bleu)
    
    # Print averages
    print("Evaluation Results:")
    print(f"ROUGE-1: {sum(rouge_scores['rouge1'])/len(rouge_scores['rouge1']):.4f}")
    print(f"ROUGE-2: {sum(rouge_scores['rouge2'])/len(rouge_scores['rouge2']):.4f}")
    print(f"ROUGE-L: {sum(rouge_scores['rougeL'])/len(rouge_scores['rougeL']):.4f}")
    print(f"BLEU: {sum(bleu_scores)/len(bleu_scores):.4f}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python evaluate_metrics.py <hypothesis_file> <reference_file>")
        sys.exit(1)
    evaluate_files(sys.argv[1], sys.argv[2])

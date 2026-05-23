import torch
from tqdm import tqdm

def get_embeddings(text_list, batch_size=16):
    """Convert text to numbers using BERT"""
    embeddings = []

    for i in tqdm(range(0, len(text_list), batch_size), desc="Processing texts"):
        batch_texts = text_list[i:i+batch_size]

        # Tokenize the text (convert words to numbers)
        inputs = tokenizer(batch_texts, return_tensors='pt', padding=True, truncation=True, max_length=128)

        # Get BERT embeddings
        with torch.no_grad():
            outputs = bert_model(**inputs)
            # Use the first token ([CLS]) as the sentence representation
            batch_embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings.append(batch_embeddings)

    return torch.cat(embeddings, dim=0)


import torch
from model import SentimentEncoder
from transformers import AutoTokenizer

tokenizer=AutoTokenizer.from_pretrained("bert-base-uncased")

EMBED_DIM=256
NUM_LAYER=4
NUM_CLASSES=2
NHEAD=2
VOCAB_SIZE = tokenizer.vocab_size
LEARNING_RATE=1e-4
NUM_EPOCH=5

MODEL_PATH = "sentiment_model.pth"
device='cuda' if torch.cuda.is_available() else 'cpu'

def predict_sentiment(text_input,model,tokenizer,device,max_len=128):
    
    encoded = tokenizer(text_input,padding='max_length',
                        truncation=True,max_length=128,
                        return_tensors='pt')
    
    input_ids=encoded['input_ids'].to(device)
    
    model.to(device)
    model.eval()
    with torch.inference_mode():
        output=model(input_ids)

        probs=torch.softmax(output,dim=1)

        prediction=torch.argmax(probs,dim=1).item()
        confidence=probs[0][prediction].item()

    
    label_map = {0: "NEGATIVE 😞", 1: "POSITIVE 😊"}
        
    print(f"Text: '{text_input}'")
    print(f"Sentiment: {label_map[prediction]} (Confidence: {confidence*100:.2f}%)")
    print("-" * 30)

    # --- TEST IT OUT ---
    # Load the model weights we just saved (simulating a fresh start)
    
model=SentimentEncoder(vocab_size=VOCAB_SIZE,embedding_dim=EMBED_DIM,
                        num_layers=NUM_LAYER,
                        nhead=NHEAD,
                        num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH))

predict_sentiment("This movie was a complete waste of time.", model, tokenizer, device)
predict_sentiment("I absolutely loved the acting and the plot!", model, tokenizer, device)
predict_sentiment("It was okay, not great but not terrible.", model, tokenizer, device)


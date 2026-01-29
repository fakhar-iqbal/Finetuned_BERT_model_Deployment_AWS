import json
import os
import torch
from transformers import BertTokenizer, BertForSequenceClassification

class BERTClassifier:
    def __init__(self, model_path):
        """Initialize model and tokenizer"""
        self.device = torch.device('cpu')  # Lambda doesn't have GPU
        
        print(f"Loading model from {model_path}...")
        
        # Load tokenizer and model - ADD local_files_only=True
        self.tokenizer = BertTokenizer.from_pretrained(
            model_path,
            local_files_only=True  # ← ADD THIS
        )
        self.model = BertForSequenceClassification.from_pretrained(
            model_path,
            local_files_only=True  # ← ADD THIS
        )
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        # Load label mapping
        with open(f'{model_path}/label_map.json', 'r') as f:
            self.label_map = json.load(f)
        
        print(f"Model loaded successfully! Categories: {list(self.label_map.values())}")
    
    def predict(self, text):
        """
        Predict category for input text
        
        Args:
            text (str): Input abstract/text
            
        Returns:
            dict: Prediction results with category and probabilities
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=256,
            return_tensors='pt'
        ).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Calculate probabilities
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][predicted_class].item()
        
        # Get all probabilities
        all_probs = {
            self.label_map[str(i)]: float(probs[0][i].item()) 
            for i in range(len(self.label_map))
        }
        
        return {
            'predicted_category': self.label_map[str(predicted_class)],
            'confidence': float(confidence),
            'all_probabilities': all_probs
        }

# Global variable to reuse model across invocations (important for performance!)
classifier = None

def lambda_handler(event, context):
    """
    AWS Lambda handler function
    
    Expected event format:
    {
        "body": "{\"text\": \"Your abstract here...\"}"
    }
    
    Or direct format:
    {
        "text": "Your abstract here..."
    }
    """
    global classifier
    
    try:
        # Initialize model on first invocation (cold start)
        if classifier is None:
            print("Cold start - initializing model...")
            MODEL_PATH = os.path.join(os.path.dirname(__file__), "arxiv_bert_model")
            classifier = BERTClassifier(MODEL_PATH)
            print("Model initialization complete!")
        
        # Parse input - handle both API Gateway and direct invocation formats
        if 'body' in event:
            if isinstance(event['body'], str):
                body = json.loads(event['body'])
            else:
                body = event['body']
        else:
            body = event
        
        text = body.get('text', '')
        
        if not text:
            return {
                'statusCode': 400,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*'
                },
                'body': json.dumps({
                    'error': 'No text provided',
                    'usage': 'Send JSON with "text" field containing the abstract'
                })
            }
        
        # Get prediction
        print(f"Processing text of length {len(text)}...")
        result = classifier.predict(text)
        print(f"Prediction: {result['predicted_category']} ({result['confidence']:.2%})")
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*',
                'Access-Control-Allow-Methods': 'POST, OPTIONS',
                'Access-Control-Allow-Headers': 'Content-Type'
            },
            'body': json.dumps(result)
        }
    
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'error': str(e),
                'error_type': type(e).__name__
            })
        }
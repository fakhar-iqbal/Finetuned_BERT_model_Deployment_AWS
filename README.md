# arXiv Research Paper Classifier

A fine-tuned BERT model that classifies research paper abstracts into 11 categories (CS and Math fields). Deployed on AWS Lambda with API Gateway.

![Result](images/webpage%20result.png)

---

## What It Does

Takes a research paper abstract → Returns the category (cs.AI, cs.CV, math.ST, etc.) with confidence score.

---

## Model Training

### 1. Dataset Preparation
- Used arXiv dataset from Huggingface
- 11 categories (cs.AI, cs.CV, cs.IT, cs.DS, cs.NE, cs.PL, cs.SY, cs.CE, math.ST, math.AC, math.GR)
- Tokenized with BERT tokenizer (max_length=256)

![Training](images/traininginColab.png)

### 2. Fine-tuning BERT
```python
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=11)
# Train on Google Colab with GPU
# ~2 hours training time
# Save model to arxiv_bert_model/
```

![Dataset](images/tokenizedataset.png)

### 3. Results
- Accuracy: ~90%
- Model saved with config, weights, tokenizer, and label_map.json

![Confusion Matrix](images/confusionmatrix.png)

---

## AWS Deployment

### 1. Create ECR Repository
```bash
aws ecr create-repository --repository-name bert-arxiv-classifier --region us-east-1
```

### 2. Build and Push Docker Image

**Dockerfile:**
```dockerfile
FROM public.ecr.aws/lambda/python:3.11

# Install dependencies
RUN pip install torch transformers --extra-index-url https://download.pytorch.org/whl/cpu

# Copy model and code
COPY arxiv_bert_model/arxiv_bert_model/ ${LAMBDA_TASK_ROOT}/arxiv_bert_model/
COPY inference.py ${LAMBDA_TASK_ROOT}/

CMD ["inference.lambda_handler"]
```

**inference.py key points:**
- Use `local_files_only=True` when loading model
- Set device to CPU (Lambda has no GPU)
- Handle both API Gateway and direct invocation formats

**Build and push:**
```bash
docker build -t bert-classifier .
docker tag bert-classifier:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/bert-arxiv-classifier:v1
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/bert-arxiv-classifier:v1
```

![Lambda](images/lambda%20function.png)

### 3. Create Lambda Function
- Container image from ECR
- Memory: 3GB (BERT needs RAM)
- Timeout: 300 seconds (5 minutes for cold starts)
- IAM role with basic Lambda execution permissions

![Logs](images/successfullogs.png)

### 4. Create API Gateway
- REST API type
- Create resource: `/predict`
- Create POST method → integrate with Lambda
- Enable CORS
- Deploy to `prod` stage

![API Gateway](images/awsrestapiforlambdafunction.png)

Get invoke URL: `https://<api-id>.execute-api.us-east-1.amazonaws.com/prod/predict`

---

## Testing

```python
import requests

url = "https://<api-id>.execute-api.us-east-1.amazonaws.com/prod/predict"
response = requests.post(url, json={"text": "your abstract here"})
print(response.json())
```

![Terminal](images/terminallogs.png)

---

## Web Interface

Simple HTML/CSS/JS interface that calls the API.

![UI](images/classification%20webpage%20result.png)

Open `arxiv_classifier_ui.html` in browser → paste abstract → get prediction.

---

## Project Structure

```
├── arxiv_bert_model/          # Fine-tuned model files
├── images/                    # Screenshots
├── Dockerfile                 # Container config
├── inference.py              # Lambda handler
├── requirements.txt          # Dependencies
├── arxiv_classifier_ui.html  # Web UI
└── testing.py               # API test script
```

---

## Common Issues

**Error: "Repo id must be in the form..."**
- Fix: Add `local_files_only=True` to `from_pretrained()`

**Timeout on first request**
- Fix: Increase Lambda timeout to 300 seconds
- Note: Cold start takes 20-30 seconds

**Model path not found**
- Fix: Check Dockerfile COPY paths match your folder structure

**CORS errors in browser**
- Fix: Enable CORS in API Gateway and add headers in Lambda response

---


## Categories

- cs.AI - Artificial Intelligence
- cs.CV - Computer Vision  
- cs.IT - Information Theory
- cs.DS - Data Structures
- cs.NE - Neural Networks
- cs.PL - Programming Languages
- cs.SY - Systems & Control
- cs.CE - Computational Engineering
- math.ST - Statistics
- math.AC - Commutative Algebra
- math.GR - Group Theory
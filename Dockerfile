FROM public.ecr.aws/lambda/python:3.11

# System deps
RUN yum install -y gcc gcc-c++ && yum clean all

# Upgrade pip
RUN pip install --upgrade pip

# ✅ Install compatible NumPy FIRST (prebuilt wheel)
RUN pip install --no-cache-dir numpy==1.24.3

# ✅ Then install torch
RUN pip install --no-cache-dir \
    torch==2.1.0 \
    torchvision==0.16.0 \
    --extra-index-url https://download.pytorch.org/whl/cpu

# Remaining deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy model + code
COPY arxiv_bert_model/arxiv_bert_model/ ${LAMBDA_TASK_ROOT}/arxiv_bert_model/

COPY inference.py ${LAMBDA_TASK_ROOT}

CMD ["inference.lambda_handler"]

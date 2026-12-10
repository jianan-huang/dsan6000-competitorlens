"""Small compatibility diagnostic, separate from real-review evaluation."""
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
torch.set_num_threads(2)
name='yangheng/deberta-v3-base-absa-v1.1'
print('Loading diagnostic model; no paid API',flush=True)
t=AutoTokenizer.from_pretrained(name)
m=AutoModelForSequenceClassification.from_pretrained(name).eval()
examples=[('The sound quality is excellent.','sound quality'),('The sound quality is terrible.','sound quality'),('The sound is great but the battery is terrible.','sound'),('The sound is great but the battery is terrible.','battery')]
x=t([x[0] for x in examples],text_pair=[x[1] for x in examples],padding=True,return_tensors='pt')
with torch.inference_mode():
 p=torch.softmax(m(**x).logits,-1)
for e,prob in zip(examples,p):
 i=int(prob.argmax());print(e,m.config.id2label[i],round(float(prob[i]),3),flush=True)

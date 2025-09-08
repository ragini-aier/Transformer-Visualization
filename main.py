import subprocess
import sys

# Install required packages
subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers", "torch", "bertviz"])

from transformers import BertTokenizer, BertModel, BertConfig
import torch
import matplotlib.pyplot as plt
from bertviz import head_view

# Tokenize sentence
sentence = "Transformers are amazing!"
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
inputs = tokenizer(sentence, return_tensors="pt", add_special_tokens=True)
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

# Load model with outputting hidden states and attentions
config = BertConfig.from_pretrained("bert-base-uncased", output_hidden_states=True, output_attentions=True)
model = BertModel.from_pretrained("bert-base-uncased", config=config)
outputs = model(**inputs)

last_hidden_state = outputs.last_hidden_state
pooler_output = outputs.pooler_output
hidden_states = outputs.hidden_states
attentions = outputs.attentions

# Print shapes
print("last_hidden_state:", tuple(last_hidden_state.shape))
print("pooler_output:", tuple(pooler_output.shape))
print("hidden_states: tuple(len={}) each {}".format(len(hidden_states), tuple(hidden_states[0].shape)))
print("attentions: tuple(len={}) each {}".format(len(attentions), tuple(attentions[0].shape)))
print("input_ids:", tuple(input_ids.shape))
print("attention_mask:", tuple(attention_mask.shape))
print("tokens:", tokens)

# Visualize attention heads using bertviz
head_view(attentions, tokens)
plt.show()  # If bertviz doesn't pop up, fallback to matplotlib

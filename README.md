# Assignment2: BERT Model Flow Documentation

## Overview
This project demonstrates how to use HuggingFace Transformers (BERT-base-uncased) to tokenize a sentence, pass it through the model, extract key outputs, and visualize attention heads.

## Steps
1. **Install Dependencies**: Installs `transformers`, `torch`, and `bertviz`.
2. **Tokenization**: Uses BERT tokenizer to convert the sentence "Transformers are amazing!" into tokens and input tensors.
3. **Model Forward Pass**: Loads BERT with config to output hidden states and attentions, then passes the tokenized input through the model.
4. **Extract Outputs**:
   - `last_hidden_state`: (1, 6, 768)
   - `pooler_output`: (1, 768)
   - `hidden_states`: tuple(len=13) each (1, 6, 768)
   - `attentions`: tuple(len=12) each (1, 12, 6, 6)
   - `input_ids`: (1, 6)
   - `attention_mask`: (1, 6)
   - `tokens`: ['[CLS]', 'transformers', 'are', 'amazing', '!', '[SEP]']
5. **Print Shapes**: Clearly prints the shapes of all tensors for inspection.
6. **Visualize Attention**: Uses `bertviz` to visualize attention heads for the input sentence.

## Data Flow
- **Input**: Raw sentence → Tokenizer → `input_ids`, `attention_mask`, `tokens`
- **Model**: Inputs → BERT → `last_hidden_state`, `pooler_output`, `hidden_states`, `attentions`
- **Output**: Shapes printed, attention heads visualized

## Visualization
- Attention heads are visualized using `bertviz` for deeper understanding of BERT's focus on each token.

## Requirements
- Python 3.7+
- Packages: transformers, torch, bertviz, matplotlib

## Run
```bash
python main.py
```

## Output Example
```
last_hidden_state: (1, 6, 768)
pooler_output: (1, 768)
hidden_states: tuple(len=13) each (1, 6, 768)
attentions: tuple(len=12) each (1, 12, 6, 6)
input_ids: (1, 6)
attention_mask: (1, 6)
tokens: ['[CLS]', 'transformers', 'are', 'amazing', '!', '[SEP]']
```

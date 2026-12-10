# AI/ML Internship, Part 2: Transformers, RAG and ML Pipelines

Five projects from my AI/ML Engineering internship at **DevelopersHub Corporation**, covering transformer fine-tuning, reusable ML pipelines, multimodal learning, RAG and LLM classification. Continues from [Part 1](https://github.com/Maher-Shamoon/DevelopersHub-AI-ML-Internship_one).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)

## Projects

| # | Project | Approach | Result |
|---|---|---|---|
| 1 | [News Topic Classifier](Task1_BERT_News_Classifier) | BERT fine-tuned on 10,000 AG News samples, Gradio demo | 92.2% accuracy, 0.923 macro F1 |
| 2 | [Customer Churn Pipeline](Task2_ML_Pipeline_Churn) | scikit-learn `Pipeline`, `GridSearchCV`, joblib export | 0.841 ROC-AUC, 79.7% accuracy |
| 3 | [Multimodal Housing Prices](Task3_Multimodal_Housing) | CNN on images fused with an MLP on tabular data | MAE $39k, see [note](#note-on-project-3) |
| 4 | [RAG Chatbot](Task4_Chatbot_RAG) | LangChain, FAISS, MiniLM embeddings, LLaMA 3.3 70B, conversation memory | Cites its sources |
| 5 | [Support Ticket Tagging](Task5_AutoTag_Tickets) | Zero-shot vs few-shot prompting, LLaMA 3.3 70B | 0.88 vs 0.84 mean tag overlap on 25 tickets |

### Note on project 3

The house images are synthetic and generated from the dataset's own columns, including price, so this project demonstrates a fusion architecture and not real-world image signal. The tabular-only baseline had a lower error than the fused model.

## Running the notebooks

Open any notebook in [Google Colab](https://colab.research.google.com). A GPU runtime is recommended for projects 1 and 3. Projects 4 and 5 read a [Groq API key](https://console.groq.com/keys) from Colab Secrets, so no keys are stored in the code:

```python
from google.colab import userdata
GROQ_API_KEY = userdata.get("GROQ_API_KEY")
```

The Groq model used in the notebooks has since been retired for most accounts. To rerun projects 4 and 5, switch the model name to a current one, such as `openai/gpt-oss-120b`.

## Author

**Shamoon Abbas**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/shamoon-abbas) · [GitHub](https://github.com/Maher-Shamoon)

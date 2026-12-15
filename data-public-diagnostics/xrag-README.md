---
license: cc-by-nc-4.0
task_categories:
- question-answering
language:
- ar
- zh
- en
- de
- es
tags:
- cross-lingual
- RAG
size_categories:
- 1K<n<10K
---


# XRAG


[![XRAG](https://img.shields.io/badge/XRAG-yellow?logo=huggingface&style=flat-square)](https://huggingface.co/datasets/AmazonScience/XRAG) 
[![github](https://img.shields.io/badge/XRAG-lightgrey?logo=github)](https://github.com/amazon-science/XRAG)
[![arXiv](https://img.shields.io/badge/arXiv-2505.10089-red)](https://arxiv.org/abs/2505.10089)

---
## 1. 📖 Overview

XRAG is a benchmark dataset for evaluating LLMs' generation capabilities in a cross-lingual RAG setting, where questions and retrieved documents are in **different languages**. It covers two different cross-lingual RAG scenarios: 
- **Cross-lingual RAG with Monolingual Retrieval**, where questions are non-English while the retrieved documents are in English
- **Cross-lingual RAG with Multilingual Retrieval**, where questions are non-English while the retrieved documents contain documents in both English and the question language.

Current release covers four non-English languages: **Arabic (ar), Chinese (zh), German (de), and Spanish (es)**. We also provide the English version of these non-English questions.

## 2. 📦 Datasets
There are two datasets in XRAG: development set and test set. The development set contains 2985 samples, where 2336 in monolingual retrieval setting (584 for each of language) and 649 in multilingual retrieval setting (112/164/333/40 for ar/de/es/zh). The test set contains 5200 samples, where 4000 in monolingual retrieval setting (1000 for each of language) and 1200 in multilingual retrieval setting (300 for each of language).

The data is in JSON lines. Each line is a JSON dictionary with the following keys:
- id: the example ID
- question: question of the example
- answer: answer of the question
- en_question: the English version of the question
- en_answer: the English version of the answer
- q_type: the type of the question, it can be: multihop, aggregation, comparison, and set
- a_type: whether this answer is created by gpt-4o ("original"), or corrected by datamundi ("corrected")
- crossdoc_type: If the question has a single supporting article thats is sufficient (0), a sufficient article and additional supporting articles (1), or two articles each providing part of the answer (2)
- articles: two supporting articles + six distracting articles
- dates: the publication date of each article
- urls: the url of each article
- is_support: whether the article contains None (0), Some (1) or Sufficient information (2).
- article_order: A random permutation of articles. For reproducible evaluations, the articles should be presented to the model in the order given here.
- language: the language of the question and answer
- task: monolingual retrieval setting or multilingual retrieval setting


## 3. 📄 License

This dataset is released under the [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).  
You are free to use and share this data **for non-commercial research purposes** with proper attribution.

---

## 4. 📚 Citation

If you use this dataset in your work, please cite the following paper:

```bibtex
@misc{liu2025xragcrosslingualretrievalaugmentedgeneration,
      title={XRAG: Cross-lingual Retrieval-Augmented Generation}, 
      author={Wei Liu and Sony Trenous and Leonardo F. R. Ribeiro and Bill Byrne and Felix Hieber},
      year={2025},
      eprint={2505.10089},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2505.10089}, 
}
```

## 5. Contact
If you have any questions or feedback, please contact [Wei Liu](https://www.linkedin.com/in/wei-liu-47a437185) (email: willie1206@163.com).


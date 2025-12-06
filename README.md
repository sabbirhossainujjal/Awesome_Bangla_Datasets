# Awesome Bangla Datasets

In the evolving landscape of Artificial Intelligent and Deep learning, application using Bangla languages doesn't advanced that much. One of the main reason of that of limited dataset availability and most of the datasets are scarce and outdated. This repository aims to address this gap by providing an updated collection of Bangla datasets for different area of Deep learning in Bangla Language.

# Table of Contents

- [Awesome Bangla Datasets](#awesome-bangla-datasets)
  - [Table of Contents](#table-of-contents)
  - [Bangla-NLP-Datasets](<(#bangla-nlp-datasets)>)
    - [Task Agnostic NLP Datasets](#task-agnostic-nlp-datasets)
    - [Bangla Text Classification Task Datasets](#bangla-text-classification-task-datasets)
    - [Bangla NER Task Datasets](#bangla-ner-task-datasets)
    - [Bangla Translation Task Datasets](#bangla-translation-task-datasets)
    - [Bangla Dialogue Dataset](#bangla-dialogue-dataset)
    - [Bangla Text Summarization Datasets](#bangla-text-summarization-datasets)
    - [Bangla Question Answering Dataset](#bangla-question-answering-dataset)
    - [Bangla Lemmatization Dataset](#bangla-lemmatization-dataset)
    - [Bangla Identity Bias Evaluation Dataset](#bangla-identity-bias-evaluation-dataset)
  - [Bangla ASR Datasets](#bangla-asr-datasets)
  - [Bangla TTS Datasets](#bangla-tts-datasets)
  - [Bangla OCR Datasets](#bangla-ocr-datasets)
  - [Acknowledgements](#acknowledgements)
  - [Contribution](#contribution-and-citation)

# Bangla-NLP-Datasets

## Task Agnostic NLP Datasets

- [Bangla Word List](https://www.kaggle.com/datasets/makatronium/banglawordlist2023)
- [Bangla Stop Words](https://www.kaggle.com/datasets/sabbirhossainujjal/bengali-stop-words)
- [CC-100](https://data.statmt.org/cc-100/)
- [Google's C4 dataset](https://huggingface.co/datasets/allenai/c4/viewer/bn)

- **Wikipidia Dump Dataset**
  - [Official Website](https://dumps.wikimedia.org/bnwiki/latest/)
  - [Kaggle Dataset](https://www.kaggle.com/abyaadrafid/bnwiki)
- OSCAR
  - [Official Website](https://oscar-project.org/)
  - [Huggingface Dataset](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301)
- **News Paper Scraped Datasets**

  - [BNAD: Bangla News Article Dataset](https://zenodo.org/records/11111869)
  - [Potrika: Large Bangla Newspaper Datasets with Eight Topics and Five Attributes](https://www.kaggle.com/datasets/sabbirhossainujjal/potrika-bangla-newspaper-datasets)
  - [Bangladesh Protidin News Dataset](https://www.kaggle.com/shakirulhasan/bangla-news-datasets-from-bdpratidin)
  - [Bangla Newspaper dataset for topic modeling](https://www.kaggle.com/zshujon/40k-bangla-newspaper-article)
  - [Prothom-alo, Jugantor, Ittefaq News Dataset](https://www.kaggle.com/ebiswas/bangla-largest-newspaper-dataset)
  - [bdNews24 Dataset](https://www.kaggle.com/peyash/bdnews24-corpus)
  - [Indian News Dataset](https://www.kaggle.com/datasets/csoham/classification-bangla-news-articles-indicnlp)
  - [Old Newspapers](https://www.kaggle.com/datasets/alvations/old-newspapers)

- [Samanantar](https://huggingface.co/datasets/ai4bharat/samanantar)
- Indic Corp
  - [Official website](https://ai4bharat.iitm.ac.in/)
  - [Hugginface](https://huggingface.co/datasets/ai4bharat/IndicCorpV2)
- [Bangla Poetry Dataset](https://www.kaggle.com/datasets/truthr/free-bengali-poetry)
- [Bangla Medical Dataset](https://www.kaggle.com/datasets/shashwatwork/bengali-medical-dataset)
- [BanglaLM](https://www.kaggle.com/datasets/gakowsher/bengali-language-model-dataset)
  - [Paper](https://ieeexplore.ieee.org/document/9544818)
- [Pralekha](https://huggingface.co/datasets/ai4bharat/Pralekha)

## Bangla LLM Datasets

### Pretraining Task

- All of the datasets in [Task Agnostic NLP Datasets](#task-agnostic-nlp-datasets)
- [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha)

### Fine-Tuning Task

- [Indic Instruct](https://huggingface.co/datasets/ai4bharat/indic-instruct-data-v0.1)
  - [paper](https://ai4bharat.github.io/airavata/)
- [Indic Align](https://huggingface.co/datasets/ai4bharat/indic-align)

## Bangla Text Classification Task Datasets

- [Multilebel Text Classification](https://www.kaggle.com/datasets/kazitoufiqueelahi/nc-sentnob)
- [News Headline Classification](https://github.com/eftekhar-hossain/Bangla-News-Headlines-Categorization)

- **Sentiment/Emotion Analysis**

  - [BanglaBook: A Large-scale Bangla Dataset for Sentiment Analysis from Book Reviews](https://github.com/mohsinulkabir14/BanglaBook)
  - [SentiGOLD:Bangla Gold Standard Multi-Domain Sentiment Analysis Dataset](https://bangla.gov.bd/product/sentigold-dataset-v1/)
  - [SentNoB:Dataset for Analysing Sentiment on Noisy Bangla Texts](https://github.com/KhondokerIslam/SentNoB)
    - [Paper](https://aclanthology.org/2021.findings-emnlp.278.pdf)
  - [EmoNoBa:Dataset for Analyzing Fine-Grained Emotions on Noisy Bangla Texts](https://www.kaggle.com/datasets/saifsust/emonoba)
    - [Paper](https://aclanthology.org/2022.aacl-short.17.pdf)
  - [Emotion Corpus](https://www.kaggle.com/datasets/moshiurrahmanfaisal/bangla-ekman-six-emotion-dataset)
  - [Social Media Comments](https://github.com/cypher-07/Bangla-Text-Dataset)
  - [Toxic Comments](https://www.kaggle.com/datasets/tanveerbelaliut/multi-labeled-bengali-toxic-comments)
  - [YouTube Comments](https://www.kaggle.com/datasets/nit003/bangla-youtube-sentiment-and-emotion-datasets)
  - [Facebook Comments](https://www.kaggle.com/datasets/smnuruzzaman/facebook-sentiment-analysis-bangla-language)
  - [Restaurant Reviews](https://www.kaggle.com/datasets/tuxboy/restaurant-reviews-in-dhaka-bangladesh)
  - [E-Commerce Sentiment](https://www.kaggle.com/datasets/kowshirbitto/bangla-ecommerce-sentiment)
  - [EBLICT](https://www.kaggle.com/datasets/sushmit0109/eblict-bangla-sentiment-analysis-dataset)

- [Complain Classification](https://www.kaggle.com/datasets/tanvirrahmanaz/bangla-comment)
- [Sarcasm Detection(BanglaSarc)](https://www.kaggle.com/datasets/sakibapon/banglasarc)
- [Book Genre Classification](https://www.kaggle.com/competitions/nlp-competition-cuet-ete-day-2023/data)
- [Movie Genre Classification](https://www.kaggle.com/datasets/sajjadhossaint/movie-plot-messages-in-bengali-dataset)
- [Scientific Topic Classification](https://www.kaggle.com/datasets/fahmidanahiyan/scientific-bengali-text-classification-dataset)
- [Song Lyrics Classification](https://www.kaggle.com/datasets/shakirulhasan/bangla-song-lyrics)
- [Fake News Detection](https://www.kaggle.com/datasets/cryptexcode/banfakenews)
- [Spam SMS Detection](https://www.kaggle.com/datasets/faribatasniakhan/bangla-spam-sms)

## Bangla NER Task Datasets

- [Bangla Pos Tagging](https://github.com/banglanlp/bnlp-resources/tree/main/pos)
- [B-NER: Largest Bangla Bangla Named Entity Recognition Dataset](https://www.kaggle.com/datasets/mdzahidulhaquealvi/b-ner)
  - [Paper](https://ieeexplore.ieee.org/document/10103464)
- [Bangla Complex Named Entity Recognition Dataset](https://github.com/ramisa2108/Bangla-Complex-Named-Entity-Recognition-Challenge)

  - [Code](https://github.com/ramisa2108/Bangla-Complex-Named-Entity-Recognition-Challenge)

- [Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam)

- [Math Entity Recognition Dataset](https://www.kaggle.com/datasets/tanjimtaharataurpa/bangla-math-entity-recognition)
- [Bangla Person Name Extraction Dataset](https://huggingface.co/datasets/celloscopeai/bangla_ner_dataset)
  - [Code](https://github.com/VirusProton/Bangla-Person-Name-Extractor)
- [Amazon Massive Dataset](https://github.com/alexa/massive)
  - [Blog](https://www.amazon.science/blog/amazon-releases-51-language-dataset-for-language-understanding)

## Bangla Translation Task Datasets

- [Bangla Open Subtitle Parallel Corpus](https://opus.nlpl.eu/)
- EN - BN
  - Samanantar
    - [kaggle](https://www.kaggle.com/datasets/mathurinache/samanantar)
    - [Huggingface](https://huggingface.co/datasets/ai4bharat/samanantar)
  - [Bilingual Sentence Pairs](http://www.manythings.org/anki/)
  - [Bharat Parallel Corpus Collection (BPCC)](https://huggingface.co/datasets/ai4bharat/BPCC)

## Bangla Dialogue Dataset

- [Daily Dialogue](https://huggingface.co/datasets/csebuetnlp/dailydialogue_bn)

## Bangla Text Summarization Datasets

- [BenSum](https://github.com/tafseer-nayeem/BengaliSummarization)
- [BUSUM-BNLP Dataset (Multi-Document Bangla Summary)](https://www.kaggle.com/datasets/marwanurtaj/busum-bnlp-dataset-multi-document-bangla-summary)
- [Bangla News Summarization](https://www.kaggle.com/datasets/prithwirajsust/bengali-news-summarization-dataset)

- [Indic Sentence Summarization](https://huggingface.co/datasets/ai4bharat/IndicSentenceSummarization)

## Bangla Question Answering Dataset

- [Bangla Q/A (SQuAD 2.0 Translation)](https://www.kaggle.com/datasets/mayeesha/bengali-question-answering-dataset)
- [Bangla Short Question Answer Dataset](https://www.kaggle.com/datasets/lofiuiu/80k-bangla-qa-dataset)
- [Long Question Answer Dataset](https://www.kaggle.com/datasets/hasanccr92/banglatext)
- [BanglaRQA: Bangla Reading Comprehension-based Question Answering Dataset](https://github.com/sartajekram419/BanglaRQA?tab=readme-ov-file#dataset)
  - [Paper](https://aclanthology.org/2022.findings-emnlp.186/)
- [Indic Q/A](https://huggingface.co/datasets/ai4bharat/IndicQuestionGeneration)

## Bangla Lemmatization Dataset

- [Bangla Lemmatization](https://www.kaggle.com/datasets/abdullaharean/bangla-lemmatization-dataset)

## Bangla Identity Bias Evaluation Dataset

- [BIBED](https://www.kaggle.com/datasets/mayeesha/bengali-identity-bias-evaluation-dataset-bibed)

# Bangla ASR Datasets

- [Open SLR](http://www.openslr.org/53)
- [Bangla Speech Recognition OOD Dataset](https://www.kaggle.com/competitions/bengaliai-speech)
  - [Paper](https://arxiv.org/abs/2305.09688)
- [Benglai Regional Dialect Dataset](https://www.kaggle.com/competitions/ben10/data)
- [Shrutilipi](https://ai4bharat.iitm.ac.in/shrutilipi)
- [Kathbath](https://huggingface.co/datasets/ai4bharat/kathbath)
- [Kathbath Hard](https://github.com/AI4Bharat/vistaar?tab=readme-ov-file#download-training-datasets-and-benchmarks)
- [FLEURS](https://huggingface.co/datasets/google/fleurs/viewer/bn_in)
- [IndicTTS](https://github.com/AI4Bharat/vistaar?tab=readme-ov-file#download-training-datasets-and-benchmarks)
- [ULCA](https://github.com/Open-Speech-EkStep/ULCA-asr-dataset-corpus)
- [MADASR](https://sites.google.com/view/respinasrchallenge2023/dataset?authuser=0)
- [BhasaAnuvaad](https://huggingface.co/datasets/ai4bharat/Spoken-Tutorial)
- [Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja)
- [Vistaar](https://github.com/AI4Bharat/vistaar)

# Bangla TTS Datasets

- Open SLR Dataset
  - [Official website](http://www.openslr.org/37)
  - [Huggingface](https://huggingface.co/datasets/openslr/openslr)
- [Rasa](https://huggingface.co/datasets/openslr/openslr)
- [Indic Voices](https://huggingface.co/datasets/ai4bharat/indicvoices_r)
- [BhasaAnuvaad](https://huggingface.co/datasets/ai4bharat/Spoken-Tutorial)

# Bangla OCR Datasets

- [Ekush: Bangla Handwritten Characters](https://rabby.dev/ekush/#overview)
- [Bongabdo: Bangla Handwritten script Dataset](https://www.kaggle.com/datasets/ayanwap7/bongabdo1429)
  - [Paper](https://www.researchgate.net/publication/334488314_Ekush_A_Multipurpose_and_Multitype_Comprehensive_Database_for_Online_Off-Line_Bangla_Handwritten_Characters)
- [PDF Text Detection](https://www.kaggle.com/datasets/warcoder/bangla-text-detection-and-recognition)
- [Bangla Handwritten Grapheme Classification](https://www.kaggle.com/competitions/bengaliai-cv19/data)
  - [Paper](https://arxiv.org/abs/2010.00170)
- [BN-HTRd: Benchmark Dataset for Document Level Offline Bangla Handwritten Text Recognition](https://data.mendeley.com/datasets/743k6dm543/4)
  - [Paper](https://arxiv.org/abs/2206.08977)
- [Bangla synthetic license plates](https://github.com/zabir-nabil/bangla-synthetic-license-plates)

# Acknowledgements

I would like to express my gratitude to all the creators and contributors of the datasets that were included in this repository. The availability of these datasets enriches the research and development in Bangla Language.

I acknowledge the efforts of the individuals, organizations, and institutions who have collected, curated, and made these datasets available for public use.

# Contribution and Citation

> We need your contributions!

If you have any suggestions (missing dataset, papers or typos), please feel free to edit and pull a request. Though just letting me know the title of datasets or paper can also be a big contribution to advancement of Bangla Language.

If you find this work helpfull please support and kindly cite the repository in your work. Also cite the original owner of the dataset.

```
@misc{Awesome_Bangla_Datasets,
author = {Sabbir Hossain Ujjal},
title = {Awesome Bangla Datasets},
year = {2024},
publisher = {GitHub},
journal = {GitHub Repository},
url = {https://github.com/VirusProton/Awesome_Bengali_Datasets.git}
}
```

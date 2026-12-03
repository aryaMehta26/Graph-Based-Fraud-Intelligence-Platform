# References (IEEE style, as in our workbooks)

Style: IEEE numbered, the same as Workbook 1 and 2, which the rubric accepts ("APA or IEEE"). The Canvas page mentions
APA; if the team prefers APA, convert this list in one pass, and never mix the two styles. Number references in the
order they are first cited in the text. Cite every entry at least once, and delete any that end up uncited.
Suggested section for the first citation is in brackets (remove before submitting).

## Data, problem background
[1] E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel and K. Atasu, "Realistic synthetic financial transactions for anti-money laundering models," in Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track, 2023. [1.1, 3.2]
[2] United Nations Office on Drugs and Crime (UNODC), "Money laundering." [Online]. Available: https://www.unodc.org/unodc/en/money-laundering/overview.html [1.1]
[3] Financial Action Task Force (FATF), "International standards on combating money laundering and the financing of terrorism & proliferation: The FATF Recommendations," FATF, Paris, 2023. [1.1, 1.5]
[4] R. F. Pol, "Anti-money laundering: The world's least effective policy experiment? Together, we can fix it," Policy Design and Practice, vol. 3, no. 1, pp. 73-94, 2020. [1.1]
[5] C. Phua, V. Lee, K. Smith and R. Gayler, "A comprehensive survey of data mining-based fraud detection research," arXiv:1009.6119, 2010. [1.5]

## Detection models and metrics
[6] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining, 2016, pp. 785-794. [1.5, 4.1]
[7] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Advances in Neural Information Processing Systems 30, 2017. [4.1 SHAP]
[8] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," PLoS ONE, vol. 10, no. 3, art. e0118432, 2015. [4.4]
[9] N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," Journal of Artificial Intelligence Research, vol. 16, pp. 321-357, 2002. [1.5 imbalance]
[10] T.-Y. Lin, P. Goyal, R. Girshick, K. He and P. Dollár, "Focal loss for dense object detection," in Proc. IEEE Int. Conf. on Computer Vision (ICCV), 2017. [7.5 future work]
[11] B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in Proc. 8th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining, 2002, pp. 694-699. [5.3 calibration]
[12] G. W. Brier, "Verification of forecasts expressed in terms of probability," Monthly Weather Review, vol. 78, no. 1, pp. 1-3, 1950. [4.4]
[13] K. H. Brodersen, C. S. Ong, K. E. Stephan and J. M. Buhmann, "The balanced accuracy and its posterior distribution," in Proc. 20th Int. Conf. on Pattern Recognition (ICPR), 2010, pp. 3121-3124. [4.4, investigator metric]
[14] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993. [4.4 confidence intervals]
[15] F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation forest," in Proc. 8th IEEE Int. Conf. on Data Mining (ICDM), 2008, pp. 413-422. [7.5 unseen patterns]

## Graphs
[16] M. Weber et al., "Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial forensics," in KDD Workshop on Anomaly Detection in Finance, 2019. [1.5]
[17] W. L. Hamilton, R. Ying and J. Leskovec, "Inductive representation learning on large graphs," in Advances in Neural Information Processing Systems 30, 2017. [4.1 M3]
[18] G. Corso, L. Cavalleri, D. Beaini, P. Liò and P. Veličković, "Principal neighbourhood aggregation for graph nets," in Advances in Neural Information Processing Systems 33, 2020. [4.1 M3]
[19] B. Egressy, L. von Niederhäusern, J. Blanuša, E. Altman, R. Wattenhofer and K. Atasu, "Provably powerful graph neural networks for directed multigraphs," in Proc. AAAI Conf. on Artificial Intelligence, vol. 38, 2024. [1.5, the IBM AML GNN benchmark]
[20] V. D. Blondel, J.-L. Guillaume, R. Lambiotte and E. Lefebvre, "Fast unfolding of communities in large networks," Journal of Statistical Mechanics: Theory and Experiment, art. P10008, 2008. [1.5]
[21] V. A. Traag, L. Waltman and N. J. van Eck, "From Louvain to Leiden: Guaranteeing well-connected communities," Scientific Reports, vol. 9, art. 5233, 2019. [3.4, 4.1 M2]
[22] Neo4j, Inc., "Neo4j Operations Manual, version 5." [Online]. Available: https://neo4j.com/docs/operations-manual/5/ [2.4, 3.4]

## LLMs, fine-tuning, retrieval, serving
[23] T. B. Brown et al., "Language models are few-shot learners," in Advances in Neural Information Processing Systems 33, 2020. [1.5]
[24] A. Dubey et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024. [4.1]
[25] Meta AI, "Llama 3.1 8B Instruct," model card, Hugging Face. [Online]. Available: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct [4.1]
[26] Google, "Gemma 4 31B-it," model card, Hugging Face. [Online]. Available: https://huggingface.co/google/gemma-4-31B-it [4.1] (v2 used the base model google/gemma-4-31B)
[27] E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," in Proc. Int. Conf. on Learning Representations (ICLR), 2022. [4.1]
[28] T. Dettmers, A. Pagnoni, A. Holtzman and L. Zettlemoyer, "QLoRA: Efficient finetuning of quantized LLMs," in Advances in Neural Information Processing Systems 36, 2023. [4.1]
[29] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in Advances in Neural Information Processing Systems 33, 2020. [1.5, 4.1]
[30] D. Edge et al., "From local to global: A graph RAG approach to query-focused summarization," arXiv:2404.16130, 2024. [1.5, 4.1 retrieval]
[31] W. Kwon et al., "Efficient memory management for large language model serving with PagedAttention," in Proc. 29th ACM Symp. on Operating Systems Principles (SOSP), 2023. [4.2, 5.4 vLLM]
[32] S. Es, J. James, L. Espinosa-Anke and S. Schockaert, "RAGAS: Automated evaluation of retrieval augmented generation," arXiv:2309.15217, 2023. [1.5, faithfulness checks]
[33] J. Wei et al., "Chain-of-thought prompting elicits reasoning in large language models," in Advances in Neural Information Processing Systems 35, 2022. [1.5]
[34] M. Abdin et al., "Phi-4 technical report," arXiv:2412.08905, 2024. [4.1, v2 candidates]

## Engineering
[35] M. Zaharia et al., "Accelerating the machine learning lifecycle with MLflow," IEEE Data Engineering Bulletin, vol. 41, no. 4, pp. 39-45, 2018. [2.1, 5.4]
[36] Modal Labs, "Modal documentation: GPU functions and web endpoints." [Online]. Available: https://modal.com/docs [2.4, 5.4]
[37] Apache Software Foundation, "Apache Airflow documentation." [Online]. Available: https://airflow.apache.org/docs/ [5.4]

## Technology survey (1.4) vendor sources, if the table is kept
[38] NICE Actimize, "Anti-money laundering solutions." [Online]. Available: https://www.niceactimize.com/anti-money-laundering/
[39] SAS Institute, "SAS Anti-Money Laundering." [Online]. Available: https://www.sas.com/en_us/software/anti-money-laundering.html
[40] Oracle, "Oracle Financial Services Crime and Compliance Management." [Online]. Available: https://www.oracle.com/financial-services/aml-financial-crime-compliance/

Check before submitting: authors and venue for [19], [24], [30] and [31] against the paper's first page.

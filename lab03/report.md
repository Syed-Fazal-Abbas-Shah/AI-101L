# Laboratory 3 Report: Transforming Textual and Image Data into a Machine-Understandable Format

## Part A: Text Feature Engineering (`CountVectorizer`) — Discussion Questions

1. **What does each column in the resulting matrix represent?**  
   Each column represents one unique vocabulary word (token) discovered across the entire text corpus after lowercasing and punctuation removal, ordered alphabetically. The entry in row $i$ and column $j$ records how many times word $j$ appears in document $i$.

2. **In this specific numerical matrix, what is the 'machine-understandable format'?**  
   The machine-understandable format is the 2-dimensional numerical feature matrix (`text_matrix` of shape `(3, 11)`), where each raw text string is encoded as a fixed-length vector of integer word frequencies that mathematical algorithms can process directly.

3. **How is this format an oversimplification of the original text data?**  
   The Bag-of-Words model deliberately discards **word order, grammar, sentence structure, punctuation, and semantic relationships** between words. Two sentences containing the exact same words in completely different orders (yielding opposite meanings) map to the identical feature vector. Furthermore, `CountVectorizer`'s default `token_pattern` silently drops single-character tokens (such as `"a"`), and raw word counts ignore document length normalization.

---

## Part B: Image Feature Engineering (Grayscale & Flattening) — Discussion Questions

4. **Explain how grayscale conversion acts as a simple feature engineering technique in the context of machine learning.**  
   Converting an RGB image to grayscale collapses three color channels (Red, Green, Blue) into a single luminance intensity channel. This performs a **3-to-1 dimensionality reduction** (eliminating 66.7% of raw pixel features), reduces memory footprint and training time, and removes color variation when object shape or brightness patterns carry the discriminative signal.

5. **If the loaded image had dimensions $H \times W$ pixels, what is the length of the final flattened vector after grayscale conversion?**  
   After converting to single-channel grayscale (shape `(H, W)`), flattening into a 1-D vector yields a length of **$H \times W$** features (for example, $100 \times 100 = 10{,}000$ features).

6. **Why is flattening necessary before feeding the data to a simple model such as Logistic Regression or a Support Vector Machine?**  
   Traditional tabular ML models (such as Logistic Regression and Support Vector Machines) require each observation to be a **1-dimensional feature vector** so that $N$ samples form a 2D input matrix of shape `(N, D)`. They cannot ingest 2D pixel grids or 3D multi-channel tensors directly.

7. **What is the advantage of resizing all images to a consistent size (e.g., $64 \times 64$) before grayscale conversion and flattening, especially when building an ML model that processes many different images?**  
   Standard ML models have a fixed number of input parameters (weights) and require every input sample to share the exact same feature vector length. Resizing all images to a uniform resolution such as $64 \times 64$ guarantees that every image flattens to an identical length of **4,096 features**, preventing shape-mismatch errors regardless of the original camera or file resolution.

---

## Home Assignment: 20-Image Dataset (`dataset.npz`) & Dimensionality Analysis

- **Dataset Dimensions:** `X` has shape **`(20, 4096)`** (20 samples across 2 classes, 4,096 grayscale pixel features per sample) and `y` has shape **`(20,)`**, yielding a sample-to-feature ratio of **0.0049 samples per feature**.
- **Critical Evaluation (20 Samples in 4,096 Dimensions):**  
  Training a machine learning model on only 20 samples in a 4,096-dimensional feature space is **not a sound basis for reliable learning** due to the *curse of dimensionality*. Because the number of features vastly exceeds the number of observations ($D = 4{,}096 \gg N = 20$), the data points lie extremely sparsely in high-dimensional space, allowing a linear classifier to easily memorize random background pixel noise and achieve 100% training accuracy while failing to generalize to unseen images (severe overfitting). Moreover, flattening discards spatial 2D neighborhood structure—shifting an image by even one pixel alters almost every coordinate in the 4,096-element vector. To make learning viable, one must either collect substantially more samples, apply dimensionality reduction (such as PCA in Laboratory 6) to compress correlated pixels into a few informative components, or use Convolutional Neural Networks (Laboratory 7–8) that exploit local spatial structure through weight sharing.

# Laboratory 2 Report: Web Scraping, Feature Engineering, and EDA

## 1. NumPy Vectorization Benchmark (Task 2.1)
To evaluate the performance advantage of vectorized operations over interpreted Python loops, a summation benchmark was executed on an array of **10,000,000** random floating-point numbers:
- **NumPy Vectorized Sum (`np.sum`):** `0.01092 seconds`
- **Manual Python `for` Loop:** `3.84494 seconds`
- **Speedup Factor:** **352x faster** using NumPy

NumPy achieves this speedup because its arrays store homogeneous data types in contiguous memory blocks and execute operations via pre-compiled C routines, eliminating Python's per-iteration type checking and interpreter overhead.

## 2. Web Scraping & Data Acquisition (Task 2.2)
Using `requests` and `BeautifulSoup` (`html.parser`), 5 target blog URLs were queried with a custom `User-Agent` header and a polite `1-second` delay (`time.sleep(1)`) between requests:
- **Successfully Scraped:** 4 articles
- **Skipped:** 1 article (`cj-affiliate-ultimate-guide-to.html`), which fell below the 100-character minimum content threshold.
- Raw data was persisted to `articles_raw.csv` to ensure reproducibility and offline execution.

## 3. Linguistic & Sentiment Feature Engineering (Task 2.3)
Using `spaCy` (`en_core_web_sm`) and `TextBlob`, the following features were engineered and saved to `articles.csv` (10 columns total):
- **Structural & POS Counts:** `num_tokens` (1,188–1,723), `num_sentences` (47–65), `num_entities` (24–103), `num_nouns` (271–420), and `title_length` (50–65 characters).
- **Named Entity Inspection:** Manual inspection of Article 1 revealed occasional domain misclassifications by the small model (e.g., tagging `"AI"` as `GPE` or `ORG`, and `"Magic Studio"` as `PERSON`).
- **Sentiment Scores:** Polarity ranged from **0.197 to 0.229** (mildly positive) and subjectivity ranged from **0.436 to 0.584** (moderately subjective), reflecting the promotional, opinion-driven nature of tech review listicles.

## 4. Exploratory Data Analysis & TF-IDF (Task 2.4)
- **Distributions & Correlations:** Title lengths clustered between 50 and 65 characters. Because the dataset contains only 4 articles, the KDE overlay is heavily influenced by individual points and does not represent a true population distribution.
- **TF-IDF Stop-Word Comparison:** With `stop_words=None`, high-frequency grammatical words (`'and'`, `'the'`, `'to'`, `'for'`, `'of'`, `'in'`) dominated the top 20 terms. Enabling `stop_words='english'` removed these filler words and surfaced meaningful topic keywords (`'content'`, `'ai'`, `'tool'`, `'limewire'`, `'creators'`, `'features'`).

## 5. Home Assignment: Two-Source Comparison
Articles were scraped from two distinct sources—promotional technology blog posts (`TechBlog`) and encyclopedic reference articles (`Wikipedia_AI`)—and evaluated on mean sentiment polarity and noun density (13 valid articles total):
- **TechBlog Mean Sentiment Polarity:** `0.2153` | **Mean Noun Density:** `0.2382`
- **Wikipedia_AI Mean Sentiment Polarity:** `0.0577` | **Mean Noun Density:** `0.2809`
- **Difference in Mean Sentiment Polarity:** `0.1576`
- **Difference in Mean Noun Density:** `0.0427`

**Statistical & Sample-Size Interpretation:**
While promotional blog posts tend to exhibit higher sentiment polarity (opinionated, positive framing) compared to neutral encyclopedic Wikipedia entries, a difference observed across a small sample of 13 articles must be interpreted cautiously. With a limited sample size per source, a few outlier articles with unusually promotional language or dense technical terminology can substantially shift the group means, meaning the observed gap may reflect topic-specific variance rather than a statistically generalizable difference across all articles from these domains.

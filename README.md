# FUTURE_ML_02
# Customer Ticket Classifier & Priority Tagger

Classifies customer support tickets into a queue (category) and a priority level from the ticket subject and body.

## How it works
1. Subject and body are merged into a single text field.
2. Text is cleaned: lowercased, punctuation removed, stopwords removed, words lemmatized (NLTK).
3. Two separate pipelines are trained on an 80/20 stratified split:
   - TF-IDF (up to 5000 features, unigrams and bigrams) + Multinomial Naive Bayes for the queue
   - The same setup for the priority
4. Accuracy and a classification report are printed for both models.
5. `predict_ticket(subject, body)` returns the predicted queue and priority for a new ticket.

## Dataset
CSV file with the columns `subject`, `body`, `queue` and `priority`. The script reads it from `yes.csv`.

## Tech stack
- Python
- pandas, NLTK, scikit-learn

## Getting started
1. Clone the repository and open its folder.
2. Install dependencies:
   pip install -r requirements.txt
3. Place the dataset CSV in the project folder as `yes.csv`.
4. Run the script:
   python <script-name>.py

## Future improvements
- Compare other classifiers (Logistic Regression, Linear SVM)
- Handle class imbalance
- Save trained models for reuse
- Add a small web or API interface for predictions

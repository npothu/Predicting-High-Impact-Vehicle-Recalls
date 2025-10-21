#############################################################################
#  largeFleet_model_plusCats.R
#  Logistic regression: large- vs small-fleet recalls
#  Features = text (4 cols) + one-hot Component / RecallType / Manufacturer
#############################################################################

# ── Packages ────────────────────────────────────────────────────────────────
library(tidyverse)      # dplyr, readr, stringr
library(lubridate)      # mdy()
library(text2vec)       # itoken, create_dtm
library(stopwords)      # stop-word list
library(Matrix)         # sparse.model.matrix & cbind2
library(glmnet)         # sparse logistic regression
library(caret)          # confusionMatrix

# ── 1. Load data ────────────────────────────────────────────────────────────
df <- read_csv("recalls.csv")           # change path if needed

# ── 2. Clean numeric & create target label ─────────────────────────────────
df <- df %>%
  mutate(
    Potential_Affected_num = as.numeric(gsub("[^0-9]", "", `Potentially Affected`)),
    Potential_Affected_num = replace_na(Potential_Affected_num, 0),
    large_fleet            = if_else(Potential_Affected_num >= 100000, 1, 0)
  )

# ── 3. Prep text + rename spaces in col-names for easier formula syntax ────
df <- df %>%
  rename(
    Recall_Type      = `Recall Type`,
    Corrective       = `Corrective Action`
  ) %>%
  mutate(across(c(Subject, `Recall Description`, `Consequence Summary`, Corrective),
                ~replace_na(., ""))) %>%      # drop NAs in text cols
  mutate(
    text = str_squish(paste(Subject,
                            `Recall Description`,
                            `Consequence Summary`,
                            Corrective, sep = " ")),
    Year = year(mdy(`Report Received Date`))
  ) %>%
  filter(!is.na(Year))

# ── 4. Temporal split ──────────────────────────────────────────────────────
train_set <- df %>% filter(Year <= 2023)
test_set  <- df %>% filter(Year >= 2024)

# ── 5. TF-IDF matrix (text2vec) ────────────────────────────────────────────
train_it <- itoken(train_set$text, ids = train_set$`NHTSA ID`, progressbar = FALSE)

vocab <- create_vocabulary(train_it, stopwords = stopwords("en")) %>%
         prune_vocabulary(term_count_min = 5,
                          doc_proportion_max = 0.5,
                          vocab_term_max = 40000)

vectorizer <- vocab_vectorizer(vocab)
train_dtm  <- create_dtm(train_it, vectorizer, type = "dgCMatrix")

# ── 6. Sparse one-hot for categorical vars ────────────────────────────────
cat_formula <- ~ Component + Recall_Type + Manufacturer - 1

X_cat_train <- sparse.model.matrix(cat_formula, data = train_set)
X_cat_test  <- sparse.model.matrix(cat_formula, data = test_set)

# ── 7. Combine text & categorical into one sparse matrix ──────────────────
X_train <- cbind2(train_dtm, X_cat_train)
X_test  <- cbind2(
  create_dtm(itoken(test_set$text,
                    ids = test_set$`NHTSA ID`,
                    progressbar = FALSE),
             vectorizer, type = "dgCMatrix"),
  X_cat_test
)

y_train <- train_set$large_fleet
y_test  <- test_set$large_fleet

# ── 8. Fit elastic-net logistic regression ────────────────────────────────
set.seed(42)
cvfit <- cv.glmnet(X_train, y_train,
                   family = "binomial",
                   alpha  = 0.5,
                   nfolds = 5,
                   type.measure = "auc")

# ── 9. Predict & evaluate ─────────────────────────────────────────────────
prob_hat  <- predict(cvfit, newx = X_test, s = "lambda.min", type = "response")
class_hat <- ifelse(prob_hat > 0.5, 1, 0)

cm <- confusionMatrix(
  factor(class_hat, levels = c(0, 1)),
  factor(y_test,    levels = c(0, 1)),
  positive = "1"
)
print(cm)

#############################################################################

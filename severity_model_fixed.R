#############################################################################
#  severity_model_glmnet.R  (sparse-friendly)
#############################################################################

library(tidyverse)
library(lubridate)
library(text2vec)
library(stopwords)
library(glmnet)        # <— sparse logistic regression
library(caret)

# 1. Load ------------------------------------------------------------
df <- read_csv("recallsNew.csv")

# 2. Target ----------------------------------------------------------
df <- df %>%
  mutate(
    Consequence_Summary = str_to_lower(`Consequence Summary`),
    Corrective_Action   = str_to_lower(`Corrective Action`),
    high_severity = if_else(
      str_detect(Consequence_Summary, "fire|crash|injury|death") |
        str_detect(Corrective_Action,   "stop drive|park outside"),
      1, 0, missing = 0)
  )

# 3. Text prep -------------------------------------------------------
text_cols <- c("Subject","Recall Description","Consequence Summary")
df <- df %>%
  mutate(across(all_of(text_cols), ~replace_na(., "")),
         text = paste(!!!syms(text_cols), sep = " "),
         Year = year(mdy(`Report Received Date`))) %>%
  filter(!is.na(Year))

# 4. Split -----------------------------------------------------------
train_set <- df %>% filter(Year <= 2023)
test_set  <- df %>% filter(Year >= 2024)

# 5. Build vocabulary  (prune to keep matrix manageable) -------------
train_it <- itoken(train_set$text, progressbar = FALSE)
vocab <- create_vocabulary(train_it, stopwords = stopwords("en"))
vocab <- prune_vocabulary(vocab,
                          term_count_min      = 5,
                          doc_proportion_max  = 0.5,
                          vocab_term_max      = 40000)   # cap at 40 k terms

vectorizer <- vocab_vectorizer(vocab)
train_dtm  <- create_dtm(train_it, vectorizer, type = "dgCMatrix")   # stays sparse

# 6. Fit sparse logistic regression ---------------------------------
train_y <- train_set$high_severity

set.seed(123)
cvfit <- cv.glmnet(
  x      = train_dtm,
  y      = train_y,
  family = "binomial",
  alpha  = 0.0            # ridge (α=1 for lasso, 0≤α≤1 for elastic-net)
)

# 7. Prepare test matrix & predict ----------------------------------
test_it  <- itoken(test_set$text, progressbar = FALSE)
test_dtm <- create_dtm(test_it, vectorizer, type = "dgCMatrix")

prob_hat  <- predict(cvfit, newx = test_dtm, s = "lambda.min", type = "response")
class_hat <- ifelse(prob_hat > 0.5, 1, 0)

# 8. Evaluate --------------------------------------------------------
cm <- confusionMatrix(
  factor(class_hat, levels = c(0,1)),
  factor(test_set$high_severity, levels = c(0,1))
)
print(cm)

#############################################################################

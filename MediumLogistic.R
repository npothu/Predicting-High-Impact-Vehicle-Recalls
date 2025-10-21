#############################################################################
#  largeFleet_model_weighted.R
#  Predict large- vs small-fleet recalls   (data: recallsNew.csv)
#  Features: TF-IDF text  +  one-hot Component / Recall_Type / Manufacturer
#  Class weighting: positives weighted 'pos_wt' times more than negatives
#############################################################################

library(tidyverse)
library(lubridate)
library(text2vec)
library(stopwords)
library(Matrix)
library(glmnet)
library(caret)

# ── 1. Load ---------------------------------------------------------------
df <- read_csv("recallsNew.csv")

# ── 2. Target -------------------------------------------------------------
df <- df %>%
  mutate(
    Potential_Affected_num = as.numeric(gsub("[^0-9]", "", `Potentially Affected`)),
    Potential_Affected_num = replace_na(Potential_Affected_num, 0),
    large_fleet            = if_else(Potential_Affected_num >= 100000, 1, 0)
  )

# ── 3. Prep text + Year ---------------------------------------------------
df <- df %>%
  rename(Recall_Type = `Recall Type`,
         Corrective  = `Corrective Action`) %>%
  mutate(across(c(Subject, `Recall Description`, `Consequence Summary`, Corrective),
                ~replace_na(., ""))) %>%
  mutate(Year = year(mdy(`Report Received Date`))) %>%
  filter(!is.na(Year))

# ── 4. Split --------------------------------------------------------------
train_df <- df %>% filter(Year <= 2023)
test_df  <- df %>% filter(Year >= 2024)

# ── 5. Build combined text -----------------------------------------------
txt_cols <- c("Subject","Recall Description","Consequence Summary","Corrective")
train_df <- train_df %>% mutate(text = str_squish(paste(!!!syms(txt_cols), sep=" ")),
                                text = as.character(text))
test_df  <- test_df  %>% mutate(text = str_squish(paste(!!!syms(txt_cols), sep=" ")),
                                text = as.character(text))

# ── 6. TF-IDF -------------------------------------------------------------
train_it <- itoken(train_df$text, progressbar = FALSE)
vocab    <- create_vocabulary(train_it, stopwords=stopwords("en")) %>%
  prune_vocabulary(term_count_min=5,
                   doc_proportion_max=0.5,
                   vocab_term_max=40000)
vectorizer <- vocab_vectorizer(vocab)

train_dtm <- create_dtm(train_it, vectorizer, "dgCMatrix")
keep_tr   <- rowSums(train_dtm) > 0
train_dtm <- train_dtm[keep_tr, ]
train_df  <- train_df[keep_tr, ]

test_it  <- itoken(test_df$text, progressbar = FALSE)
test_dtm <- create_dtm(test_it, vectorizer, "dgCMatrix")
keep_te  <- rowSums(test_dtm) > 0
test_dtm <- test_dtm[keep_te, ]
test_df  <- test_df[keep_te, ]

# ── 7. One-hot categoricals (fill NA → "Unknown") -------------------------
for (col in c("Component","Recall_Type","Manufacturer")) {
  train_df[[col]] <- replace_na(train_df[[col]], "Unknown")
  test_df[[col]]  <- replace_na(test_df[[col]],  "Unknown")
}

rownames(train_df) <- NULL
rownames(test_df)  <- NULL

cat_formula <- ~ Component + Recall_Type + Manufacturer - 1
X_cat_train <- sparse.model.matrix(cat_formula, data=train_df)
X_cat_test  <- sparse.model.matrix(cat_formula, data=test_df)

# Align columns
missing_in_test <- setdiff(colnames(X_cat_train), colnames(X_cat_test))
if (length(missing_in_test) > 0) {
  zero_mat <- Matrix(0, nrow(X_cat_test), length(missing_in_test), sparse=TRUE)
  colnames(zero_mat) <- missing_in_test
  X_cat_test <- cbind2(X_cat_test, zero_mat)
}
X_cat_test <- X_cat_test[, colnames(X_cat_train)]

# ── 8. Combine sparse matrices -------------------------------------------
X_train <- cbind2(train_dtm, X_cat_train)
X_test  <- cbind2(test_dtm,  X_cat_test)

y_train <- train_df$large_fleet
y_test  <- test_df$large_fleet

# ── 9. Set class weight ---------------------------------------------------
pos_wt <- 12                # <<< tweak this multiplier if desired
wts    <- ifelse(y_train == 1, pos_wt, 1)

# ── 10. Fit elastic-net logistic regression -------------------------------
set.seed(42)
cvfit <- cv.glmnet(X_train, y_train,
                   family = "binomial",
                   alpha  = 0.5,
                   nfolds = 5,
                   type.measure = "auc",
                   weights = wts)

# ── 11. Predict & evaluate -----------------------------------------------
thr <- 0.3
prob_hat  <- predict(cvfit, newx = X_test, s="lambda.min", type="response")
class_hat <- ifelse(prob_hat > thr, 1, 0)
cm <- confusionMatrix(factor(class_hat, levels=c(0,1)),
                      factor(y_test,    levels=c(0,1)),
                      positive="1")
print(cm)

# ── 12. Compute ROC, AUC, LogLoss -----------------------------------------
roc_obj   <- roc(y_test, prob_hat)
auc_val   <- auc(roc_obj)
logloss_val <- LogLoss(y_pred = prob_hat, y_true = y_test)
cat(sprintf("ROC AUC: %.3f\nLog Loss: %.3f\n", auc_val, logloss_val))

# ── 13. Plot ROC Curve -----------------------------------------------------
ggroc(roc_obj, legacy.axes = TRUE) +
  ggtitle(sprintf("ROC Curve (AUC = %.3f)", auc_val)) +
  theme_minimal() +
  xlab("False Positive Rate") + ylab("True Positive Rate")

# ── 14. Plot Precision–Recall Curve ----------------------------------------
pr_obj <- pr.curve(scores.class0 = prob_hat[y_test==1],
                   scores.class1 = prob_hat[y_test==0],
                   curve = TRUE)
pr_df <- data.frame(recall = pr_obj$curve[,1],
                    precision = pr_obj$curve[,2])
ggplot(pr_df, aes(x = recall, y = precision)) +
  geom_line(size = 1) +
  ggtitle("Precision–Recall Curve") +
  theme_minimal() +
  xlab("Recall") + ylab("Precision")

# ── 15. Feature Importance -------------------------------------------------
# extract coefficients at lambda.min
coef_min <- coef(cvfit, s = "lambda.min")
imp <- data.frame(
  feature = rownames(coef_min),
  coefficient = as.numeric(coef_min)
) %>%
  filter(feature != "(Intercept)") %>%
  mutate(abs_coef = abs(coefficient)) %>%
  arrange(desc(abs_coef)) %>%
  slice(1:20)

ggplot(imp, aes(x = reorder(feature, abs_coef), y = abs_coef)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  ggtitle("Top 20 Features by |Coefficient|") +
  theme_minimal() +
  xlab("Feature") + ylab("Absolute Coefficient")

#############################################################################
#  End
#############################################################################

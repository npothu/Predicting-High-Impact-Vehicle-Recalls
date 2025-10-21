library(tidyverse)
library(pROC)
library(broom)
library(knitr)

# 1. Load & rename so no spaces in column names ----------------------------
df <- read_csv("recallsNew.csv") %>%
  rename(
    Park_Outside           = `Park Outside Advisory`,
    Do_Not_Drive           = `Do Not Drive Advisory`,
    Recall_Type            = `Recall Type`,
    Corrective             = `Corrective Action`,
    Potential_Affected_raw = `Potentially Affected`
  ) %>%
  # 2. Clean numeric and define outcome ------------------------------------
mutate(
  Potential_Affected_num = as.numeric(gsub("[^0-9]", "", Potential_Affected_raw)),
  Potential_Affected_num = replace_na(Potential_Affected_num, 0),
  large_fleet            = as.integer(Potential_Affected_num >= 100000)
)

# 3. Select only the variables of interest ---------------------------------
df <- df %>%
  select(
    large_fleet,
    Component,
    Recall_Type,
    Manufacturer,
    Potential_Affected_num,
    Park_Outside,
    Do_Not_Drive
  )

# 4. Helper: fit univariate logistic and compute AUC ------------------------
summ_univar <- function(var) {
  x <- df[[var]]
  y <- df$large_fleet
  
  # 1. Drop any rows with NA in predictor or response
  keep <- !is.na(x) & !is.na(y)
  x <- x[keep]; y <- y[keep]
  
  # 2. Try the logistic fit, bail out on error
  fit <- tryCatch(glm(as.formula(paste("large_fleet ~", var)),
                      data = df[keep,], family = binomial),
                  error = function(e) NULL)
  if (is.null(fit)) {
    return(tibble(
      Predictor  = var,
      Beta       = NA_real_,
      OR         = NA_real_,
      CI_low     = NA_real_,
      CI_high    = NA_real_,
      P_value    = NA_real_,
      AUC_univar = NA_real_
    ))
  }
  
  # 3. Extract coefficient info
  td <- broom::tidy(fit) %>%
    filter(term != "(Intercept)") %>%
    transmute(
      Predictor = var,
      Beta      = estimate,
      OR        = exp(estimate),
      CI_low    = exp(estimate - 1.96 * std.error),
      CI_high   = exp(estimate + 1.96 * std.error),
      P_value   = p.value
    )
  
  # 4. Compute AUC only if we still have both classes
  if (length(unique(y)) < 2) {
    auc_v <- NA_real_
  } else {
    # for numeric, use x; for factor/char, coerce to integer levels
    x_num <- if (is.numeric(x)) x else as.integer(factor(x))
    auc_v <- tryCatch({
      pROC::roc(y, x_num, quiet = TRUE)$auc %>% as.numeric()
    }, error = function(e) NA_real_)
  }
  
  td %>% mutate(AUC_univar = auc_v)
}

# 5. Run summaries ----------------------------------------------------------
num_preds <- c("Potential_Affected_num")
fac_preds <- c("Component", "Recall_Type", "Manufacturer", "Park_Outside", "Do_Not_Drive")

uni_num <- map_df(num_preds, summ_univar)
uni_fac <- map_df(fac_preds, summ_univar)

# 6. Descriptive stats for the numeric predictor ----------------------------
desc_num <- df %>%
  summarise(
    Mean = mean(Potential_Affected_num),
    SD   = sd(Potential_Affected_num),
    Min  = min(Potential_Affected_num),
    Max  = max(Potential_Affected_num)
  ) %>%
  mutate(Predictor = "Potential_Affected_num")

# 7. Combine into final table -----------------------------------------------
table1 <- bind_rows(uni_num, uni_fac) %>%
  left_join(desc_num, by = "Predictor") %>%
  select(Predictor, Mean, SD, Min, Max,
         Beta, OR, CI_low, CI_high, P_value, AUC_univar)

# 8. Print nicely ------------------------------------------------------------
kable(table1, digits = 3, 
      col.names = c("Predictor",
                    "Mean","SD","Min","Max",
                    "β (log‑odds)","OR","95% CI low","95% CI high",
                    "p‑value","Univar AUC"))

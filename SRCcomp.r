library(rstanarm)
library(loo)
library(caret)
library(tidyverse)

set.seed(123)

parkinsons.data <- read.csv("/Users/omlala/Downloads/parkinsons_disease_data.csv")

train_idx <- sample(1:nrow(parkinsons.data), 0.8 * nrow(parkinsons.data))
parkinsons.train <- parkinsons.data[train_idx, ]
parkinsons.test <- parkinsons.data[-train_idx, ]

Diagnosis.fac <- factor(parkinsons.train$Diagnosis)
Diagnosis.rel <- relevel(Diagnosis.fac, ref = "0")

logit.model <- glm(
  Diagnosis.rel ~ Age + Gender + BMI + Smoking +
    FamilyHistoryParkinsons + Hypertension + Diabetes +
    SystolicBP + CholesterolTotal + UPDRS + MoCA +
    FunctionalAssessment + Tremor + Rigidity + Bradykinesia,
  data = parkinsons.train,
  family = binomial(link = "logit")
)

probit.model <- glm(
  Diagnosis.rel ~ Age + Gender + BMI + Smoking +
    FamilyHistoryParkinsons + Hypertension + Diabetes +
    SystolicBP + CholesterolTotal + UPDRS + MoCA +
    FunctionalAssessment + Tremor + Rigidity + Bradykinesia,
  data = parkinsons.train,
  family = binomial(link = "probit")
)

cloglog.model <- glm(
  Diagnosis.rel ~ Age + Gender + BMI + Smoking +
    FamilyHistoryParkinsons + Hypertension + Diabetes +
    SystolicBP + CholesterolTotal + UPDRS + MoCA +
    FunctionalAssessment + Tremor + Rigidity + Bradykinesia,
  data = parkinsons.train,
  family = binomial(link = "cloglog")
)

AIC(logit.model)
AIC(probit.model)
AIC(cloglog.model)

BIC(logit.model)
BIC(probit.model)
BIC(cloglog.model)

bayes_model <- stan_glm(
  Diagnosis.rel ~ Age + Gender + BMI + Smoking +
    FamilyHistoryParkinsons + Hypertension + Diabetes +
    SystolicBP + CholesterolTotal + UPDRS + MoCA +
    FunctionalAssessment + Tremor + Rigidity + Bradykinesia,
  data = parkinsons.train,
  family = binomial(link = "logit"),
  prior = normal(location = 0, scale = 2.5),
  prior_intercept = normal(location = 0, scale = 2.5),
  chains = 4,
  iter = 2000,
  warmup = 1000,
  seed = 123
)

summary(bayes_model)

loo_result <- loo(bayes_model)
print(loo_result)

waic_result <- waic(bayes_model)
print(waic_result)

post_pred <- posterior_epred(bayes_model, newdata = parkinsons.test)
pred_probs <- colMeans(post_pred)

actual_pd <- parkinsons.test$Diagnosis == 1
pred_pd <- pred_probs > 0.5

tp <- sum(pred_pd & actual_pd)
fn <- sum(!pred_pd & actual_pd)
tn <- sum(!pred_pd & !actual_pd)
fp <- sum(pred_pd & !actual_pd)

sensitivity <- tp / (tp + fn)
specificity <- tn / (tn + fp)
accuracy <- (tp + tn) / length(actual_pd)

cat("At τ = 0.50:\n")
cat("Sensitivity:", sensitivity, "\n")
cat("Specificity:", specificity, "\n")
cat("Accuracy:", accuracy, "\n")

pred_optimal <- pred_probs > 0.25
pred_pd_optimal <- pred_optimal == 1

tp <- sum(pred_pd_optimal & actual_pd)
fn <- sum(!pred_pd_optimal & actual_pd)
tn <- sum(!pred_pd_optimal & !actual_pd)
fp <- sum(pred_pd_optimal & !actual_pd)

sensitivity_optimal <- tp / (tp + fn)
specificity_optimal <- tn / (tn + fp)
accuracy_optimal <- (tp + tn) / length(actual_pd)

cat("At τ* = 0.25:\n")
cat("Sensitivity:", sensitivity_optimal, "\n")
cat("Specificity:", specificity_optimal, "\n")
cat("Accuracy:", accuracy_optimal, "\n")

sens_draws <- apply(post_pred, 1, function(row) {
  preds <- ifelse(row > 0.25, 1, 0)
  true_pos <- sum(preds == 1 & parkinsons.test$Diagnosis == 1)
  actual_pos <- sum(parkinsons.test$Diagnosis == 1)
  return(true_pos / actual_pos)
})

sens_mean <- mean(sens_draws)
sens_ci <- quantile(sens_draws, c(0.025, 0.975))
prob_above_90 <- mean(sens_draws > 0.90)

cat("Posterior Mean Sensitivity:", sens_mean, "\n")
cat("95% Credible Interval: [", sens_ci[1], ",", sens_ci[2], "]\n")
cat("P(Sensitivity > 0.90):", prob_above_90, "\n")

key_preds <- c("UPDRS", "Tremor", "Rigidity", 
               "FamilyHistoryParkinsons", "Bradykinesia")

posterior_means <- coef(bayes_model)[key_preds]
posterior_cis <- posterior_interval(bayes_model, prob = 0.95)[key_preds, ]

table2 <- data.frame(
  Predictor = key_preds,
  Posterior_Mean = round(posterior_means, 3),
  CI_Lower = round(posterior_cis[, 1], 3),
  CI_Upper = round(posterior_cis[, 2], 3),
  Odds_Ratio = round(exp(posterior_means), 3)
)

print(table2)